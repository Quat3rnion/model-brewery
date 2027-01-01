import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MAX_BACKOFF_MS, Poller, SLOW_MS, TIMEOUT_MS } from './poller';

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

type Pending = { signal: AbortSignal; answer: (v: string) => void; fail: (e: Error) => void };
function setup(every: () => number | null = () => 1000) {
  const requests: Pending[] = [];
  const seen: string[] = [];
  const poller = new Poller<string>({
    load: (signal) => new Promise((answer, fail) => requests.push({ signal, answer, fail })),
    done: (v) => seen.push(v),
    failed: (e) => seen.push(`error: ${(e as Error).message}`),
    slow: () => seen.push('slow'),
    every,
  });
  return { poller, requests, seen };
}
const flush = () => vi.advanceTimersByTimeAsync(0);

describe('Poller', () => {
  it('sends one request at a time, and one for each period', async () => {
    const { poller, requests, seen } = setup();
    poller.start();
    poller.start();
    await vi.advanceTimersByTimeAsync(3000);
    poller.start();
    expect(requests).toHaveLength(1);
    requests[0].answer('a');
    await flush();
    poller.start();
    expect(requests).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1000);
    expect(requests).toHaveLength(2);
    expect(seen).toEqual(['a']);
  });

  it('refresh aborts the request in flight, and its late answer is dropped', async () => {
    const { poller, requests, seen } = setup();
    poller.start();
    void poller.refresh();
    expect(requests[0].signal.aborted).toBe(true);
    requests[1].answer('new');
    await flush();
    requests[0].answer('old');
    await flush();
    expect(seen).toEqual(['new']);
    await vi.advanceTimersByTimeAsync(1000);
    expect(requests).toHaveLength(3);
  });

  it('reports a slow request, then aborts it and tries again', async () => {
    const { poller, requests, seen } = setup();
    poller.start();
    await vi.advanceTimersByTimeAsync(SLOW_MS);
    expect(seen).toEqual(['slow']);
    expect(requests[0].signal.aborted).toBe(false);
    await vi.advanceTimersByTimeAsync(TIMEOUT_MS - SLOW_MS);
    expect(requests[0].signal.aborted).toBe(true);
    expect(seen).toEqual(['slow', 'error: The controller did not answer in time.']);
    await vi.advanceTimersByTimeAsync(3000);
    expect(requests).toHaveLength(2);
  });

  it('backs off after failures and returns to the period after an answer', async () => {
    const { poller, requests } = setup();
    const starts: number[] = [];
    const t0 = Date.now();
    poller.start();
    for (let i = 0; i < 6; i++) {
      starts.push(Date.now() - t0);
      const n = requests.length;
      requests[n - 1].fail(new Error('down'));
      while (requests.length === n) await vi.advanceTimersByTimeAsync(500);
    }
    const gaps = starts.slice(1).map((t, i) => t - starts[i]);
    expect(gaps).toEqual([3000, 6000, 12_000, MAX_BACKOFF_MS, MAX_BACKOFF_MS]);
    requests.at(-1)!.answer('up');
    const n = requests.length;
    await vi.advanceTimersByTimeAsync(1000);
    expect(requests).toHaveLength(n + 1);
  });

  it('stops when the period is null and after stop()', async () => {
    let period: number | null = null;
    const { poller, requests, seen } = setup(() => period);
    poller.start();
    requests[0].answer('last');
    await vi.advanceTimersByTimeAsync(60_000);
    expect(requests).toHaveLength(1);
    expect(poller.active).toBe(false);
    period = 1000;
    poller.start();
    poller.stop();
    requests[1].answer('dropped');
    await vi.advanceTimersByTimeAsync(60_000);
    expect(requests).toHaveLength(2);
    expect(seen).toEqual(['last']);
  });
});
