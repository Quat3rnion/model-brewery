import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Feed, UNCOVERED_MS } from './feed';

let send!: (text: string) => void;
let end!: () => void;
const fetched = vi.fn();
const flush = async () => {
  for (let i = 0; i < 20; i++) await Promise.resolve();
  await vi.advanceTimersByTimeAsync(0);
};

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal('document', { visibilityState: 'visible', addEventListener: () => {} });
  fetched.mockImplementation(
    async () =>
      new Response(
        new ReadableStream({
          start(c) {
            const encoder = new TextEncoder();
            send = (text) => c.enqueue(encoder.encode(text));
            end = () => c.close();
          },
        }),
        { headers: { 'content-type': 'text/event-stream' } },
      ),
  );
  vi.stubGlobal('fetch', fetched);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  fetched.mockReset();
});

const change = (id: number, kind: string) =>
  `event: change\nid: ${id}\ndata: ${JSON.stringify({ id, kind, entity_id: 'x' })}\n\n`;
const signal = new AbortController().signal;

describe('the change feed', () => {
  it('reads once after a change of the subject, then only on the slow period', async () => {
    const feed = new Feed();
    const load = vi.fn(async () => 'value');
    const read = feed.follow('scratch', load);
    expect(await read(signal, false)).toBe('value');
    feed.open(7);
    await flush();
    expect(fetched.mock.calls[0][0]).toBe('/api/events?after=7');
    for (const expected of ['value', null, null]) expect(await read(signal, false)).toBe(expected);
    send(change(8, 'job.updated'));
    await flush();
    expect(await read(signal, false)).toBeNull();
    const text = change(9, 'scratch.updated');
    send(text.slice(0, 20)); // a change can arrive in two parts
    send(text.slice(20));
    await flush();
    for (const expected of ['value', null, null]) expect(await read(signal, false)).toBe(expected);
    expect(await read(signal, true)).toBe('value');
    // An explicit asked refresh permits one follow-up period read before settling.
    expect(await read(signal, false)).toBe('value');
    expect(await read(signal, false)).toBeNull();
    await vi.advanceTimersByTimeAsync(UNCOVERED_MS);
    expect(await read(signal, false)).toBe('value');
  });
  it('reads again when a change arrives while a load is in flight', async () => {
    const feed = new Feed();
    feed.open(1);
    await flush();
    let resolveLoad!: (v: string) => void;
    const load = vi.fn(
      () =>
        new Promise<string>((r) => {
          resolveLoad = r;
        }),
    );
    const read = feed.follow('scratch', load);
    const first = read(signal, false);
    send(change(2, 'scratch.updated'));
    await flush();
    resolveLoad('first');
    expect(await first).toBe('first');
    load.mockResolvedValueOnce('second');
    expect(await read(signal, false)).toBe('second');
    expect(await read(signal, false)).toBeNull();
  });
  it('reads again after a failed read', async () => {
    const feed = new Feed();
    feed.open(1);
    await flush();
    const load = vi.fn(async () => 'value');
    const read = feed.follow(undefined, load);
    load.mockRejectedValueOnce(new Error('down'));
    await expect(read(signal, false)).rejects.toThrow('down');
    for (const expected of ['value', null, null]) expect(await read(signal, false)).toBe(expected);
  });
  it('cannot tell after the stream ended or became silent, and opens again', async () => {
    const feed = new Feed();
    feed.open(1);
    await flush();
    expect(feed.mark()).not.toBeNull();
    send('event: resync\ndata: {"reason":"stale","event_cursor":4}\n\n');
    await flush();
    expect(feed.mark()).toBeNull();
    feed.open(4);
    await flush();
    expect(fetched).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(20_000);
    send(': heartbeat\n\n');
    await flush();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(feed.mark()).not.toBeNull();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(feed.mark()).toBeNull();
    feed.open(4);
    await flush();
    end();
    await flush();
    expect(feed.mark()).toBeNull();
  });
  it('waits before it asks again when the controller has no free place', async () => {
    fetched.mockImplementation(
      async () => new Response('{"error":"event stream capacity reached"}', { status: 503 }),
    );
    const feed = new Feed();
    feed.open(1);
    await flush();
    feed.open(1);
    await flush();
    expect(fetched).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(31_000);
    feed.open(1);
    expect(fetched).toHaveBeenCalledTimes(2);
  });
});
