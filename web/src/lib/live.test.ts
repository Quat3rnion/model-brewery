import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { Live } from './live.svelte';
import { brewery } from './store.svelte';
import type { JobSummary } from './types';

const running: JobSummary = { id: 'j', kind: 'inspect', state: 'running', input_ids: [] };
const jobs = (...list: JobSummary[]) => {
  brewery.state = { hosts: [], models: [], prompts: [], jobs: list };
};
let request: ReturnType<typeof vi.fn>;
beforeEach(() => {
  vi.useFakeTimers();
  request = vi.fn();
  vi.stubGlobal('fetch', request);
});
afterEach(() => {
  jobs();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});
const body = (observed: number) =>
  new Response(
    JSON.stringify({
      schema: 'brewery-live-progress-v1',
      job_id: 'j',
      observed_at_ms: observed,
      progress_detail: {
        phase: 'read',
        unit: 'items',
        completed: 1,
        total: 4,
        updated_at_ms: observed,
      },
    }),
  );

it('keeps one request in flight when state polls arrive during a slow request', async () => {
  const live = new Live();
  let answer!: (r: Response) => void;
  request.mockImplementation(
    () =>
      new Promise((r) => {
        answer = r;
      }),
  );
  jobs({ ...running });
  for (let i = 0; i < 5; i++) {
    live.sync();
    await vi.advanceTimersByTimeAsync(1500);
  }
  expect(request).toHaveBeenCalledTimes(1);
  answer(body(Date.now()));
  await vi.advanceTimersByTimeAsync(0);
  live.sync();
  await vi.advanceTimersByTimeAsync(2900);
  expect(request).toHaveBeenCalledTimes(1);
  await vi.advanceTimersByTimeAsync(200);
  expect(request).toHaveBeenCalledTimes(2);
});

it('stops when no job needs the file', async () => {
  const live = new Live();
  request.mockImplementation(async () => new Response('', { status: 404 }));
  jobs({ ...running });
  live.sync();
  await vi.advanceTimersByTimeAsync(0);
  expect(live.absent).toBe(true);
  jobs();
  live.sync();
  await vi.advanceTimersByTimeAsync(60_000);
  expect(request).toHaveBeenCalledTimes(1);
});

it('keeps the arrival time of an observation that the file repeats', async () => {
  const live = new Live();
  const observed = Date.now() - 3_600_000; // an observer clock that is one hour late
  request.mockImplementation(async () => body(observed));
  jobs({ ...running });
  const t0 = Date.now();
  live.sync();
  await vi.advanceTimersByTimeAsync(10_000);
  expect(request.mock.calls.length).toBeGreaterThan(2);
  expect(live.sample!.receivedAt).toBe(t0);
});
