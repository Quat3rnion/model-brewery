import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError, bodyChars } from './api';
import { feed } from './feed';
import { Brewery, MAX_LEFT_JOBS, MAX_OLDER_JOBS } from './store.svelte';
import type { BrewState, JobDetail, JobSummary } from './types';

const job = (id: string, state: string, extra = {}): JobSummary => ({
  id,
  kind: 'inspect',
  state,
  input_ids: [],
  ...extra,
});
const detail = (id: string, state: string, result?: unknown): JobDetail => ({
  ...job(id, state),
  result,
});
const snapshot = (jobs: JobSummary[], extra = {}): BrewState => ({
  hosts: [{ id: 'h' }],
  models: [],
  prompts: [],
  jobs,
  event_cursor: 1,
  ...extra,
});

const state = vi.spyOn(api, 'state');
const read = vi.spyOn(api, 'job');
beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
  state.mockReset();
  read.mockReset();
});

async function loaded(jobs: JobSummary[]) {
  const store = new Brewery();
  state.mockImplementation(async () => structuredClone(snapshot(jobs)));
  await store.refresh();
  return store;
}

describe('state polls', () => {
  it('keeps the objects that did not change', async () => {
    const store = await loaded([job('a', 'succeeded'), job('b', 'running')]);
    const before = store.state!;
    await store.refresh();
    expect(store.state).toBe(before);
    state.mockResolvedValue(
      snapshot([job('a', 'succeeded'), job('b', 'succeeded')], { event_cursor: 2 }),
    );
    await store.refresh();
    expect(store.state!.jobs[0]).toBe(before.jobs[0]);
    expect(store.state!.jobs[1].state).toBe('succeeded');
    expect(store.state!.hosts).toBe(before.hosts);
  });
  it('shows a host change even when event_cursor is the same', async () => {
    const store = await loaded([]);
    state.mockResolvedValue(snapshot([], { hosts: [{ id: 'h', scheduling_paused: true }] }));
    await store.refresh();
    expect(store.state!.hosts[0].scheduling_paused).toBe(true);
  });
  it('is retrying while a request has no answer, and live after the next good poll', async () => {
    const store = await loaded([]);
    expect(store.connection).toBe('live');
    state.mockImplementation(() => new Promise(() => {}));
    void store.refresh();
    await vi.advanceTimersByTimeAsync(8000);
    expect(store.connection).toBe('retrying');
    state.mockResolvedValue(snapshot([]));
    await vi.advanceTimersByTimeAsync(20_000);
    expect(store.connection).toBe('live');
    expect(store.lastError).toBeNull();
  });
});

describe('jobs older than the snapshot', () => {
  const page = vi.spyOn(api, 'jobs');
  afterEach(() => {
    page.mockReset();
  });
  it('gets a wanted job once, and remembers an ID that does not exist', async () => {
    const store = await loaded([job('b', 'succeeded', { created_at: 2 })]);
    store.want(['a']);
    expect(page).not.toHaveBeenCalled();
    state.mockImplementation(async () =>
      snapshot([job('b', 'succeeded', { created_at: 2 })], { ended_jobs_total: 3 }),
    );
    await store.refresh();
    page.mockImplementation(async ({ prefix }) => ({
      next_cursor: null,
      jobs: prefix === 'a' ? [job('a', 'succeeded', { created_at: 1 })] : [],
    }));
    for (let i = 0; i < 3; i++) {
      store.want(['a', 'gone', 'b', null]);
      await vi.advanceTimersByTimeAsync(0);
    }
    expect(page).toHaveBeenCalledTimes(2);
    expect(store.jobs.map((j) => j.id)).toEqual(['a', 'b']);
    expect(store.missing.has('gone')).toBe(true);
  });
  it('tries again later after an error', async () => {
    state.mockImplementation(async () => snapshot([], { ended_jobs_total: 1 }));
    const store = new Brewery();
    await store.refresh();
    page.mockRejectedValueOnce(new ApiError('down', 500));
    store.want(['a']);
    await vi.advanceTimersByTimeAsync(0);
    expect(store.lookupErrors.a).toBe('down');
    store.want(['a']);
    expect(page).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(10_000);
    page.mockResolvedValue({ next_cursor: null, jobs: [job('a', 'failed')] });
    store.want(['a']);
    await vi.advanceTimersByTimeAsync(0);
    expect(store.jobs.map((j) => j.id)).toEqual(['a']);
    expect(store.lookupErrors.a).toBeUndefined();
  });
  it('keeps an ended job that leaves the snapshot and gets the end of an active one', async () => {
    const store = await loaded([
      job('a', 'succeeded', { created_at: 1 }),
      job('b', 'running', { created_at: 2 }),
    ]);
    page.mockResolvedValue({ next_cursor: null, jobs: [job('b', 'failed', { created_at: 2 })] });
    state.mockImplementation(async () =>
      snapshot([job('c', 'succeeded', { created_at: 3 })], { ended_jobs_total: 3 }),
    );
    await store.refresh();
    await vi.advanceTimersByTimeAsync(0);
    expect(store.jobs.map((j) => [j.id, j.state])).toEqual([
      ['a', 'succeeded'],
      ['b', 'failed'],
      ['c', 'succeeded'],
    ]);
  });
});

describe('loadJob', () => {
  it('shares one request and caches a finished record', async () => {
    const store = await loaded([job('a', 'succeeded')]);
    read.mockResolvedValue(detail('a', 'succeeded', 1));
    const [x, y] = await Promise.all([store.loadJob('a'), store.loadJob('a', true)]);
    expect(x).toBe(y);
    await store.loadJob('a');
    expect(read).toHaveBeenCalledTimes(1);
  });
  it('tries once more after a failure, then waits for the retry time', async () => {
    const store = await loaded([job('a', 'succeeded')]);
    read.mockRejectedValue(new ApiError('down', 500));
    for (let i = 0; i < 5; i++) await expect(store.loadJob('a')).rejects.toThrow('down');
    expect(read).toHaveBeenCalledTimes(2);
    await expect(store.loadJob('a', true)).rejects.toThrow('down');
    expect(read).toHaveBeenCalledTimes(3);
    await vi.advanceTimersByTimeAsync(60_000);
    read.mockResolvedValue(detail('a', 'succeeded', 1));
    await store.loadJob('a');
    expect(store.details.a.result).toBe(1);
  });
  it('keeps the record of the newest request, not of the last answer', async () => {
    const store = await loaded([job('a', 'running')]);
    let answerOld!: (d: JobDetail) => void;
    read.mockImplementationOnce(
      () =>
        new Promise((r) => {
          answerOld = r;
        }),
    );
    const old = store.loadJob('a', true);
    state.mockResolvedValue(snapshot([job('a', 'succeeded')]));
    await store.refresh();
    read.mockResolvedValue(detail('a', 'succeeded', 'result'));
    await store.loadJob('a');
    answerOld(detail('a', 'running'));
    await old;
    expect(store.details.a.state).toBe('succeeded');
  });
  it('limits the cache by size and does not load a removed record again by itself', async () => {
    const store = await loaded(['a', 'b'].map((id) => job(id, 'succeeded')));
    read.mockImplementation(async (id) => {
      const d = detail(id, 'succeeded', id);
      bodyChars.set(d, 40 * 1024 * 1024);
      return d;
    });
    store.ensureJob('a');
    await vi.advanceTimersByTimeAsync(0);
    store.ensureJob('b');
    await vi.advanceTimersByTimeAsync(0);
    expect(Object.keys(store.details)).toEqual(['b']);
    store.ensureJob('a');
    store.ensureJob('b');
    expect(read).toHaveBeenCalledTimes(2);
    await store.loadJob('a');
    expect(Object.keys(store.details)).toEqual(['a']);
  });
});

describe('idle ticks and bounded caches', () => {
  it('does not bump lastUpdated or dataVersion on idle feed ticks', async () => {
    const mark = vi.spyOn(feed, 'mark').mockReturnValue('1:');
    const open = vi.spyOn(feed, 'open').mockImplementation(() => {});
    try {
      const store = new Brewery();
      state.mockResolvedValue(snapshot([job('a', 'succeeded')]));
      store.start();
      await vi.advanceTimersByTimeAsync(1_600);
      const updated = store.lastUpdated;
      const version = store.dataVersion;
      const calls = state.mock.calls.length;
      expect(updated).not.toBeNull();
      expect(version).toBeGreaterThan(0);
      // Idle 1.5 s ticks return null from feed.follow; neither timestamp nor dataVersion should change.
      await vi.advanceTimersByTimeAsync(4_500);
      expect(store.lastUpdated).toBe(updated);
      expect(store.dataVersion).toBe(version);
      expect(state).toHaveBeenCalledTimes(calls);
    } finally {
      mark.mockRestore();
      open.mockRestore();
    }
  });

  it('caps remembered older jobs and left-snapshot jobs', async () => {
    const store = await loaded([job('keep', 'succeeded', { created_at: 999_999 })]);
    const older = Array.from({ length: MAX_OLDER_JOBS + 50 }, (_, i) =>
      job(`old-${i}`, 'succeeded', { created_at: i + 1 }),
    );
    store.remember(older);
    // Snapshot job + at most MAX_OLDER_JOBS older jobs.
    expect(store.jobs.length).toBe(MAX_OLDER_JOBS + 1);
    expect(store.jobs.some((j) => j.id === 'old-0')).toBe(false);
    expect(store.jobs.some((j) => j.id === `old-${MAX_OLDER_JOBS + 49}`)).toBe(true);

    // Jobs leaving the snapshot are capped to MAX_LEFT_JOBS newest entries.
    const batch = Array.from({ length: MAX_LEFT_JOBS + 20 }, (_, i) =>
      job(`left-${i}`, 'succeeded', { created_at: i + 1 }),
    );
    state.mockResolvedValue(snapshot(batch, { ended_jobs_total: MAX_LEFT_JOBS + 100 }));
    await store.refresh();
    state.mockResolvedValue(
      snapshot([job('now', 'succeeded', { created_at: MAX_LEFT_JOBS + 100 })], {
        ended_jobs_total: MAX_LEFT_JOBS + 100,
      }),
    );
    await store.refresh();
    expect(store.recent.length).toBe(MAX_LEFT_JOBS + 1);
    expect(store.recent.some((j) => j.id === 'left-0')).toBe(false);
    expect(store.recent.some((j) => j.id === `left-${MAX_LEFT_JOBS + 19}`)).toBe(true);
  });
});
