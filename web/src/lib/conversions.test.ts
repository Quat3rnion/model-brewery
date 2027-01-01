import { afterEach, expect, it, vi } from 'vitest';
import { api } from './api';
import { parseConversion } from './conversion';
import { Conversions } from './conversions.svelte';

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});
const row = (id: string) => ({
  id,
  state: 'running',
  stage: 'inspect',
  job_ids: {},
  input_ids: [],
  created_at: 1,
  updated_at: 1,
});

it('a list that was requested before a POST does not remove the new run', async () => {
  vi.useFakeTimers();
  const answers: ((rows: unknown) => void)[] = [];
  vi.spyOn(api, 'conversions').mockImplementation(() => new Promise((r) => answers.push(r)));
  const store = new Conversions();
  const stop = store.watch();
  store.upsert(parseConversion(row('new'))!);
  void store.refresh();
  answers[0]([]);
  await vi.advanceTimersByTimeAsync(0);
  expect(store.list.map((c) => c.id)).toEqual(['new']);
  answers[1]([row('new')]);
  await vi.advanceTimersByTimeAsync(0);
  expect(store.list.map((c) => c.id)).toEqual(['new']);
  stop();
  await vi.advanceTimersByTimeAsync(60_000);
  expect(api.conversions).toHaveBeenCalledTimes(2);
});
