import { expect, it } from 'vitest';
import { idPrefix, mergeJobs } from './history';

it('looks up only text that can start a job ID', () => {
  expect(idPrefix(' 981C4194-10 ')).toBe('981c4194-10');
  for (const text of ['', 'abc', 'disk', 'dead beef', '-abcd']) expect(idPrefix(text)).toBeNull();
});
it('merges in submission order, prefers the first list, and keeps the list when nothing is new', () => {
  const row = (id: string, created_at: number, state = 'succeeded') => ({
    id,
    created_at,
    state,
    kind: 'trace',
    input_ids: [],
  });
  const jobs = [row('b', 2, 'running'), row('c', 2)];
  expect(mergeJobs(jobs, [row('b', 2)])).toBe(jobs);
  expect(mergeJobs(jobs, [row('d', 3), row('a', 1)]).map((job) => job.id)).toEqual([
    'a',
    'b',
    'c',
    'd',
  ]);
});
