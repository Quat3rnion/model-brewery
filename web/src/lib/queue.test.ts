import { expect, it } from 'vitest';
import {
  filterHash,
  inGroup,
  matchesFilter,
  placeText,
  queueOrder,
  queuePlaces,
  readFilter,
} from './queue';
import type { JobSummary } from './types';

const job = (id: string, state: string, fields: Partial<JobSummary> = {}): JobSummary => ({
  id,
  kind: 'compare',
  state,
  input_ids: [],
  ...fields,
});
const ids = (jobs: JobSummary[]) => jobs.map((j) => j.id);

it('lists running jobs, then waiting jobs in start order, then the newest end first', () => {
  const jobs = [
    job('ended-late', 'failed', { created_at: 1, finished_at: 90 }),
    job('ended-early', 'succeeded', { created_at: 5, finished_at: 50 }),
    job('q1', 'queued', { created_at: 6 }),
    job('run', 'running', { created_at: 2 }),
    job('q2', 'queued', { created_at: 7 }),
  ];
  expect(ids(queueOrder(jobs))).toEqual(['run', 'q1', 'q2', 'ended-late', 'ended-early']);
  expect([...queuePlaces(jobs)]).toEqual([
    ['q1', 1],
    ['q2', 2],
  ]);
  expect([1, 2, 3, 4, 11, 12, 21, 22].map(placeText)).toEqual(
    ['Next', '2nd', '3rd', '4th', '11th', '12th', '21st', '22nd'].map((s) => `${s} in the queue`),
  );
});

it('puts lost and interrupted jobs in Failed, but not a cancelled job', () => {
  expect(
    ['failed', 'interrupted', 'missing', 'cancelled', 'succeeded', 'running'].filter((s) =>
      inGroup(job('a', s), 'failed'),
    ),
  ).toEqual(['failed', 'interrupted', 'missing']);
});

it('keeps the filters in the address and ignores a group that does not exist', () => {
  const filter = { show: 'failed', kind: 'verify', host: 'a b', q: 'x&y' } as const;
  expect(readFilter(new URLSearchParams(filterHash(filter).split('?')[1]))).toEqual(filter);
  expect(filterHash(readFilter(new URLSearchParams('show=nope')))).toBe('#/queue');
});

it('finds a job by input name, error, kind title and ID together', () => {
  const row = job('abc-1', 'failed', { host: 'h1', error: 'No space left' });
  const filter = { show: 'all', kind: '', host: '', q: '' } as const;
  expect(matchesFilter(row, { ...filter, q: 'granite SPACE prompt abc' }, () => 'Granite 3')).toBe(
    true,
  );
  expect(matchesFilter(row, { ...filter, q: 'other' }, () => 'Granite 3')).toBe(false);
  expect(matchesFilter(row, { ...filter, host: 'h2' }, () => '')).toBe(false);
});
