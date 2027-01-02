// Order, groups and filters of the Jobs view.
import { endedAt, isActive, kindTitle, toMillis } from './format';
import { normalize } from './combobox';
import type { JobSummary } from './types';

export const GROUPS = ['all', 'active', 'failed', 'ended'] as const;
export type Group = (typeof GROUPS)[number];
export interface JobFilter {
  show: Group;
  kind: string;
  host: string;
  q: string;
}

/** Failed for the operator: the job ended without a result and nobody asked for that. */
export const hasFailed = (job: JobSummary) =>
  ['failed', 'interrupted', 'missing'].includes(job.state);

export function inGroup(job: JobSummary, group: Group): boolean {
  switch (group) {
    case 'active':
      return isActive(job.state);
    case 'ended':
      return !isActive(job.state);
    case 'failed':
      return hasFailed(job);
    default:
      return true;
  }
}

/** Running jobs, then waiting jobs in the order in which they start, then ended jobs with the newest end first. */
export function queueOrder(jobs: readonly JobSummary[]): JobSummary[] {
  const rank = (job: JobSummary) => (!isActive(job.state) ? 2 : job.state === 'queued' ? 1 : 0);
  const ended = (job: JobSummary) => toMillis(endedAt(job) ?? job.created_at) || 0;
  return jobs
    .map((job, i) => ({ job, i }))
    .sort(
      (a, b) =>
        rank(a.job) - rank(b.job) ||
        (rank(a.job) === 2 ? ended(b.job) - ended(a.job) || b.i - a.i : a.i - b.i),
    )
    .map(({ job }) => job);
}

/** Place of each waiting job. The controller lists jobs in submission order. */
export function queuePlaces(jobs: readonly JobSummary[]): Map<string, number> {
  return new Map(jobs.filter((job) => job.state === 'queued').map((job, i) => [job.id, i + 1]));
}

export function placeText(place: number | undefined): string {
  if (place === undefined) return 'Waiting in the queue';
  if (place === 1) return 'Next in the queue';
  const tens = place % 100;
  const suffix = tens >= 11 && tens <= 13 ? 'th' : (['th', 'st', 'nd', 'rd'][place % 10] ?? 'th');
  return `${place}${suffix} in the queue`;
}

export function readFilter(params: URLSearchParams): JobFilter {
  const show = params.get('show') as Group;
  return {
    show: GROUPS.includes(show) ? show : 'all',
    kind: params.get('kind') ?? '',
    host: params.get('host') ?? '',
    q: params.get('q') ?? '',
  };
}

export function filterHash({ show, kind, host, q }: JobFilter): string {
  const params = new URLSearchParams();
  if (show !== 'all') params.set('show', show);
  if (kind) params.set('kind', kind);
  if (host) params.set('host', host);
  if (q) params.set('q', q);
  return params.size ? `#/queue?${params}` : '#/queue';
}

/** Kind, host and text. The text matches names, the ID, the host and the error. `text` gives the input names. */
export function matchesFilter(
  job: JobSummary,
  filter: JobFilter,
  text: (job: JobSummary) => string,
): boolean {
  if (filter.kind && job.kind !== filter.kind) return false;
  if (filter.host && job.host !== filter.host) return false;
  const tokens = normalize(filter.q).split(/\s+/).filter(Boolean);
  if (!tokens.length) return true;
  const all = normalize(
    [kindTitle(job.kind), job.kind, job.id, job.host, job.error, text(job)]
      .filter(Boolean)
      .join(' '),
  );
  return tokens.every((token) => all.includes(token));
}

/** The last Jobs address, so "All jobs" on a job page keeps the filters. */
export const lastQueue = { hash: '#/queue' };
