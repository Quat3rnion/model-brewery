import type { JobSummary } from './types';

/** Text that the controller accepts as the start of an ID. */
export const ID_PREFIX = /^[0-9A-Za-z-]{1,64}$/;
/** Search text that looks like the start of a job ID: hexadecimal, and long enough to be useful. */
export const idPrefix = (text: string): string | null => {
  const id = text.trim().toLowerCase();
  return /^[0-9a-f][0-9a-f-]{3,63}$/.test(id) ? id : null;
};

const at = (job: JobSummary) => Number(new Date(job.created_at ?? 0)) || 0;

/** Both lists in submission order, without duplicates. A row of `jobs` wins. Returns `jobs` itself when there is nothing to add. */
export function mergeJobs(jobs: JobSummary[], more: readonly JobSummary[]): JobSummary[] {
  if (!more.length) return jobs;
  const ids = new Set(jobs.map((job) => job.id));
  const added = more.filter((job) => !ids.has(job.id));
  // The sort is stable, so jobs of the snapshot with equal times keep their order.
  return added.length ? [...added, ...jobs].sort((a, b) => at(a) - at(b)) : jobs;
}
