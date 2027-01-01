import { isActive, isTerminal, kindTitle, shortHash, stateLabel } from './format';
import type { JobSummary } from './types';

/** Finds the jobs that ended between two job lists. The first list only sets the start. */
export class Outcomes {
  #active = new Set<string>();

  observe(jobs: readonly JobSummary[]): JobSummary[] {
    const ended = jobs.filter((job) => this.#active.has(job.id) && isTerminal(job.state));
    this.#active = new Set(jobs.filter((job) => isActive(job.state)).map((job) => job.id));
    return ended;
  }
}

/** One sentence for a live region. Many jobs give counts, not a list. */
export function outcomeText(ended: readonly JobSummary[]): string {
  if (ended.length <= 2)
    return ended
      .map((job) => `${kindTitle(job.kind)} ${shortHash(job.id)}: ${stateLabel(job.state)}.`)
      .join(' ');
  const counts = new Map<string, number>();
  for (const job of ended)
    counts.set(stateLabel(job.state), (counts.get(stateLabel(job.state)) ?? 0) + 1);
  return `${ended.length} jobs ended: ${[...counts].map(([label, n]) => `${n} ${label.toLowerCase()}`).join(', ')}.`;
}
