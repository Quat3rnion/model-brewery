import { untrack } from 'svelte';
import { api, errorText, type JobQuery } from './api';
import { mergeJobs } from './history';
import { keyed } from './keyed.svelte';
import { brewery } from './store.svelte';
import type { JobSummary } from './types';

/** `all` reads at most this many pages of 200 rows for each query. */
const MAX_PAGES = 10;

export interface HistoryOptions {
  /** Rows of one page. */
  limit?: number;
  /** Read the first page at once. Otherwise wait for `more()`. */
  auto?: boolean | (() => boolean);
  /** Read all pages at once, for a view that searches the list. */
  all?: boolean;
  /** Do not read for this query: the jobs that the page has already answer it. */
  skip?: (query: JobQuery, jobs: JobSummary[]) => boolean;
}

/**
 * The jobs for one view, also those that are older than the snapshot. It asks
 * the controller only when the controller has older jobs. Create it during
 * component setup. Show `<OlderJobs>` with it, so that a part of a list never
 * looks like the whole list.
 */
export class JobHistory {
  /** Rows of the pages, newest first. */
  rows = $state.raw<JobSummary[]>([]);
  busy = $state(false);
  error = $state<string | null>(null);
  #open = $state.raw<{ query: JobQuery; cursor: string | null }[]>([]);
  #abort: AbortController | null = null;

  /** Rows of the snapshot and of the pages, in submission order. */
  jobs = $derived(mergeJobs(brewery.recent, this.rows));
  /** The controller has more pages. */
  get hasMore() {
    return this.#open.length > 0;
  }

  constructor(
    queries: () => JobQuery[],
    private options: HistoryOptions = {},
  ) {
    const { auto = true, all = false, skip } = options;
    keyed(
      () => (brewery.hasOlder ? JSON.stringify(queries()) : ''),
      (key) => {
        const abort = (this.#abort = new AbortController());
        this.rows = [];
        this.error = null;
        this.busy = false;
        this.#open = key
          ? (JSON.parse(key) as JobQuery[])
              .filter((query) => !skip?.(query, brewery.recent))
              .map((query) => ({ query, cursor: null }))
          : [];
        if (this.#open.length && (all || (typeof auto === 'function' ? auto() : auto)))
          void this.#read(all ? MAX_PAGES : 1);
        return () => abort.abort();
      },
    );
  }

  /** Read until a row is new to the page. The first pages can repeat the snapshot. */
  more = () => {
    const before = this.jobs.length;
    return this.#read(Infinity, () => this.jobs.length > before);
  };

  async #read(pages: number, enough?: () => boolean) {
    if (this.busy) return;
    const abort = this.#abort!;
    this.busy = true;
    this.error = null;
    try {
      for (let page = 0; page < pages && this.#open.length && !(page && enough?.()); page++) {
        const next: { query: JobQuery; cursor: string | null }[] = [];
        const open = this.#open;
        // Four requests at a time.
        for (let i = 0; i < open.length; i += 4) {
          const replies = await Promise.all(
            open.slice(i, i + 4).map(async ({ query, cursor }) => ({
              query,
              reply: await api.jobs(
                { ...query, cursor, limit: this.options.all ? 200 : (this.options.limit ?? 50) },
                AbortSignal.any([abort.signal, AbortSignal.timeout(30_000)]),
              ),
            })),
          );
          if (abort.signal.aborted) return;
          for (const { query, reply } of replies) {
            const rows = Array.isArray(reply.jobs) ? (reply.jobs as JobSummary[]) : [];
            const known = new Set(untrack(() => this.rows).map((job) => job.id));
            this.rows = [...this.rows, ...rows.filter((job) => !known.has(job.id))];
            brewery.remember(rows);
            if (reply.next_cursor) next.push({ query, cursor: reply.next_cursor });
          }
        }
        this.#open = next;
      }
    } catch (error) {
      if (!abort.signal.aborted) this.error = errorText(error);
    } finally {
      if (!abort.signal.aborted) this.busy = false;
    }
  }
}
