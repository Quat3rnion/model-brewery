import { untrack } from 'svelte';
import { api, bodyChars, errorText } from './api';
import type { BrewState, JobDetail } from './types';
import { isTerminal } from './format';
import { Poller } from './poller';
import { reuse } from './reuse';

export type Connection = 'connecting' | 'live' | 'retrying';

const FAST_MS = 1500;
const JOB_TIMEOUT_MS = 60_000;
/** Limits of the detail cache. One large result is always kept. */
const MAX_DETAILS = 500;
const MAX_DETAIL_CHARS = 64 * 1024 * 1024;
const RETRY_MS = 1_500;
const MAX_RETRY_MS = 60_000;

/**
 * One shared view of the controller. The controller owns all state; the
 * browser polls GET /api/state, so a reload or a lost connection only
 * needs the next successful poll to show the current queue again.
 */
export class Brewery {
  // Raw: each poll keeps the objects that did not change, so a reader runs
  // again only for the jobs, hosts and models that did. event_cursor alone
  // cannot tell: it does not cover host policy, eligibility or file checks.
  state = $state.raw<BrewState | null>(null);
  connection = $state<Connection>('connecting');
  lastError = $state<string | null>(null);
  /** Time of the last good poll. It changes on each poll, also when the state does not. */
  lastUpdated = $state.raw<Date | null>(null);
  /** Full job records by ID, oldest first. Do not add rows here; use loadJob. */
  details = $state.raw<Record<string, JobDetail>>({});

  #started = false;
  #reads = new Map<string, { state: string | undefined; read: Promise<JobDetail> }>();
  #failed = new Map<string, { error: unknown; count: number; until: number }>();
  #evicted = new Set<string>();
  #poll = new Poller<BrewState>({
    load: (signal) => api.state(signal),
    every: () => FAST_MS,
    done: (next) => {
      this.state = reuse(this.state, normalize(next));
      this.connection = 'live';
      this.lastError = null;
      this.lastUpdated = new Date();
      this.#dropStaleDetails();
    },
    failed: (error) => this.#stale(errorText(error)),
    slow: () => this.#stale('The controller has not answered yet.'),
  });

  start() {
    if (this.#started) return;
    this.#started = true;
    this.#poll.start();
  }

  refresh(): Promise<void> { return this.#poll.refresh(); }

  #stale(error: string) {
    this.connection = this.state ? 'retrying' : 'connecting';
    this.lastError = error;
  }

  /**
   * Full job record with result and event log. Terminal results are immutable,
   * so they are cached. Callers share one request per job and state. The next
   * poll can try once more after a failure. After that, a call without `force`
   * gets the same error until the retry time. `replace` does not wait for a
   * request in flight, for example one that a computer sleep left without an answer.
   */
  loadJob(id: string, force = false, replace = false): Promise<JobDetail> {
    return untrack(() => {
      const cached = this.details[id];
      if (cached && !force && isTerminal(cached.state)) return Promise.resolve(cached);
      const state = this.state?.jobs.find((job) => job.id === id)?.state;
      const active = this.#reads.get(id);
      if (active && active.state === state && !replace) return active.read;
      const failure = this.#failed.get(id);
      if (failure && !force && Date.now() < failure.until) return Promise.reject(failure.error);
      const read = api.job(id, AbortSignal.timeout(JOB_TIMEOUT_MS)).then((detail) => {
        // A request that started after a state change replaces this one.
        if (this.#reads.get(id)?.read === read) {
          this.#failed.delete(id);
          this.#store(id, detail);
        }
        return detail;
      }, (error) => {
        if (this.#reads.get(id)?.read === read) {
          const count = (failure?.count ?? 0) + 1;
          this.#failed.set(id, { error, count, until: Date.now() + (count === 1 ? 0 : Math.min(MAX_RETRY_MS, RETRY_MS * 2 ** (count - 1))) });
        }
        throw error;
      }).finally(() => {
        if (this.#reads.get(id)?.read === read) this.#reads.delete(id);
      });
      this.#reads.set(id, { state, read });
      return read;
    });
  }

  /**
   * For an effect that wants the record of a finished job in `details`. The
   * effect runs again on each poll, but this sends a request only for a job
   * that is not cached, not in flight and not waiting after a failure. It does
   * not load a record again that the cache limit removed.
   */
  ensureJob(id: string) {
    void this.lastUpdated;
    untrack(() => {
      if (!this.details[id] && !this.#evicted.has(id)) void this.loadJob(id).catch(() => {});
    });
  }

  #store(id: string, detail: JobDetail) {
    const { [id]: _, ...rest } = this.details;
    const next: Record<string, JobDetail> = { ...rest, [id]: detail };
    const ids = Object.keys(next);
    let chars = ids.reduce((n, key) => n + (bodyChars.get(next[key]) ?? 0), 0);
    let left = ids.length;
    for (const key of ids) {
      if (left <= 1 || (left <= MAX_DETAILS && chars <= MAX_DETAIL_CHARS)) break;
      if (key === id) continue;
      chars -= bodyChars.get(next[key]) ?? 0;
      delete next[key];
      this.#evicted.add(key);
      left -= 1;
    }
    this.#evicted.delete(id);
    this.details = next;
  }

  #dropStaleDetails() {
    // A cached detail of a job that was not terminal must be refreshed by its view.
    const stale = (this.state?.jobs ?? []).filter((job) => this.details[job.id] && this.details[job.id].state !== job.state);
    if (!stale.length) return;
    const next = { ...this.details };
    for (const job of stale) delete next[job.id];
    this.details = next;
  }
}

function normalize(s: BrewState): BrewState {
  return {
    ...s,
    hosts: Array.isArray(s?.hosts) ? s.hosts : [],
    models: Array.isArray(s?.models) ? s.models : [],
    prompts: Array.isArray(s?.prompts) ? s.prompts : [],
    jobs: Array.isArray(s?.jobs) ? s.jobs.map((j) => ({ ...j, input_ids: Array.isArray(j.input_ids) ? j.input_ids : [] })) : [],
  };
}

export const brewery = new Brewery();
