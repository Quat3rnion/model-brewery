import { untrack } from 'svelte';
import { api, ApiError, bodyChars, errorText } from './api';
import type { BrewState, JobDetail, JobSummary } from './types';
import { isActive, isTerminal } from './format';
import { mergeJobs, ID_PREFIX } from './history';
import { feed } from './feed';
import { Poller } from './poller';
import { reuse } from './reuse';

export type Connection = 'connecting' | 'live' | 'retrying';

const FAST_MS = 1500;
const JOB_TIMEOUT_MS = 60_000;
/** Limits of the detail cache. One large result is always kept. */
const MAX_DETAILS = 500;
const MAX_DETAIL_CHARS = 64 * 1024 * 1024;
/** Bounds for long-lived history and eviction tracking in open tabs. */
export const MAX_LEFT_JOBS = 500;
export const MAX_OLDER_JOBS = 2000;
export const MAX_EVICTED_IDS = 2000;
const MAX_MISSING_IDS = 1000;
const RETRY_MS = 1_500;
const MAX_RETRY_MS = 60_000;

/**
 * One shared view of the controller. The controller owns all state; the
 * browser polls GET /api/state, so a reload or a lost connection only
 * needs the next successful poll to show the current queue again.
 */
export class Brewery {
  // Raw: each poll keeps the objects that did not change, so a reader runs
  // again only for the jobs, hosts and models that did.
  state = $state.raw<BrewState | null>(null);
  connection = $state<Connection>('connecting');
  lastError = $state<string | null>(null);
  /** Time of the last snapshot received from the controller (or recovery to live). */
  lastUpdated = $state.raw<Date | null>(null);
  /** Increments only when a snapshot is received; idle SSE ticks do not bump it. */
  dataVersion = $state(0);
  /** Full job records by ID, oldest first. Do not add rows here; use loadJob. */
  details = $state.raw<Record<string, JobDetail>>({});

  /** Ended jobs that left the snapshot while this page was open. */
  #left = $state.raw<JobSummary[]>([]);
  /** Ended jobs that views read from the history (LRU-bounded). */
  #olderMap = new Map<string, JobSummary>();
  #older = $state.raw<JobSummary[]>([]);
  /** Jobs of the snapshot, and those that left it while the page was open, in submission order. */
  recent = $derived(mergeJobs(this.state?.jobs ?? [], this.#left));
  /** Each job that this page knows. Use it for a lookup by ID, not for a list: it has gaps. */
  jobs = $derived(mergeJobs(this.recent, this.#older));
  /** The controller has ended jobs that are not in the snapshot. */
  hasOlder = $derived(
    (this.state?.ended_jobs_total ?? 0) >
      (this.state?.jobs ?? []).filter((job) => !isActive(job.state)).length,
  );
  /** Job IDs that the controller does not have. */
  missing = $state.raw<ReadonlySet<string>>(new Set());
  /** The last error of a lookup, for each job ID. */
  lookupErrors = $state.raw<Readonly<Record<string, string>>>({});

  #lookups = new Map<string, { count: number; until: number }>();
  #wanted = new Set<string>();
  #looking = false;
  #started = false;
  #reads = new Map<string, { state: string | undefined; read: Promise<JobDetail> }>();
  #failed = new Map<string, { error: unknown; count: number; until: number }>();
  #evicted = new Set<string>();
  #poll = new Poller<BrewState | null>({
    load: feed.follow(undefined, (signal) => api.state(signal)),
    every: () => FAST_MS,
    done: (next) => {
      const recovered = this.connection !== 'live';
      if (next) {
        const before = this.state?.jobs ?? [];
        this.state = reuse(this.state, normalize(next));
        this.#keepLeft(before);
      }
      this.connection = 'live';
      this.lastError = null;
      if (!next) {
        if (recovered || !this.lastUpdated) this.lastUpdated = new Date();
        return;
      }
      this.lastUpdated = new Date();
      this.dataVersion += 1;
      this.#dropStaleDetails();
      if (this.#started) feed.open(next.event_cursor);
    },
    failed: (error) => this.#stale(errorText(error)),
    slow: () => this.#stale('The controller has not answered yet.'),
  });

  start() {
    if (this.#started) return;
    this.#started = true;
    this.#poll.start();
  }

  refresh(): Promise<void> {
    return this.#poll.refresh();
  }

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
      const read = api
        .job(id, AbortSignal.timeout(JOB_TIMEOUT_MS))
        .then(
          (detail) => {
            // A request that started after a state change replaces this one.
            if (this.#reads.get(id)?.read === read) {
              this.#failed.delete(id);
              this.#store(id, detail);
            }
            return detail;
          },
          (error) => {
            if (this.#reads.get(id)?.read === read) {
              const count = (failure?.count ?? 0) + 1;
              this.#failed.set(id, {
                error,
                count,
                until:
                  Date.now() +
                  (count === 1 ? 0 : Math.min(MAX_RETRY_MS, RETRY_MS * 2 ** (count - 1))),
              });
            }
            throw error;
          },
        )
        .finally(() => {
          if (this.#reads.get(id)?.read === read) this.#reads.delete(id);
        });
      this.#reads.set(id, { state, read });
      return read;
    });
  }

  /**
   * For an effect that wants the record of a finished job in `details`. The
   * effect runs again when a snapshot arrives, and sends a request only for a
   * job that is not cached, not in flight and not waiting after a failure. It
   * does not load a record again that the cache limit removed.
   */
  ensureJob(id: string) {
    void this.dataVersion;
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
      this.#evicted.delete(key);
      this.#evicted.add(key);
      if (this.#evicted.size > MAX_EVICTED_IDS) {
        const oldest = this.#evicted.values().next().value;
        if (oldest !== undefined) this.#evicted.delete(oldest);
      }
      left -= 1;
    }
    this.#evicted.delete(id);
    this.details = next;
  }

  #keepLeft(before: readonly JobSummary[]) {
    // Without older jobs on the controller, a job that is gone was removed.
    if (!this.hasOlder) return;
    const now = new Set(this.state!.jobs.map((job) => job.id));
    const gone = before.filter((job) => !now.has(job.id));
    if (!gone.length) return;
    const ended = gone.filter((job) => !isActive(job.state));
    if (ended.length) {
      const merged = mergeJobs(ended, this.#left);
      this.#left = merged.length > MAX_LEFT_JOBS ? merged.slice(-MAX_LEFT_JOBS) : merged;
    }
    // These ended and left between two reads. Get their last state.
    this.want(gone.filter((job) => isActive(job.state)).map((job) => job.id));
  }

  /** Add ended jobs that a view read from the history. */
  remember(jobs: readonly JobSummary[]) {
    const ended = jobs.filter((job) => !isActive(job.state));
    if (!ended.length) return;
    for (const job of ended) {
      this.#olderMap.delete(job.id);
      this.#olderMap.set(job.id, job);
    }
    while (this.#olderMap.size > MAX_OLDER_JOBS) {
      const oldest = this.#olderMap.keys().next().value;
      if (oldest === undefined) break;
      this.#olderMap.delete(oldest);
    }
    this.#older = mergeJobs([...this.#olderMap.values()], []);
  }

  /**
   * Get the summaries of jobs that are older than the snapshot. An effect can
   * call it on each snapshot update: it sends one request for each unknown ID,
   * and tries again later after an error. Then `jobs`, `missing` or `lookupErrors` has the ID.
   */
  want(ids: Iterable<string | null | undefined>) {
    void this.dataVersion;
    if (!this.hasOlder) return;
    const known = new Set(this.jobs.map((job) => job.id));
    untrack(() => {
      for (const id of ids) {
        const last = id && this.#lookups.get(id);
        if (id && !known.has(id) && !this.missing.has(id) && !(last && Date.now() < last.until))
          this.#wanted.add(id);
      }
      if (this.#wanted.size && !this.#looking) void this.#lookup();
    });
  }

  async #lookup() {
    this.#looking = true;
    try {
      while (this.#wanted.size) {
        const ids = [...this.#wanted].slice(0, 6);
        const found: JobSummary[] = [];
        const missing: string[] = [];
        const errors = { ...this.lookupErrors };
        await Promise.all(
          ids.map(async (id) => {
            const count = (this.#lookups.get(id)?.count ?? 0) + 1;
            try {
              const job = await findJob(id);
              delete errors[id];
              this.#lookups.delete(id);
              if (job) found.push(job);
              else missing.push(id);
            } catch (error) {
              errors[id] = errorText(error);
              this.#lookups.set(id, {
                count,
                until: Date.now() + Math.min(MAX_RETRY_MS, RETRY_MS * 2 ** count),
              });
            }
          }),
        );
        for (const id of ids) this.#wanted.delete(id);
        this.remember(found);
        if (missing.length) {
          const next = new Set(this.missing);
          for (const id of missing) {
            next.delete(id);
            next.add(id);
          }
          while (next.size > MAX_MISSING_IDS) {
            const oldest = next.values().next().value;
            if (oldest === undefined) break;
            next.delete(oldest);
          }
          this.missing = next;
        }
        this.lookupErrors = errors;
      }
    } finally {
      this.#looking = false;
    }
  }

  #dropStaleDetails() {
    // A cached detail of a job that was not terminal must be refreshed by its view.
    const stale = (this.state?.jobs ?? []).filter(
      (job) => this.details[job.id] && this.details[job.id].state !== job.state,
    );
    if (!stale.length) return;
    const next = { ...this.details };
    for (const job of stale) delete next[job.id];
    this.details = next;
  }
}

/** The summary of one job by its whole ID. A list row has no result, which can be large. */
async function findJob(id: string): Promise<JobSummary | undefined> {
  const signal = AbortSignal.timeout(JOB_TIMEOUT_MS);
  if (ID_PREFIX.test(id)) {
    const rows = (await api.jobs({ prefix: id, limit: 1 }, signal)).jobs as JobSummary[];
    const job = rows.find((row) => row.id === id);
    if (job || !rows.length) return job;
  }
  try {
    const { result, events, prompt_text, ...summary } = await api.job(id, signal);
    return summary as JobSummary;
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return undefined;
    throw error;
  }
}

function normalize(s: BrewState): BrewState {
  return {
    ...s,
    hosts: Array.isArray(s?.hosts) ? s.hosts : [],
    models: Array.isArray(s?.models) ? s.models : [],
    prompts: Array.isArray(s?.prompts) ? s.prompts : [],
    jobs: Array.isArray(s?.jobs)
      ? s.jobs.map((j) => ({ ...j, input_ids: Array.isArray(j.input_ids) ? j.input_ids : [] }))
      : [],
  };
}

export const brewery = new Brewery();
