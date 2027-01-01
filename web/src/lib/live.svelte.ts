// Poll the optional legacy live observation file. The controller dist may
// serve /live-progress/current.json; when it does not (404), nothing changes.
// Polling runs only while some job is running without controller
// progress_detail, and stops otherwise. A failed poll keeps the last sample;
// lib/progress.ts hides it once it is stale.
//
// The same loop feeds the shared rate tracker (lib/rate.ts) from the job list
// and the live sample. It makes no extra requests.

import { untrack } from 'svelte';
import { brewery } from './store.svelte';
import {
  feedRates,
  LIVE_POLL_IDLE_MS,
  LIVE_POLL_MS,
  LIVE_URL,
  parseLive,
  pollPlan,
  Received,
  type LiveSample,
  type ProgressDetail,
} from './progress';
import { Poller } from './poller';
import { RateTracker, type RateSource, type RateView } from './rate';
import { StepTracker, type Step } from './steps';

/** Age labels update at this rate while progress is shown, without network requests. */
const TICK_MS = 1_000;

const MAX_BYTES = 64 * 1024;

export class Live {
  sample = $state.raw<LiveSample | null>(null);
  /** Clock for freshness checks, updated on every poll tick. */
  now = $state(Date.now());
  /** True after the file answered 404 at least once: the deployment has no live file. */
  absent = $state(false);
  /** Bumped when the rate tracker changes; read by rate() so views update. */
  #rateVersion = $state(0);
  #rates = new RateTracker();
  #steps = new StepTracker();
  #received = new Received();
  #clock: ReturnType<typeof setInterval> | null = null;
  #started = false;
  #poll = new Poller<LiveSample | null | undefined>({
    load: (signal) => this.#read(signal),
    every: () => {
      if (!this.#plan().fetch) return null; // the effect restarts polling when needed again
      return this.absent ? LIVE_POLL_IDLE_MS : LIVE_POLL_MS;
    },
    done: (sample) => {
      this.now = Date.now();
      this.absent = sample === undefined;
      if (!sample) return;
      // The observer's clock can differ from this browser's, so keep the arrival time.
      this.sample = {
        ...sample,
        receivedAt:
          sample.jobId === this.sample?.jobId && sample.observedAt === this.sample.observedAt
            ? this.sample.receivedAt
            : this.now,
      };
      this.#feed();
    },
    failed: () => {
      this.now = Date.now();
    }, // keep the last sample
  });

  start() {
    if (this.#started) return;
    this.#started = true;
    $effect.root(() => {
      $effect(() => {
        // Feed the tracker on each state poll, also when no job changed: it
        // must know that the page is awake. Every view of a job shows the same rate.
        void brewery.lastUpdated;
        this.sync();
      });
    });
  }

  /** Record the measurements of the current job list and run or stop the loop. */
  sync() {
    const plan = this.#plan();
    this.#feed();
    untrack(() => {
      if (plan.tick && !this.#clock) this.#clock = setInterval(() => this.#onClock(), TICK_MS);
      if (plan.fetch) this.#poll.start();
      else this.#poll.stop();
    });
  }

  #plan() {
    return pollPlan(brewery.state?.jobs ?? []);
  }

  #feed() {
    const jobs = brewery.state?.jobs ?? [];
    const sample = untrack(() => this.sample);
    const now = Date.now();
    const arrived = this.#received.observe(jobs, now);
    if (feedRates(this.#rates, jobs, sample, now, this.#steps) || arrived)
      untrack(() => (this.#rateVersion += 1));
  }

  /** Browser time when the newest measurement of this job arrived. */
  receivedAt(jobId: string): number {
    void this.#rateVersion;
    return this.#received.at(jobId) ?? this.now;
  }

  /** Phases this page saw for one job, oldest first, and how many were dropped before them. */
  steps(jobId: string): { history: readonly Step[]; dropped: number } {
    void this.#rateVersion;
    return { history: this.#steps.history(jobId), dropped: this.#steps.dropped(jobId) };
  }

  /** Measured rate of the counter `detail` of this job shows, from the shared tracker. */
  rate(jobId: string, source: RateSource, detail: ProgressDetail): RateView | null {
    void this.#rateVersion;
    return this.#rates.view(jobId, source, detail, this.now);
  }

  #onClock() {
    this.now = Date.now();
    if (!this.#plan().tick && this.#clock) {
      clearInterval(this.#clock);
      this.#clock = null;
    }
  }

  /** The sample, null for a file that cannot be used, or undefined when the deployment has no file. */
  async #read(signal: AbortSignal): Promise<LiveSample | null | undefined> {
    const res = await fetch(LIVE_URL, {
      signal,
      cache: 'no-store',
      credentials: 'same-origin',
      headers: { Accept: 'application/json' },
    });
    if (res.status === 404) return undefined;
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    if (Number(res.headers.get('content-length') ?? '0') > MAX_BYTES) return null;
    const text = await res.text();
    return text.length <= MAX_BYTES ? parseLive(JSON.parse(text)) : null;
  }
}

export const live = new Live();
