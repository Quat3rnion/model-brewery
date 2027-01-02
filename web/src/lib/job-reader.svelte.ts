import { ApiError, errorText } from './api';
import { isTerminal } from './format';
import { keyed } from './keyed.svelte';
import { Poller } from './poller';
import { brewery } from './store.svelte';
import type { JobDetail } from './types';

const RETRY_MS = 3_000;
type Target = { id: string; state?: string };

/**
 * The full record of one job for one view. It reads again only when the job ID
 * or state changes, sends one request at a time and tries again after an error.
 * Create it during component setup.
 */
export class JobReader {
  #record = $state.raw<{ id: string; detail?: JobDetail; error?: string; notFound?: boolean }>();
  #target: Target | null = null;
  #retry = false;
  #poll: Poller<JobDetail>;

  /**
   * `job` gives the job to read, or null. By default the reader reads finished
   * jobs only. Set `follow` to a period in milliseconds to read an active job too.
   */
  constructor(
    private job: () => Target | null | undefined,
    { follow }: { follow?: number } = {},
  ) {
    let settled = false;
    let waiting: string | null = null;
    this.#poll = new Poller<JobDetail>({
      // loadJob has its own time limit, and other views can share the request.
      timeoutMs: 65_000,
      load: async () => {
        const { id, state } = this.#target!;
        // The poller asks again before an answer only after a wake-up or Retry.
        const replace = waiting === id;
        waiting = id;
        const read = brewery.loadJob(id, this.#retry || !isTerminal(state), replace);
        const detail = await read.finally(() => {
          waiting = null;
        });
        if (detail.id !== id) throw new Error('The controller returned a different job.');
        return detail;
      },
      done: (detail) => {
        const { id, state } = this.#target!;
        this.#retry = false;
        settled = isTerminal(detail.state) && (state === undefined || detail.state === state);
        this.#record = { id, detail };
      },
      failed: (error) => {
        const { id } = this.#target!;
        this.#retry = true;
        settled = error instanceof ApiError && error.status === 404;
        this.#record = settled
          ? { id, notFound: true, error: 'This job does not exist or was removed.' }
          : { id, detail: this.#record?.detail, error: errorText(error) };
      },
      every: () => (settled ? null : (follow ?? RETRY_MS)),
    });
    keyed(
      () => {
        const target = job();
        return target ? `${target.id}\u0000${target.state ?? ''}` : '';
      },
      () => {
        const target = job() ?? null;
        this.#target = target && { id: target.id, state: target.state };
        if (this.#record?.id !== target?.id) this.#record = target ? { id: target.id } : undefined;
        if (!target || (!follow && !isTerminal(target.state))) return;
        settled = false;
        this.#retry = false;
        void this.#poll.refresh();
        return () => this.#poll.stop();
      },
    );
  }

  #current = $derived.by(() => {
    const id = this.job()?.id;
    return id && this.#record?.id === id ? this.#record : undefined;
  });

  /** The last record of this job. Its state can be older than the job list. */
  get detail(): JobDetail | null {
    return this.#current?.detail ?? null;
  }

  /** The record, only if it has the finished state that the job list shows. */
  finished: JobDetail | null = $derived.by(() => {
    const detail = this.#current?.detail;
    const state = this.job()?.state;
    return detail && isTerminal(detail.state) && (state === undefined || detail.state === state)
      ? detail
      : null;
  });

  get error(): string | null {
    return this.#current?.error ?? null;
  }
  get notFound(): boolean {
    return this.#current?.notFound === true;
  }

  retry = () => {
    this.#retry = true;
    void this.#poll.refresh();
  };
}
