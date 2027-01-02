// The one polling loop of the workbench. A poller has at most one request in
// flight. A request that does not answer is aborted, and failures back off.

export const TIMEOUT_MS = 20_000;
/** A request without an answer for this long means that the shown data is stale. */
export const SLOW_MS = 6_000;
export const MAX_BACKOFF_MS = 15_000;
export const HIDDEN_MS = 10_000;
const RETRY_MS = 1_500;

export interface PollerOptions<T> {
  /** `asked` is false when the period ended, and true when a caller or a wake-up asks for a read now. */
  load: (signal: AbortSignal, asked: boolean) => Promise<T>;
  done: (value: T) => void;
  failed?: (error: unknown) => void;
  /** The current request is slow. It can still answer. */
  slow?: () => void;
  /** Milliseconds from an answer to the next request. Null stops the loop. */
  every: () => number | null;
  timeoutMs?: number;
}

const running = new Set<Poller<never>>();
if (typeof window !== 'undefined') {
  // Timers are throttled or stopped while a tab is hidden or a computer sleeps.
  const wake = () => {
    for (const poller of [...running]) void poller.refresh();
  };
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') wake();
  });
  window.addEventListener('online', wake);
}

export class Poller<T> {
  #options: PollerOptions<T>;
  #timer: ReturnType<typeof setTimeout> | null = null;
  #request: AbortController | null = null;
  #failures = 0;

  constructor(options: PollerOptions<T>) {
    this.#options = options;
  }

  get active(): boolean {
    return this.#timer !== null || this.#request !== null;
  }

  /** Start the loop. Does nothing if it already runs. */
  start() {
    if (!this.active) void this.refresh();
  }

  stop() {
    if (this.#timer) clearTimeout(this.#timer);
    this.#timer = null;
    this.#request?.abort();
    this.#request = null;
    this.#failures = 0;
    running.delete(this as unknown as Poller<never>);
  }

  /** Read now. Replaces a waiting timer and a request in flight, so an older answer cannot win. */
  refresh(): Promise<void> {
    return this.#read(true);
  }

  async #read(asked: boolean): Promise<void> {
    if (this.#timer) clearTimeout(this.#timer);
    this.#timer = null;
    this.#request?.abort();
    const request = new AbortController();
    this.#request = request;
    running.add(this as unknown as Poller<never>);
    const { load, done, failed, slow, every, timeoutMs = TIMEOUT_MS } = this.#options;
    const late = slow && setTimeout(slow, SLOW_MS);
    const timeout = setTimeout(
      () => request.abort(new Error('The controller did not answer in time.')),
      timeoutMs,
    );
    // Settle on abort even if the load function ignores the signal.
    const aborted = new Promise<never>((_, reject) => {
      request.signal.addEventListener('abort', () => reject(request.signal.reason), { once: true });
    });
    try {
      const value = await Promise.race([load(request.signal, asked), aborted]);
      if (this.#request !== request) return;
      this.#failures = 0;
      done(value);
    } catch (error) {
      if (this.#request !== request) return;
      this.#failures += 1;
      failed?.(request.signal.aborted ? request.signal.reason : error);
    } finally {
      if (late) clearTimeout(late);
      clearTimeout(timeout);
    }
    // A callback can stop or refresh this poller.
    if (this.#request !== request) return;
    this.#request = null;
    const period = every();
    if (period === null) {
      this.stop();
      return;
    }
    const delay = this.#failures
      ? Math.max(period, Math.min(MAX_BACKOFF_MS, RETRY_MS * 2 ** this.#failures))
      : period;
    const hidden = typeof document !== 'undefined' && document.visibilityState === 'hidden';
    this.#timer = setTimeout(
      () => void this.#read(false),
      hidden ? Math.max(delay, HIDDEN_MS) : delay,
    );
  }
}
