// The change feed of the controller, GET /api/events. It only says that
// something changed. Readers get the data from the normal routes, and only
// after a change. Without the feed they read on each period, as before.

/** The cursor does not cover file checks and some other parts of a reply, so read again after this time. */
export const UNCOVERED_MS = 10_000;
/** The controller sends a heartbeat each 15 s. */
const SILENT_MS = 35_000;
const RETRY_MS = 30_000;

export class Feed {
  #request: AbortController | null = null;
  #live = false;
  #connection = 0;
  #heardAt = 0;
  #retryAt = 0;
  /** Last event ID for each subject: `job`, `conversion`, `hosts` and so on. */
  #last = new Map<string, string>();
  #any = '';

  constructor() {
    if (typeof document === 'undefined') return;
    // A browser allows six connections to one HTTP/1.1 server for all tabs. A hidden tab must not hold one.
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') this.close();
    });
  }

  /** Follow the changes after the cursor of a snapshot. Does nothing while a connection is open. */
  open(after: unknown) {
    if (
      typeof after !== 'number' ||
      this.#request ||
      Date.now() < this.#retryAt ||
      document.visibilityState === 'hidden'
    )
      return;
    const request = (this.#request = new AbortController());
    void this.#read(after, request)
      .then(
        () => 0,
        () => RETRY_MS,
      )
      .then((wait) => {
        if (this.#request !== request) return;
        this.#retryAt = Date.now() + wait;
        this.close();
      });
  }

  close() {
    this.#request?.abort();
    this.#request = null;
    this.#live = false;
  }

  /** A value that changes with each change of the subject. Null means that the feed cannot tell. */
  mark(subject?: string): string | null {
    if (this.#live && Date.now() - this.#heardAt > SILENT_MS) this.close();
    if (!this.#live) return null;
    return `${this.#connection}:${subject ? (this.#last.get(subject) ?? '') : this.#any}`;
  }

  /**
   * Wrap the load function of a poller. The result is null when the feed shows
   * no change, until UNCOVERED_MS elapses for fields outside the cursor (such
   * as background file checks). An SSE change triggers one fetch; an explicit
   * `asked` refresh (such as right after a POST) allows one follow-up fetch on
   * the next period to pick up asynchronous controller work.
   */
  follow<T>(subject: string | undefined, load: (signal: AbortSignal) => Promise<T>) {
    let read: { mark: string | null; at: number; settled: boolean } | null = null;
    return async (signal: AbortSignal, asked: boolean): Promise<T | null> => {
      const mark = this.mark(subject);
      if (
        !asked &&
        mark !== null &&
        read?.mark === mark &&
        read.settled &&
        Date.now() - read.at < UNCOVERED_MS
      )
        return null;
      const value = await load(signal);
      if (!signal.aborted) read = { mark, at: Date.now(), settled: !asked };
      return value;
    };
  }

  /** Resolves when the controller ends the stream or asks for a new snapshot. */
  async #read(after: number, request: AbortController) {
    const response = await fetch(`/api/events?after=${after}`, {
      signal: request.signal,
      cache: 'no-store',
      credentials: 'same-origin',
      headers: { Accept: 'text/event-stream' },
    });
    if (
      !response.ok ||
      !response.body ||
      !response.headers.get('content-type')?.startsWith('text/event-stream')
    ) {
      request.abort();
      throw new Error('The change feed is not available.');
    }
    if (this.#request !== request) return;
    this.#connection += 1;
    this.#last.clear();
    this.#any = '';
    this.#heardAt = Date.now();
    this.#live = true;
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let text = '';
    for (;;) {
      const { done, value } = await reader.read();
      if (done || this.#request !== request) return;
      this.#heardAt = Date.now();
      const events = (text + value).split(/\r?\n\r?\n/);
      text = events.pop()!;
      for (const event of events) if (!this.#take(event)) return;
    }
  }

  #take(event: string): boolean {
    const field = (name: string) => new RegExp(`^${name}: ?(.*)$`, 'm').exec(event)?.[1];
    if (field('event') === 'resync') return false;
    const id = field('id');
    if (!id) return true; // a heartbeat
    this.#any = id;
    const subject = /"kind"\s*:\s*"([a-z_]+)\./.exec(field('data') ?? '')?.[1];
    if (subject) this.#last.set(subject, id);
    return true;
  }
}

export const feed = new Feed();
