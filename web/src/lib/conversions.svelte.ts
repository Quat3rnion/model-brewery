// Reads the durable conversion workflows. Polls GET only, and only while the
// Convert page shows them; it never POSTs on its own. The list survives
// reloads because it lives in the controller.

import { api, ApiError, errorText } from './api';
import {
  isActiveConversion,
  newerConversion,
  parseConversion,
  parseConversions,
  type Conversion,
  type ConversionBody,
} from './conversion';
import { feed } from './feed';
import { Submission } from './submit.svelte';
import { captureResultFocus } from './focus';
import { Poller } from './poller';
import { reuse } from './reuse';

const ACTIVE_MS = 2_000;
const IDLE_MS = 10_000;

const newestFirst = (list: Conversion[]) =>
  list.sort((a, b) => (b.createdAt ?? 0) - (a.createdAt ?? 0));

export class Conversions {
  /** Active runs, the ended runs that changed last, and older runs that the page read. Newest first. */
  list = $state.raw<Conversion[]>([]);
  /** All ended runs on the controller. Null until the first history read. */
  endedTotal = $state<number | null>(null);
  olderBusy = $state(false);
  olderError = $state<string | null>(null);
  /** The controller has ended runs that are not in the list. */
  hasOlder = $derived(
    (this.endedTotal ?? 0) > this.list.filter((c) => !isActiveConversion(c)).length,
  );
  #cursor: string | null = null;
  loaded = $state(false);
  /** 'unavailable' when the controller has no conversion API (404/405). */
  status = $state<'ok' | 'error' | 'unavailable'>('ok');
  error = $state<string | null>(null);
  #users = 0;
  #poll = new Poller<unknown>({
    load: feed.follow('conversion', (signal) => api.conversions(signal)),
    done: (raw) => {
      if (raw !== null) {
        const next = parseConversions(raw);
        const now = new Set(next.map((c) => c.id));
        const before = this.list;
        // The reply has only the newest ended runs. Keep the others: a run is never removed.
        this.list = reuse(
          before,
          newestFirst([...next, ...before.filter((c) => !isActiveConversion(c) && !now.has(c.id))]),
        );
        if (this.list !== before) void this.#total();
      }
      this.status = 'ok';
      this.error = null;
      this.loaded = true;
    },
    failed: (e) => {
      const st = (e as { status?: number }).status;
      this.status = st === 404 || st === 405 ? 'unavailable' : 'error';
      this.error = errorText(e);
      this.loaded = true;
    },
    every: () =>
      this.#users === 0
        ? null
        : this.status === 'unavailable'
          ? 60_000
          : this.list.some(isActiveConversion)
            ? ACTIVE_MS
            : IDLE_MS,
  });

  /** Start polling while a view is mounted; returns the stop function. */
  watch(): () => void {
    this.#users += 1;
    this.#poll.start();
    return () => {
      this.#users -= 1;
      if (this.#users === 0) this.#poll.stop();
    };
  }

  /** Read the list now. A read that started before a POST cannot replace the new record. */
  refresh(): Promise<void> {
    return this.#poll.refresh();
  }

  async #total() {
    try {
      this.endedTotal =
        Number((await api.conversionHistory({ limit: 1 })).ended_conversions_total) || 0;
      if (this.olderError && !this.olderBusy) this.olderError = null;
    } catch (e) {
      // An earlier controller has no history route, and its list is complete.
      const absent = e instanceof ApiError && (e.status === 404 || e.status === 405);
      this.olderError = absent ? null : errorText(e);
    }
  }

  /** Read older runs until one is new to the list. */
  more = async () => {
    if (this.olderBusy) return;
    this.olderBusy = true;
    this.olderError = null;
    try {
      const before = this.list.length;
      do {
        const page = await api.conversionHistory({ cursor: this.#cursor, limit: 100 });
        this.#cursor = page.next_cursor;
        this.endedTotal = Number(page.ended_conversions_total) || 0;
        const known = new Set(this.list.map((c) => c.id));
        this.list = newestFirst([
          ...this.list,
          ...parseConversions(page.conversions).filter((c) => !known.has(c.id)),
        ]);
      } while (this.#cursor && this.list.length === before);
    } catch (e) {
      this.olderError = errorText(e);
    } finally {
      this.olderBusy = false;
    }
  };

  /** Read one run by ID, for a link to a run that is not in the list. Returns false when it does not exist. */
  async find(id: string): Promise<boolean> {
    try {
      const c = parseConversion(await api.conversion(id));
      if (!c) throw new Error('The controller sent a conversion in an unknown format.');
      this.upsert(c);
      this.list = newestFirst([...this.list]);
      return true;
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) return false;
      throw e;
    }
  }

  /** Merge a record returned by POST or cancel without waiting for the next poll. */
  upsert(c: Conversion) {
    const i = this.list.findIndex((x) => x.id === c.id);
    this.list =
      i >= 0 ? this.list.map((x, j) => (j === i ? newerConversion(x, c) : x)) : [c, ...this.list];
  }
}

export const conversions = new Conversions();

type PostConversion = (
  body: ConversionBody,
  key: string,
  allowDuplicate?: boolean,
) => Promise<{ data: unknown; status: number }>;

export class ConversionSubmitter extends Submission {
  replayed = $state(false);
  matched = $state(false);

  constructor(
    private launcher: string,
    private post: PostConversion,
  ) {
    super();
  }

  async submit(
    body: ConversionBody,
    event?: MouseEvent,
    allowDuplicate = false,
  ): Promise<Conversion | null> {
    const snapshot: ConversionBody = JSON.parse(JSON.stringify(body));
    const result = await this.send(
      this.launcher,
      snapshot,
      async (request, key) => {
        const { data, status } = await this.post(request, key, allowDuplicate);
        const c = parseConversion(data);
        if (!c?.id) throw new Error('The controller answered without a conversion record.');
        return { c, status, matched: (data as { duplicate_of?: unknown }).duplicate_of === true };
      },
      event,
      undefined,
      allowDuplicate,
    );
    if (!result) return null;
    this.replayed = result.status === 200;
    this.matched = result.matched;
    return result.c;
  }
}

/** Present the accepted workflow and update the shared run list. */
export class ConversionStarter extends ConversionSubmitter {
  last = $state<Conversion | null>(null);
  repeat = $state<((event: MouseEvent) => void) | null>(null);

  constructor(launcher: string) {
    super(launcher, api.startConversion);
  }

  async start(
    body: ConversionBody,
    event: MouseEvent,
    result: () => HTMLElement | undefined,
    allowDuplicate = false,
  ): Promise<Conversion | null> {
    const focus = captureResultFocus(event);
    const trigger = event.currentTarget;
    const snapshot: ConversionBody = JSON.parse(JSON.stringify(body));
    const c = await this.submit(snapshot, event, allowDuplicate);
    if (c) {
      this.last = c;
      this.repeat = this.matched
        ? (event) => {
            void this.start(snapshot, event, result, true);
          }
        : null;
      void focus?.(result);
      conversions.upsert(c);
      void conversions.refresh();
    } else if (this.error && trigger instanceof HTMLElement) {
      void focus?.(() => trigger);
    }
    return c;
  }
}
