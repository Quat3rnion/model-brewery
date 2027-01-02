import type { Edit, Edits } from './worker-settings';

const NONE: Edits = {};
const key = (host: string, lane: string) => `${host}\n${lane}`;

/**
 * Unsaved worker settings, by host and lane. They live outside the view, so
 * they stay after a revision conflict, a change of host and a change of page.
 */
class WorkerDrafts {
  #all = $state<Record<string, Edits>>({});

  constructor() {
    if (typeof window === 'undefined') return;
    window.addEventListener('beforeunload', (event) => {
      if (!Object.keys(this.#all).length) return;
      event.preventDefault();
      event.returnValue = true;
    });
  }

  of(host: string, lane: string): Edits {
    return this.#all[key(host, lane)] ?? NONE;
  }

  set(host: string, lane: string, name: string, edit: Edit) {
    (this.#all[key(host, lane)] ??= {})[name] = edit;
  }

  /** Keep only the fields that `wanted` names. */
  keep(host: string, lane: string, wanted: (name: string) => boolean) {
    const id = key(host, lane);
    const rest = Object.fromEntries(
      Object.entries(this.#all[id] ?? {}).filter(([name]) => wanted(name)),
    );
    if (Object.keys(rest).length) this.#all[id] = rest;
    else delete this.#all[id];
  }

  /** Hosts with a draft. */
  hosts(): string[] {
    return [...new Set(Object.keys(this.#all).map((id) => id.split('\n')[0]))];
  }
}

export const drafts = new WorkerDrafts();
