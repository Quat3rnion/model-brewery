import { untrack } from 'svelte';
import type { DraftEdit } from './weight-draft';

const MAX_STEPS = 50;
const same = (a: DraftEdit | undefined, b: DraftEdit) =>
  a?.op === b.op && a.value === b.value && a.requested === b.requested;

/** Undo for the weight proposal draft. Each step keeps the draft from before one action. */
export class DraftHistory {
  #steps = $state.raw<{ label: string; before: [string, DraftEdit][]; group?: object }[]>([]);
  /** Goes up with each action, so a note about an old action can be hidden. */
  revision = $state(0);
  readonly #draft: Map<string, DraftEdit>;

  constructor(draft: Map<string, DraftEdit>) {
    this.#draft = draft;
  }

  /** The action that undo() takes back. */
  get last(): string | null {
    return this.#steps.at(-1)?.label ?? null;
  }

  /**
   * Run an action. Keep a step only if the action changed the draft. Calls in a
   * row with the same `group` are one step: a slider sends many small changes.
   */
  record(label: string, action: () => void, group?: object) {
    const before = [...this.#draft];
    action();
    if (
      before.length === this.#draft.size &&
      before.every(([key, edit]) => same(this.#draft.get(key), edit))
    )
      return;
    this.revision++;
    if (group && this.#steps.at(-1)?.group === group) return;
    this.#steps = [...this.#steps, { label, before, group }].slice(-MAX_STEPS);
  }

  undo(): string | null {
    const step = this.#steps.at(-1);
    if (!step) return null;
    this.revision++;
    this.#steps = this.#steps.slice(0, -1);
    this.#draft.clear();
    for (const [key, edit] of step.before) this.#draft.set(key, edit);
    return step.label;
  }

  clear() {
    this.#steps = [];
    untrack(() => {
      this.revision++;
    });
  }
}
