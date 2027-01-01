// What the rotation search panel reads from and sends to the controller.
import { api, errorText } from './api';
import type { EvaluationSetSummary, RotationSearch, RotationSearchStart } from './contract.gen';
import { Poller } from './poller';
import { madeRevisions, running } from './rotation-search';
import { Submission } from './submit.svelte';

const POLL_MS = 5000;

export class RotationPanel {
  searches = $state.raw<RotationSearch[]>([]);
  sets = $state.raw<EvaluationSetSummary[] | null>(null);
  readError = $state<string | null>(null);
  actionError = $state<string | null>(null);
  readonly submission = new Submission();
  readonly poll: Poller<RotationSearch[]>;

  /** `changed` runs when a search made a new revision. */
  constructor(changed: () => void) {
    this.poll = new Poller<RotationSearch[]>({
      load: (signal) => api.rotationSearches(signal),
      done: (value) => {
        const made = madeRevisions(this.searches, value);
        this.searches = value;
        this.readError = null;
        if (made) changed();
      },
      failed: (e) => {
        this.readError = errorText(e);
      },
      every: () => (running(this.searches) ? POLL_MS : null),
    });
  }

  readSets(): Promise<void> {
    return api.evaluationSets().then(
      (r) => {
        this.sets = r.sets;
      },
      (e) => {
        this.readError = errorText(e);
      },
    );
  }

  async start(id: string, body: RotationSearchStart, event: MouseEvent): Promise<void> {
    const reply = await this.submission.send(
      `edits.search:${id}`,
      body,
      (b, key) => api.searchRotations(id, b, key),
      event,
    );
    if (reply) await this.poll.refresh();
  }

  /** One action on a search; `done` runs when the controller accepted it. */
  async act(action: () => Promise<unknown>, done: () => void): Promise<void> {
    this.actionError = null;
    try {
      await action();
      await this.poll.refresh();
      done();
    } catch (e) {
      this.actionError = errorText(e);
    }
  }
}
