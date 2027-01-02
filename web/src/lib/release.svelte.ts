import { api, writeRefused } from './api';
import { Poller } from './poller';
import { obj } from './reports';

/** States in which the controller refuses new work. `ready` is a drain with nothing left to finish. */
const REFUSING: Record<string, string> = {
  draining: 'Waiting for running work',
  ready: 'Ready to install',
  activating: 'Installing',
  rollback_failed: 'Rollback failed',
};
export interface ReleaseStatus {
  state: string;
  label: string;
  release: string | null;
  message: string | null;
  busy: boolean;
}

export function readRelease(raw: unknown): ReleaseStatus | null {
  const r = obj(raw);
  if (!r || typeof r.state !== 'string' || !Object.hasOwn(REFUSING, r.state)) return null;
  const text = (v: unknown) => (typeof v === 'string' && v ? v : null);
  return {
    state: r.state,
    label: REFUSING[r.state],
    release: text(r.release),
    message: text(r.message),
    busy: r.busy === true,
  };
}

/**
 * Release activation, read only after the controller refused a write. The
 * page reads the state until the controller accepts work again.
 */
class Release {
  current = $state.raw<ReleaseStatus | null>(null);
  #poll = new Poller<unknown>({
    load: (signal) => api.releaseActivation(signal),
    done: (raw) => {
      this.current = readRelease(raw);
    },
    every: () => (this.current ? 5_000 : null),
  });

  constructor() {
    writeRefused.add(() => this.#poll.start());
  }
}

export const release = new Release();
