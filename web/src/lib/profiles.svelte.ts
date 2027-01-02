// Catalog and saved revisions, loaded on demand by Profiles and Convert.
// Read-only GETs; the only write is an explicit Save in the editor.
import { untrack } from 'svelte';
import { api, ApiError, errorText } from './api';
import {
  parseCatalog,
  parseGgufProfiles,
  parseProfiles,
  type Catalog,
  type SavedGgufProfile,
  type SavedProfile,
} from './profiles';
import { parseGgufCatalog, type GgufCatalog } from './gguf';

type Status = 'idle' | 'loading' | 'ok' | 'unavailable' | 'error';
const TIMEOUT_MS = 20_000;

const failure = (e: unknown): Status =>
  e instanceof ApiError && (e.status === 404 || e.status === 405) ? 'unavailable' : 'error';

export class ProfileStore {
  catalog = $state.raw<Catalog | null>(null);
  saved = $state.raw<SavedProfile[]>([]);
  status = $state<Status>('idle');
  error = $state<string | null>(null);
  /** The GGUF catalog loads on its own: a failed HGN catalog does not block it. */
  gguf = $state.raw<GgufCatalog | null>(null);
  ggufSaved = $state.raw<SavedGgufProfile[]>([]);
  ggufStatus = $state<Status>('idle');
  ggufError = $state<string | null>(null);
  /** Set when the GGUF catalog is available but its saved revisions are not. */
  ggufSavedError = $state<string | null>(null);
  /** Revision chosen with "Use in Convert"; Convert picks it up once. */
  pendingUse = $state<string | null>(null);
  #loading: Promise<void> | null = null;

  /**
   * Read the catalogs and saved revisions once. A failure stays until the next
   * call, so it does not start a request loop. Not tracked: an effect can call this.
   */
  load(force = false): Promise<void> {
    return untrack(() => {
      const settled =
        this.status === 'ok' &&
        ['ok', 'unavailable'].includes(this.ggufStatus) &&
        !this.ggufSavedError;
      if (!this.#loading && (force || !settled))
        this.#loading = this.#read().finally(() => {
          this.#loading = null;
        });
      return this.#loading ?? Promise.resolve();
    });
  }

  async #read() {
    if (this.status !== 'ok') this.status = 'loading';
    if (this.ggufStatus !== 'ok') this.ggufStatus = 'loading';
    const signal = AbortSignal.timeout(TIMEOUT_MS);
    const [catalog, profiles, gguf] = await Promise.allSettled([
      api.profileCatalog(signal),
      api.profiles(signal),
      api.ggufCatalog(signal),
    ]);
    try {
      if (catalog.status === 'rejected') throw catalog.reason;
      if (profiles.status === 'rejected') throw profiles.reason;
      const cat = parseCatalog(catalog.value);
      if (!cat) throw new Error('The controller sent a catalog this page cannot read.');
      this.catalog = cat;
      this.saved = parseProfiles(profiles.value, cat);
      this.status = 'ok';
      this.error = null;
    } catch (e) {
      this.status = failure(e);
      this.error = errorText(e);
    }
    try {
      if (gguf.status === 'rejected') throw gguf.reason;
      const cat = parseGgufCatalog(gguf.value);
      if (!cat) throw new Error('The controller sent a GGUF catalog this page cannot read.');
      this.gguf = cat;
      this.ggufStatus = 'ok';
      this.ggufError = null;
    } catch (e) {
      this.ggufStatus = failure(e);
      this.ggufError = errorText(e);
    }
    this.ggufSavedError = profiles.status === 'rejected' ? errorText(profiles.reason) : null;
    if (profiles.status === 'fulfilled') this.ggufSaved = parseGgufProfiles(profiles.value);
  }

  upsertGguf(p: SavedGgufProfile) {
    this.ggufSaved = [p, ...this.ggufSaved.filter((x) => x.revision !== p.revision)];
  }

  upsert(p: SavedProfile) {
    this.saved = [p, ...this.saved.filter((x) => x.revision !== p.revision)];
  }
}

export const profileStore = new ProfileStore();
