import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { api, ApiError } from './api';
import { ProfileStore } from './profiles.svelte';

const fixture = (name: string) =>
  JSON.parse(
    readFileSync(new URL(`../../../crates/controller/src/${name}`, import.meta.url), 'utf8'),
  );
const reads = () => [
  vi.mocked(api.profileCatalog),
  vi.mocked(api.profiles),
  vi.mocked(api.ggufCatalog),
];
beforeEach(() => {
  vi.spyOn(api, 'profileCatalog').mockResolvedValue(fixture('profile_catalog.json'));
  vi.spyOn(api, 'ggufCatalog').mockResolvedValue(fixture('gguf_catalog.json'));
  vi.spyOn(api, 'profiles').mockResolvedValue([]);
});
afterEach(() => {
  vi.restoreAllMocks();
});

it('reads each endpoint once while it loads and after it loaded', async () => {
  const store = new ProfileStore();
  await Promise.all([store.load(), store.load()]);
  await store.load();
  expect(store.status).toBe('ok');
  expect(store.ggufStatus).toBe('ok');
  for (const read of reads()) expect(read).toHaveBeenCalledTimes(1);
});

it('a failed HGN catalog leaves the GGUF catalog usable, and a retry reads again', async () => {
  vi.mocked(api.profileCatalog).mockRejectedValueOnce(new ApiError('storage failed', 500));
  const store = new ProfileStore();
  await store.load();
  expect(store.status).toBe('error');
  expect(store.error).toBe('storage failed');
  expect(store.ggufStatus).toBe('ok');
  expect(store.gguf).not.toBeNull();
  await store.load(true);
  expect(store.status).toBe('ok');
});

it('a failed GGUF catalog leaves the HGN profiles usable and says why', async () => {
  vi.mocked(api.ggufCatalog).mockRejectedValue(new ApiError('no route', 404));
  const store = new ProfileStore();
  await store.load();
  expect(store.status).toBe('ok');
  expect(store.ggufStatus).toBe('unavailable');
  // A controller without the catalog is a settled answer.
  await store.load();
  expect(api.ggufCatalog).toHaveBeenCalledTimes(1);
});

it('reports saved GGUF revisions that did not load', async () => {
  vi.mocked(api.profiles).mockRejectedValue(new ApiError('storage failed', 500));
  const store = new ProfileStore();
  await store.load();
  expect(store.ggufStatus).toBe('ok');
  expect(store.ggufSavedError).toBe('storage failed');
});
