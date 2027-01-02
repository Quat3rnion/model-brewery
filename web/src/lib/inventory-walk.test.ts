import { afterEach, describe, expect, it, vi } from 'vitest';
import { SvelteMap } from 'svelte/reactivity';
import { brewery } from './store.svelte';
import { expectedSourceSha, InventoryWalker } from './inventory-walk.svelte';
import type { JobDetail, JobSummary } from './types';

const SHA_A = 'a'.repeat(64);
const SHA_B = 'b'.repeat(64);

const invJob = (id: string, state: string, offset = 0, sha?: string): JobSummary => ({
  id,
  kind: 'weight_inspect',
  host: 'worker-a',
  state,
  input_ids: ['src-1'],
  options: { mode: 'inventory', offset, limit: 128, ...(sha ? { source_sha256: sha } : {}) },
});

const invDetail = (job: JobSummary, sha = SHA_A, nextOffset: number | null = null): JobDetail => ({
  ...job,
  result: {
    report: {
      mode: 'inventory',
      source_format: 'gguf',
      source_sha256: sha,
      offset: Number(job.options?.offset ?? 0),
      total: nextOffset === null ? 1 : 2,
      next_offset: nextOffset,
      tensors: [{ name: `t${job.options?.offset ?? 0}`, dtype: 'F32', shape: [2, 2], elements: 4 }],
    },
  },
});

afterEach(() => {
  brewery.details = {};
});

describe('expectedSourceSha', () => {
  it('prefers bundle_sha256 for HF models and falls back to sha256', () => {
    expect(expectedSourceSha({ kind: 'hf', bundle_sha256: SHA_A, sha256: SHA_B })).toBe(SHA_A);
    expect(expectedSourceSha({ kind: 'hf', bundle_sha256: 'not-a-sha', sha256: SHA_B })).toBe(
      SHA_B,
    );
    expect(expectedSourceSha({ kind: 'gguf', bundle_sha256: SHA_A, sha256: SHA_B })).toBe(SHA_B);
    expect(expectedSourceSha({ kind: 'gguf', sha256: 'bad' })).toBeUndefined();
  });
});

describe('InventoryWalker', () => {
  it('deduplicates detail loads per version and retries when version advances after an error', async () => {
    const loadDetail = vi.fn<(_: string) => Promise<JobDetail>>();
    const walker = new InventoryWalker({ loadDetail });
    const job = invJob('j1', 'succeeded');

    loadDetail.mockRejectedValueOnce(new Error('network blip'));
    walker.want(job, 1);
    walker.want(job, 1); // same version: deduplicated
    expect(loadDetail).toHaveBeenCalledTimes(1);
    await Promise.resolve();
    await Promise.resolve();
    expect(walker.detailError('j1')).toBe('network blip');

    // Next snapshot version retries and clears the error on success.
    loadDetail.mockResolvedValueOnce(invDetail(job));
    walker.want(job, 2);
    expect(loadDetail).toHaveBeenCalledTimes(2);
    await Promise.resolve();
    await Promise.resolve();
    expect(walker.detailError('j1')).toBeUndefined();
  });

  it('validates loaded details and excludes rejected jobs from collectJobs', async () => {
    const loadDetail = vi.fn<(_: string) => Promise<JobDetail>>();
    const walker = new InventoryWalker({
      loadDetail,
      validate: (_id, detail) =>
        (detail.result as { report?: { source_sha256?: string } })?.report?.source_sha256 === SHA_A
          ? null
          : 'Digest mismatch',
    });

    const bad = invJob('bad', 'succeeded');
    const good = invJob('good', 'succeeded');
    loadDetail.mockResolvedValueOnce(invDetail(bad, SHA_B));
    walker.want(bad, 1);
    await Promise.resolve();
    await Promise.resolve();
    expect(walker.rejection('bad')).toBe('Digest mismatch');
    expect(walker.details.bad).toBeUndefined();

    loadDetail.mockResolvedValueOnce(invDetail(good, SHA_A));
    walker.want(good, 1);
    await Promise.resolve();
    await Promise.resolve();
    expect(walker.rejection('good')).toBeUndefined();
    expect(walker.details.good?.id).toBe('good');

    const collected = walker.collectJobs([bad, good], [good]);
    expect(collected.map((j) => j.id)).toEqual(['good']);
  });

  it('supports preReject, restart superseding, requests, and canRestart', () => {
    const walker = new InventoryWalker({ validate: () => null });
    const j1 = invJob('j1', 'succeeded', 0);
    walker.want(j1, 1, 'Pre-existing walk error');
    expect(walker.rejection('j1')).toBe('Pre-existing walk error');

    const plain = new InventoryWalker();
    const p1 = invJob('p1', 'succeeded', 0);
    brewery.details = { p1: invDetail(p1, SHA_A, 1) };
    const source = { id: 'src-1', host: 'worker-a' };
    const walk = plain.walk(source, [p1], { format: 'gguf' });
    expect(plain.canRestart(walk, true)).toBe(true);
    expect(plain.canRestart(walk, false)).toBe(false);

    const reqs = plain.requests(source, walk, false);
    expect(reqs.need?.options).toMatchObject({ offset: 1, source_sha256: SHA_A });
    expect(reqs.firstPage.options).toMatchObject({ offset: 0 });

    const restarts = new SvelteMap<string, Set<string>>();
    plain.markRestart(restarts, 'src-1', [p1], 'src-1', 'p2');
    expect(restarts.get('src-1')?.has('p1')).toBe(true);
    expect(plain.collectJobs([p1], [], { restarted: restarts.get('src-1') })).toEqual([]);
  });
});
