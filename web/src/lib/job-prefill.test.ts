import { describe, expect, it } from 'vitest';
import {
  canCloneJob,
  formatIndexList,
  JobPrefillStore,
  prefillFromJob,
  prefillHash,
  quickActionsForModel,
} from './job-prefill.svelte';
import type { JobDetail, JobSummary, Model } from './types';

function makeJob(kind: string, overrides: Partial<JobDetail> = {}): JobDetail {
  return {
    id: 'job-1',
    kind,
    state: 'failed',
    host: 'worker-a',
    input_ids: [],
    options: {},
    ...overrides,
  };
}

describe('job-prefill', () => {
  it('identifies cloneable job kinds', () => {
    for (const kind of [
      'compare',
      'trace',
      'inspect',
      'plan',
      'convert',
      'verify',
      'evaluate',
      'baseline',
      'generate',
      'benchmark',
      'transfer',
      'transfer_preview',
    ]) {
      expect(canCloneJob(kind)).toBe(true);
    }
    for (const kind of ['hf_download', 'weight_apply', 'heretic', 'cache_cleanup']) {
      expect(canCloneJob(kind)).toBe(false);
    }
  });

  it('formats sorted index lists into compact ranges', () => {
    expect(formatIndexList([0, 1, 2, 3, 8, 10, 11])).toBe('0-3, 8, 10-11');
    expect(formatIndexList([5, 5, 2, 3])).toBe('2-3, 5');
    expect(formatIndexList([])).toBe('');
    expect(formatIndexList('not-an-array')).toBeUndefined();
  });

  it('prefills compare jobs with saved or typed prompts and GPU options', () => {
    const saved = prefillFromJob(
      makeJob('compare', {
        input_ids: ['gguf-a', 'gguf-b'],
        prompt_id: 'p1',
        options: {
          n: 32,
          threads: 8,
          think: true,
          raw: false,
          gpu_device: 'CUDA0',
          gpu_layers: 12,
        },
      }),
    );
    expect(saved).toEqual({
      target: 'compare',
      host: 'worker-a',
      a: 'gguf-a',
      b: 'gguf-b',
      promptMode: 'saved',
      promptId: 'p1',
      promptText: undefined,
      n: 32,
      threads: 8,
      think: true,
      raw: false,
      useGpu: true,
      gpuDevice: 'CUDA0',
      gpuLayers: 12,
    });
    expect(prefillHash(saved!)).toBe('#/compare');

    const typed = prefillFromJob(
      makeJob('compare', {
        input_ids: ['gguf-a', 'gguf-b'],
        prompt_text: 'Hello world',
        options: { n: 16 },
      }),
    );
    expect(typed).toMatchObject({
      target: 'compare',
      promptMode: 'text',
      promptText: 'Hello world',
      useGpu: false,
    });
  });

  it('prefills trace jobs including prompts, ranges, cap, patches and ablation', () => {
    const trace = prefillFromJob(
      makeJob('trace', {
        input_ids: ['gguf-a'],
        options: {
          prompts: ['Prompt A', 'Prompt B'],
          layers: [0, 1, 2, 8],
          roles: ['l_out', 'ffn_out', 'unknown_role'],
          positions: [0, 1, 2],
          top_k: 10,
          byte_cap: 4 * (1 << 20),
          full_dump: true,
          intervention_artifact: { id: 'art-1', version: 3 },
          activation_patches: [
            {
              source_job_id: 'trace-0',
              source_prompt: 1,
              layer: 2,
              role: 'attn_out',
              positions: [0, 1],
            },
          ],
          interventions: [{ op: 'zero_expert', layer: 1, expert: 7, positions: [0, 2] }],
        },
      }),
    );
    expect(trace).toEqual({
      target: 'trace',
      model: 'gguf-a',
      host: 'worker-a',
      prompts: ['Prompt A', 'Prompt B'],
      layers: '0-2, 8',
      roles: ['l_out', 'ffn_out'],
      positions: '0-2',
      topK: 10,
      capMiB: 4,
      fullDump: true,
      artifactId: 'art-1',
      artifactVersion: 3,
      patches: [{ source: 'trace-0', prompt: 2, layer: '2', role: 'attn_out', positions: '0-1' }],
      ablate: true,
      ablationLayer: 1,
      ablationExpert: 7,
      ablationPositions: '0, 2',
    });
    expect(prefillHash(trace!)).toBe('#/trace');
  });

  it('prefills convert diagnostic steps including pool auto-host and extras', () => {
    const conv = prefillFromJob(
      makeJob('convert', {
        host: 'worker-b',
        requested_host: 'auto',
        input_ids: ['source-a', 'vision-1'],
        options: {
          profile: 'ht43',
          vision: 1,
          ht_backend: 'cpu',
          seed: 42,
          threads: 16,
          ht_beam: 8,
        },
      }),
    );
    expect(conv).toEqual({
      target: 'convert',
      step: 'convert',
      source: 'source-a',
      bundle: undefined,
      host: undefined,
      anyHost: true,
      profile: 'ht43',
      extras: { vision: 'vision-1' },
      ht_backend: 'cpu',
      i4r_backend: undefined,
      q4cp_backend: undefined,
      decode_backend: undefined,
      seed: 42,
      threads: 16,
      ht_beam: 8,
    });
    expect(prefillHash(conv!)).toBe('#/convert');

    const verify = prefillFromJob(
      makeJob('verify', {
        input_ids: ['source-a', 'bundle-a'],
        options: { decode_backend: 'hip' },
      }),
    );
    expect(verify).toMatchObject({
      target: 'convert',
      step: 'verify',
      source: 'source-a',
      bundle: 'bundle-a',
      decode_backend: 'hip',
    });
  });

  it('prefills evaluate, baseline, and generate jobs', () => {
    expect(
      prefillFromJob(
        makeJob('evaluate', {
          input_ids: ['bundle-a', 'ref-file'],
        }),
      ),
    ).toMatchObject({
      target: 'evaluate',
      section: 'evaluate',
      bundle: 'bundle-a',
      baseMode: 'file',
      baseFile: 'ref-file',
    });

    expect(
      prefillFromJob(
        makeJob('evaluate', {
          input_ids: ['bundle-a'],
          options: { baseline_source: 'ep-1' },
        }),
      ),
    ).toMatchObject({
      target: 'evaluate',
      section: 'evaluate',
      baseMode: 'source',
      source: 'ep-1',
    });

    expect(
      prefillFromJob(
        makeJob('baseline', {
          input_ids: [],
          options: { baseline_source: 'ep-1' },
        }),
      ),
    ).toMatchObject({
      target: 'evaluate',
      section: 'baseline',
      baseMode: 'source',
      source: 'ep-1',
    });

    expect(
      prefillFromJob(
        makeJob('generate', {
          input_ids: ['bundle-a'],
          prompt_text: 'Say hi',
          options: { max_tokens: 64 },
        }),
      ),
    ).toMatchObject({
      target: 'evaluate',
      section: 'generate',
      bundle: 'bundle-a',
      promptMode: 'text',
      promptText: 'Say hi',
      maxTokens: 64,
    });
  });

  it('prefills benchmark and transfer jobs and rejects unsupported kinds', () => {
    const bench = prefillFromJob(
      makeJob('benchmark', {
        options: { benchmark_target: 'ep-1', benchmarks: ['smoke', 'mmlu'] },
      }),
    );
    expect(bench).toEqual({
      target: 'benchmarks',
      hostId: 'worker-a',
      targetId: 'ep-1',
      suites: ['smoke', 'mmlu'],
    });
    expect(prefillHash(bench!)).toBe('#/benchmarks');

    const tx = prefillFromJob(
      makeJob('transfer_preview', {
        host: 'worker-b',
        input_ids: ['gguf-a', 'source-a'],
      }),
    );
    expect(tx).toEqual({
      target: 'transfers',
      dest: 'worker-b',
      inputIds: ['gguf-a', 'source-a'],
    });
    expect(prefillHash(tx!)).toBe('#/transfers');

    expect(prefillFromJob(makeJob('hf_download') as JobSummary)).toBeNull();
  });

  it('builds compatible quick actions per model kind and omits unavailable entries', () => {
    const base: Omit<Model, 'kind'> = { id: 'm1', host: 'worker-a', path: '/m', available: true };
    expect(quickActionsForModel({ ...base, kind: 'gguf' }).map((a) => a.label)).toEqual([
      'Convert',
      'Trace',
      'Compare',
      'Transfer',
    ]);
    expect(quickActionsForModel({ ...base, kind: 'hf' }).map((a) => a.label)).toEqual([
      'Convert',
      'Transfer',
    ]);
    expect(quickActionsForModel({ ...base, kind: 'hgn' }).map((a) => a.label)).toEqual([
      'Convert',
      'Trace',
      'Evaluate',
      'Transfer',
    ]);
    expect(quickActionsForModel({ ...base, kind: 'ht43' }).map((a) => a.label)).toEqual([
      'Evaluate',
      'Transfer',
    ]);
    const sfActions = quickActionsForModel({ ...base, kind: 'safetensors' });
    expect(sfActions.map((a) => a.label)).toEqual(['Convert', 'Transfer']);
    expect(prefillHash(sfActions[0].prefill)).toBe('#/convert?format=gguf');
    expect(
      quickActionsForModel({ ...base, kind: 'gguf', host: 'backend-hf' }).map((a) => a.label),
    ).toEqual(['Convert', 'Trace', 'Compare']);
    expect(quickActionsForModel({ ...base, kind: 'gguf', available: false })).toEqual([]);
  });

  it('delivers staged prefills one-shot only to the matching target', () => {
    const store = new JobPrefillStore();
    expect(store.take('compare')).toBeNull();
    const hash = store.stage({ target: 'compare', a: 'gguf-a' });
    expect(hash).toBe('#/compare');
    expect(store.take('trace')).toBeNull();
    expect(store.pending).not.toBeNull();
    expect(store.take('compare')).toEqual({ target: 'compare', a: 'gguf-a' });
    expect(store.take('compare')).toBeNull();

    store.stage({ target: 'transfers', dest: 'worker-b' });
    store.clear();
    expect(store.pending).toBeNull();
  });
});
