import { BUNDLE_KINDS, CONVERT_SOURCE_KINDS, EXTRA_INPUT_KINDS } from './format';
import { obj } from './reports';
import { PATCH_ROLES, TRACE_ROLES, type PatchForm, type TraceRole } from './weightspace';
import type { ConvertStep } from './convert';
import type { JobDetail, JobSummary, Model } from './types';

export type ComparePrefill = {
  target: 'compare';
  host?: string;
  a?: string;
  b?: string;
  promptMode?: 'saved' | 'text';
  promptId?: string;
  promptText?: string;
  n?: number;
  threads?: number;
  think?: boolean;
  raw?: boolean;
  useGpu?: boolean;
  gpuDevice?: string;
  gpuLayers?: number;
};

export type TracePrefill = {
  target: 'trace';
  model?: string;
  host?: string;
  prompts?: string[];
  layers?: string;
  roles?: TraceRole[];
  positions?: string;
  topK?: number;
  capMiB?: number | null;
  fullDump?: boolean;
  artifactId?: string;
  artifactVersion?: number;
  patches?: PatchForm[];
  ablate?: boolean;
  ablationLayer?: number;
  ablationExpert?: number;
  ablationPositions?: string;
};

export type ConvertPrefill = {
  target: 'convert';
  mode?: 'hgn' | 'gguf';
  step?: ConvertStep;
  source?: string;
  bundle?: string;
  host?: string;
  anyHost?: boolean;
  profile?: string;
  extras?: Partial<Record<(typeof EXTRA_INPUT_KINDS)[number], string>>;
  ht_backend?: string;
  i4r_backend?: string;
  q4cp_backend?: string;
  decode_backend?: string;
  seed?: number | null;
  threads?: number | null;
  ht_beam?: number | null;
};

export type EvaluatePrefill = {
  target: 'evaluate';
  section: 'evaluate' | 'baseline' | 'generate';
  host?: string;
  bundle?: string;
  baseMode?: 'none' | 'file' | 'source';
  baseFile?: string;
  source?: string;
  promptMode?: 'saved' | 'text';
  promptId?: string;
  promptText?: string;
  maxTokens?: number;
};

export type BenchmarksPrefill = {
  target: 'benchmarks';
  hostId?: string;
  targetId?: string;
  suites?: string[];
};

export type TransfersPrefill = {
  target: 'transfers';
  dest?: string;
  inputIds?: string[];
};

export type JobPrefill =
  | ComparePrefill
  | TracePrefill
  | ConvertPrefill
  | EvaluatePrefill
  | BenchmarksPrefill
  | TransfersPrefill;

export const CLONEABLE_KINDS: ReadonlySet<string> = new Set([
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
]);

const CONVERT_STEPS: ReadonlySet<string> = new Set(['inspect', 'plan', 'convert', 'verify']);
const VALID_TRACE_ROLES: ReadonlySet<string> = new Set([...TRACE_ROLES, 'final_norm']);
const VALID_PATCH_ROLES: ReadonlySet<string> = new Set(PATCH_ROLES);
const TRACE_MODEL_KINDS: ReadonlySet<string> = new Set(['gguf', 'hgn', 'hgn-v2']);
const MIB = 1 << 20;

export function canCloneJob(kind: string): boolean {
  return CLONEABLE_KINDS.has(kind);
}

/** Collapse sorted integer lists like [0, 1, 2, 3, 8] into "0-3, 8". */
export function formatIndexList(values: unknown): string | undefined {
  if (!Array.isArray(values)) return undefined;
  const nums = [
    ...new Set(
      values.filter((v): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 0),
    ),
  ].sort((a, b) => a - b);
  if (!nums.length) return '';
  const ranges: string[] = [];
  let start = nums[0];
  let end = nums[0];
  for (let i = 1; i < nums.length; i++) {
    if (nums[i] === end + 1) {
      end = nums[i];
    } else {
      ranges.push(start === end ? String(start) : `${start}-${end}`);
      start = end = nums[i];
    }
  }
  ranges.push(start === end ? String(start) : `${start}-${end}`);
  return ranges.join(', ');
}

function intOrUndefined(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isInteger(v) ? v : undefined;
}

function strOrUndefined(v: unknown): string | undefined {
  return typeof v === 'string' && v ? v : undefined;
}

function concreteHost(job: JobSummary): string | undefined {
  if (job.requested_host === 'auto') return undefined;
  if (job.host && job.host !== 'auto') return job.host;
  return undefined;
}

/** Build a one-shot form prefill payload from an existing job summary or detail. */
export function prefillFromJob(job: JobSummary | JobDetail): JobPrefill | null {
  if (!canCloneJob(job.kind)) return null;
  const opts = obj(job.options) ?? {};
  const promptText =
    'prompt_text' in job && typeof job.prompt_text === 'string' ? job.prompt_text : undefined;
  const host = concreteHost(job);

  if (job.kind === 'compare') {
    const gpuDevice = strOrUndefined(opts.gpu_device);
    const gpuLayers = intOrUndefined(opts.gpu_layers);
    const hasSaved = typeof job.prompt_id === 'string' && job.prompt_id.length > 0;
    const promptMode = hasSaved ? 'saved' : promptText !== undefined ? 'text' : undefined;
    return {
      target: 'compare',
      host,
      a: job.input_ids[0],
      b: job.input_ids[1],
      promptMode,
      promptId: hasSaved ? job.prompt_id! : undefined,
      promptText: promptMode === 'text' ? promptText : undefined,
      n: intOrUndefined(opts.n),
      threads: intOrUndefined(opts.threads),
      think: opts.think === true,
      raw: opts.raw === true,
      useGpu: !!(gpuDevice || gpuLayers !== undefined),
      gpuDevice: gpuDevice ?? '',
      gpuLayers,
    };
  }

  if (job.kind === 'trace') {
    const promptsRaw = Array.isArray(opts.prompts)
      ? opts.prompts.filter((p): p is string => typeof p === 'string')
      : promptText !== undefined
        ? [promptText]
        : undefined;
    const rolesRaw = Array.isArray(opts.roles)
      ? opts.roles.filter((r): r is TraceRole => typeof r === 'string' && VALID_TRACE_ROLES.has(r))
      : undefined;
    const byteCap =
      typeof opts.byte_cap === 'number' && Number.isFinite(opts.byte_cap) && opts.byte_cap > 0
        ? Number((opts.byte_cap / MIB).toFixed(3))
        : null;
    const artifact = obj(opts.intervention_artifact);
    const patchesRaw = Array.isArray(opts.activation_patches)
      ? opts.activation_patches.flatMap((raw): PatchForm[] => {
          const p = obj(raw);
          if (!p || typeof p.source_job_id !== 'string') return [];
          const role =
            typeof p.role === 'string' && VALID_PATCH_ROLES.has(p.role)
              ? (p.role as TraceRole)
              : 'l_out';
          const prompt =
            typeof p.source_prompt === 'number' && Number.isInteger(p.source_prompt)
              ? p.source_prompt + 1
              : 1;
          const layer =
            typeof p.layer === 'number' && Number.isInteger(p.layer) ? String(p.layer) : '0';
          const positions = formatIndexList(p.positions) ?? '0';
          return [{ source: p.source_job_id, prompt, layer, role, positions }];
        })
      : undefined;
    const interventions = Array.isArray(opts.interventions)
      ? opts.interventions.map(obj).filter((x): x is Record<string, unknown> => !!x)
      : [];
    const zeroExpert = interventions.find((x) => x.op === 'zero_expert');
    return {
      target: 'trace',
      model: job.input_ids[0],
      host,
      prompts: promptsRaw && promptsRaw.length ? promptsRaw : undefined,
      layers: formatIndexList(opts.layers),
      roles: rolesRaw && rolesRaw.length ? rolesRaw : undefined,
      positions: formatIndexList(opts.positions),
      topK: intOrUndefined(opts.top_k),
      capMiB: byteCap,
      fullDump: opts.full_dump === true,
      artifactId: strOrUndefined(artifact?.id),
      artifactVersion: intOrUndefined(artifact?.version),
      patches: patchesRaw,
      ablate: !!zeroExpert,
      ablationLayer: intOrUndefined(zeroExpert?.layer),
      ablationExpert: intOrUndefined(zeroExpert?.expert),
      ablationPositions: zeroExpert ? formatIndexList(zeroExpert.positions) : undefined,
    };
  }

  if (CONVERT_STEPS.has(job.kind)) {
    const step = job.kind as ConvertStep;
    const extras: Partial<Record<(typeof EXTRA_INPUT_KINDS)[number], string>> = {};
    for (const k of EXTRA_INPUT_KINDS) {
      const idx = opts[k];
      if (
        typeof idx === 'number' &&
        Number.isInteger(idx) &&
        idx >= 0 &&
        idx < job.input_ids.length
      ) {
        extras[k] = job.input_ids[idx];
      }
    }
    return {
      target: 'convert',
      step,
      source: job.input_ids[0],
      bundle: step === 'verify' ? job.input_ids[1] : undefined,
      host,
      anyHost: step === 'convert' && (job.requested_host === 'auto' || job.host === 'auto'),
      profile: strOrUndefined(opts.profile),
      extras,
      ht_backend: strOrUndefined(opts.ht_backend),
      i4r_backend: strOrUndefined(opts.i4r_backend),
      q4cp_backend: strOrUndefined(opts.q4cp_backend),
      decode_backend: strOrUndefined(opts.decode_backend),
      seed: intOrUndefined(opts.seed) ?? null,
      threads: intOrUndefined(opts.threads) ?? null,
      ht_beam: intOrUndefined(opts.ht_beam) ?? null,
    };
  }

  if (job.kind === 'evaluate') {
    const baselineSource = strOrUndefined(opts.baseline_source);
    const baseFile = job.input_ids[1];
    const baseMode = baseFile ? 'file' : baselineSource ? 'source' : 'none';
    return {
      target: 'evaluate',
      section: 'evaluate',
      host,
      bundle: job.input_ids[0],
      baseMode,
      baseFile,
      source: baselineSource,
    };
  }

  if (job.kind === 'baseline') {
    const baselineSource = strOrUndefined(opts.baseline_source);
    const baseFile = job.input_ids[0];
    const baseMode = baseFile ? 'file' : 'source';
    return {
      target: 'evaluate',
      section: 'baseline',
      host,
      baseMode,
      baseFile,
      source: baselineSource,
    };
  }

  if (job.kind === 'generate') {
    const hasSaved = typeof job.prompt_id === 'string' && job.prompt_id.length > 0;
    const promptMode = hasSaved ? 'saved' : promptText !== undefined ? 'text' : undefined;
    return {
      target: 'evaluate',
      section: 'generate',
      host,
      bundle: job.input_ids[0],
      promptMode,
      promptId: hasSaved ? job.prompt_id! : undefined,
      promptText: promptMode === 'text' ? promptText : undefined,
      maxTokens: intOrUndefined(opts.max_tokens),
    };
  }

  if (job.kind === 'benchmark') {
    const suites = Array.isArray(opts.benchmarks)
      ? opts.benchmarks.filter((s): s is string => typeof s === 'string' && s.length > 0)
      : undefined;
    return {
      target: 'benchmarks',
      hostId: host,
      targetId: strOrUndefined(opts.benchmark_target),
      suites,
    };
  }

  if (job.kind === 'transfer' || job.kind === 'transfer_preview') {
    return {
      target: 'transfers',
      dest: host,
      inputIds: [...job.input_ids],
    };
  }

  return null;
}

export function prefillHash(prefill: JobPrefill): string {
  switch (prefill.target) {
    case 'compare':
      return '#/compare';
    case 'trace':
      return '#/trace';
    case 'convert':
      return prefill.mode === 'gguf' ? '#/convert?format=gguf' : '#/convert';
    case 'evaluate':
      return '#/evaluate';
    case 'benchmarks':
      return '#/benchmarks';
    case 'transfers':
      return '#/transfers';
  }
}

export interface ModelQuickAction {
  label: string;
  prefill: JobPrefill;
}

/** Quick-action links offered for a Library entry, based on its kind and availability. */
export function quickActionsForModel(model: Model): ModelQuickAction[] {
  if (model.available === false) return [];
  const actions: ModelQuickAction[] = [];
  if (CONVERT_SOURCE_KINDS.has(model.kind)) {
    actions.push({
      label: 'Convert',
      prefill: { target: 'convert', mode: 'hgn', source: model.id },
    });
  } else if (model.kind === 'safetensors') {
    actions.push({
      label: 'Convert',
      prefill: { target: 'convert', mode: 'gguf', source: model.id },
    });
  }
  if (TRACE_MODEL_KINDS.has(model.kind)) {
    actions.push({ label: 'Trace', prefill: { target: 'trace', model: model.id } });
  }
  if (model.kind === 'gguf') {
    actions.push({ label: 'Compare', prefill: { target: 'compare', a: model.id } });
  }
  if (BUNDLE_KINDS.has(model.kind)) {
    actions.push({
      label: 'Evaluate',
      prefill: { target: 'evaluate', section: 'evaluate', bundle: model.id },
    });
  }
  if (model.host !== 'backend-hf') {
    actions.push({ label: 'Transfer', prefill: { target: 'transfers', inputIds: [model.id] } });
  }
  return actions;
}

/**
 * One-shot prefill mailbox used when navigating from Jobs or Library into a
 * submission view. The destination view calls `take(target)` to consume it once.
 */
export class JobPrefillStore {
  pending = $state.raw<JobPrefill | null>(null);

  stage(prefill: JobPrefill): string {
    this.pending = prefill;
    return prefillHash(prefill);
  }

  take<T extends JobPrefill['target']>(target: T): Extract<JobPrefill, { target: T }> | null {
    const current = this.pending;
    if (!current || current.target !== target) return null;
    this.pending = null;
    return current as Extract<JobPrefill, { target: T }>;
  }

  clear() {
    this.pending = null;
  }
}

export const jobPrefill = new JobPrefillStore();

export function openWithPrefill(prefill: JobPrefill): void {
  const hash = jobPrefill.stage(prefill);
  if (typeof location !== 'undefined') location.hash = hash;
}
