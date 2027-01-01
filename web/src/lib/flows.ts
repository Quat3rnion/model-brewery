import type { Blocker } from './blockers';
import type {
  FlowChildState,
  FlowDetail,
  FlowStatus,
  FlowStep,
  FlowStepKind,
  FlowStepStatus,
  NewFlow,
  NewFlowStep,
} from './contract.gen';
import { shortHash, type Tone } from './format';

export const FLOW_QUALIFICATION = 'not release-qualified' as const;
export const MAX_FLOW_STEPS = 16;

export type FlowTemplateId = 'stock_ablit_publish' | 'quantize_publish' | 'custom';

export const FLOW_TEMPLATES: { id: FlowTemplateId; label: string; description: string }[] = [
  {
    id: 'stock_ablit_publish',
    label: 'Stock + Abliterated → Quantize → HF Upload',
    description:
      'Runs stock GGUF conversion in parallel with scratch creation, your chosen abliteration method (Rogue Rotation, Heretic, Norm-Preserving Biprojected, or Contrastive LoRA / DPO), and abliterated GGUF export, then pauses for review before uploading both repos.',
  },
  {
    id: 'quantize_publish',
    label: 'Quantize → HF Upload',
    description:
      'Converts a Library model to GGUF, pauses for review (unless pre-authorized and passed), and uploads to Hugging Face.',
  },
  {
    id: 'custom',
    label: 'Custom DAG',
    description:
      'Define up to 16 steps as JSON with explicit dependencies and typed source bindings.',
  },
];

export type AbliterationMethod =
  'rotation_search' | 'heretic' | 'biprojected_abliterate' | 'contrastive_lora';
export const ABLITERATION_METHODS: { id: AbliterationMethod; label: string; hint: string }[] = [
  {
    id: 'rotation_search',
    label: 'Rogue Rotation',
    hint: 'Iterative neuron-rotation search with local judge rounds.',
  },
  { id: 'heretic', label: 'Heretic', hint: 'Pinned offline Heretic study on a GPU lane.' },
  {
    id: 'biprojected_abliterate',
    label: 'Norm-Preserving Biprojected',
    hint: 'Directional projection across a layer band with kernel weighting.',
  },
  {
    id: 'contrastive_lora',
    label: 'Contrastive LoRA / DPO',
    hint: 'Bounded KL-anchored LoRA fine-tuning on the fit split, merged into BF16.',
  },
];

export const ROTATION_WINDOWS = ['first', 'anchor', 'matched', 'reasoning', 'dual'] as const;
export type RotationWindow = '' | (typeof ROTATION_WINDOWS)[number];

export type BiprojectedVariant = 'norm_preserving' | 'projected' | 'plain';
export type BiprojectedKernelShape = 'gaussian' | 'triangle' | 'flat';

const FLOW_STEP_KINDS: ReadonlySet<string> = new Set([
  'convert',
  'create_scratch',
  'rotation_search',
  'biprojected_abliterate',
  'heretic',
  'contrastive_lora',
  'export_lora',
  'approval_gate',
  'publish_hf',
]);

export interface FlowTemplateInput {
  template: FlowTemplateId;
  abliterationMethod: AbliterationMethod;
  name: string;
  sourceModelId: string;
  stockHost: string;
  stockPreset: string;
  ablitHost: string;
  ablitPreset: string;
  assetsId: string;
  evaluationSet: string;
  // Rogue rotation options
  rounds: string;
  rowsPerSide: string;
  kFrac: string;
  guardRatio: string;
  window: RotationWindow;
  band: string;
  densePath: boolean;
  dodges: boolean;
  maxDrift: string;
  autoContinueRound1: boolean;
  // Heretic options
  hereticProfile: string;
  hereticTrials: string;
  hereticTrialIndex: string;
  hereticSeed: string;
  hereticHost: string;
  // Biprojected options
  biprojectedMode: 'evaluation_set' | 'direction';
  biprojectedDirectionId: string;
  biprojectedDirectionLayer: string;
  biprojectedVariant: BiprojectedVariant;
  biprojectedFirstLayer: string;
  biprojectedLastLayer: string;
  biprojectedKernelShape: BiprojectedKernelShape;
  biprojectedKernelPeak: string;
  biprojectedKernelWidth: string;
  biprojectedKernelMinWeight: string;
  biprojectedAlpha: string;
  biprojectedIncludeEmbeddings: boolean;
  // Contrastive LoRA / DPO options
  cloraRank: string;
  cloraAlpha: string;
  cloraSteps: string;
  cloraLearningRate: string;
  cloraKlBeta: string;
  cloraMaxRowsPerSide: string;
  cloraMerge: boolean;
  // Publish & policy
  stockRepoId: string;
  ablitRepoId: string;
  preauthorizePublish: boolean;
  failFast: boolean;
  customStepsJson: string;
}

export const DEFAULT_CUSTOM_STEPS_JSON = JSON.stringify(
  [
    {
      step_id: 'stock_convert',
      kind: 'convert',
      depends_on: [],
      config: {
        source: { model_id: '' },
        format: 'gguf',
        options: { preset: 'Q8_0' },
      },
    },
  ],
  null,
  2,
);

export const DEFAULT_FLOW_INPUT: FlowTemplateInput = {
  template: 'stock_ablit_publish',
  abliterationMethod: 'rotation_search',
  name: '',
  sourceModelId: '',
  stockHost: '',
  stockPreset: 'Q8_0',
  ablitHost: '',
  ablitPreset: 'Q8_0',
  assetsId: '',
  evaluationSet: '',
  rounds: '',
  rowsPerSide: '',
  kFrac: '',
  guardRatio: '',
  window: '',
  band: '',
  densePath: false,
  dodges: false,
  maxDrift: '',
  autoContinueRound1: false,
  hereticProfile: '',
  hereticTrials: '1',
  hereticTrialIndex: '0',
  hereticSeed: '0',
  hereticHost: '',
  biprojectedMode: 'evaluation_set',
  biprojectedDirectionId: '',
  biprojectedDirectionLayer: '16',
  biprojectedVariant: 'norm_preserving',
  biprojectedFirstLayer: '8',
  biprojectedLastLayer: '24',
  biprojectedKernelShape: 'gaussian',
  biprojectedKernelPeak: '',
  biprojectedKernelWidth: '4',
  biprojectedKernelMinWeight: '0',
  biprojectedAlpha: '1',
  biprojectedIncludeEmbeddings: false,
  cloraRank: '16',
  cloraAlpha: '32',
  cloraSteps: '80',
  cloraLearningRate: '0.0001',
  cloraKlBeta: '0.1',
  cloraMaxRowsPerSide: '64',
  cloraMerge: true,
  stockRepoId: '',
  ablitRepoId: '',
  preauthorizePublish: false,
  failFast: true,
  customStepsJson: DEFAULT_CUSTOM_STEPS_JSON,
};

const REPO_PART = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;
const STEP_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const HF_TOKEN_LIKE = /\bhf_[A-Za-z0-9_-]{4,}\b/;
const HERETIC_PROFILE_RE = /^[a-z][a-z0-9_-]{0,63}$/;

export function validRepoId(value: string): boolean {
  const trimmed = value.trim();
  if (!trimmed || /\s/.test(trimmed)) return false;
  const parts = trimmed.split('/');
  if (parts.length !== 2) return false;
  const [owner, repo] = parts;
  return (
    REPO_PART.test(owner) &&
    REPO_PART.test(repo) &&
    !repo.endsWith('.git') &&
    !trimmed.includes('..')
  );
}

export function validOverrideReason(value: string): boolean {
  if (value === '') return true;
  if (value.trim() !== value || value.length > 512) return false;
  if (
    [...value].some((ch) => {
      const code = ch.codePointAt(0) ?? 0;
      return code < 0x20 || code === 0x7f;
    })
  )
    return false;
  return !HF_TOKEN_LIKE.test(value);
}

export function overrideReasonError(value: string, required: boolean): string | undefined {
  const trimmed = value.trim();
  if (!trimmed) {
    return required
      ? 'Enter an override reason before approving an artifact whose quality check did not pass.'
      : undefined;
  }
  if (!validOverrideReason(trimmed)) {
    return 'Use 1–512 printable characters without embedded hf_ tokens.';
  }
  return undefined;
}

function parseOptionalNumber(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const value = Number(trimmed);
  return Number.isFinite(value) ? value : Number.NaN;
}

function parseBand(raw: string): [number, number] | 'invalid' | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const parts = trimmed.split(',').map((part) => part.trim());
  if (parts.length !== 2 || parts.some((part) => !part)) return 'invalid';
  const low = Number(parts[0]);
  const high = Number(parts[1]);
  if (!Number.isFinite(low) || !Number.isFinite(high) || low < 0 || low >= high || high > 1) {
    return 'invalid';
  }
  return [low, high];
}

function convertConfig(
  source: Record<string, unknown>,
  host: string,
  preset: string,
  assetsId?: string,
): Record<string, unknown> {
  const config: Record<string, unknown> = {
    source,
    format: 'gguf',
  };
  if (host.trim()) config.host = host.trim();
  if (preset.trim()) config.options = { preset: preset.trim() };
  if (assetsId && assetsId.trim()) config.assets_id = assetsId.trim();
  return config;
}

function rotationConfig(input: FlowTemplateInput): Record<string, unknown> {
  const config: Record<string, unknown> = {
    source: { from_step: 'create_scratch', output: 'scratch_id' },
    set: input.evaluationSet.trim(),
  };
  const rounds = parseOptionalNumber(input.rounds);
  if (rounds !== null && Number.isInteger(rounds) && rounds >= 1 && rounds <= 16)
    config.rounds = rounds;
  const rows = parseOptionalNumber(input.rowsPerSide);
  if (rows !== null && Number.isInteger(rows) && rows >= 4) config.rows_per_side = rows;
  const kFrac = parseOptionalNumber(input.kFrac);
  if (kFrac !== null && Number.isFinite(kFrac) && kFrac > 0 && kFrac <= 0.5) config.k_frac = kFrac;
  const guardRatio = parseOptionalNumber(input.guardRatio);
  if (guardRatio !== null && Number.isFinite(guardRatio) && guardRatio >= 0 && guardRatio <= 100)
    config.guard_ratio = guardRatio;
  if (input.window) config.window = input.window;
  const band = parseBand(input.band);
  if (Array.isArray(band)) config.band = band;
  if (input.densePath) config.dense_path = true;
  if (input.dodges) config.dodges = true;
  const maxDrift = parseOptionalNumber(input.maxDrift);
  if (maxDrift !== null && Number.isFinite(maxDrift) && maxDrift > 0 && maxDrift <= 100)
    config.max_drift = maxDrift;
  if (input.autoContinueRound1) config.auto_continue_round1 = true;
  return config;
}

function hereticConfig(input: FlowTemplateInput): Record<string, unknown> {
  const config: Record<string, unknown> = {
    source: { from_step: 'create_scratch', output: 'scratch_id' },
    profile: input.hereticProfile.trim(),
    trials: Number(input.hereticTrials.trim() || '1'),
    trial_index: Number(input.hereticTrialIndex.trim() || '0'),
    seed: Number(input.hereticSeed.trim() || '0'),
  };
  if (input.hereticHost.trim()) config.host = input.hereticHost.trim();
  if (input.assetsId.trim()) config.assets_id = input.assetsId.trim();
  return config;
}

function biprojectedConfig(input: FlowTemplateInput): Record<string, unknown> {
  const peak = parseOptionalNumber(input.biprojectedKernelPeak);
  const kernel: Record<string, unknown> = {
    shape: input.biprojectedKernelShape,
    width: Number(input.biprojectedKernelWidth.trim() || '4'),
    min_weight: Number(input.biprojectedKernelMinWeight.trim() || '0'),
  };
  if (peak !== null && Number.isInteger(peak) && peak >= 0 && peak < 4096) {
    kernel.peak = peak;
  }
  const config: Record<string, unknown> = {
    source: { from_step: 'create_scratch', output: 'scratch_id' },
    variant: input.biprojectedVariant,
    first_layer: Number(input.biprojectedFirstLayer.trim()),
    last_layer: Number(input.biprojectedLastLayer.trim()),
    kernel,
    alpha: Number(input.biprojectedAlpha.trim() || '1'),
  };
  if (input.biprojectedMode === 'direction') {
    config.direction = {
      id: input.biprojectedDirectionId.trim(),
      version: 2,
      layer: Number(input.biprojectedDirectionLayer.trim()),
    };
  } else {
    config.evaluation_set = input.evaluationSet.trim();
  }
  if (input.biprojectedIncludeEmbeddings) config.include_embeddings = true;
  return config;
}

function contrastiveLoraConfig(input: FlowTemplateInput): Record<string, unknown> {
  return {
    source: { from_step: 'create_scratch', output: 'scratch_id' },
    set: input.evaluationSet.trim(),
    rank: Number(input.cloraRank.trim() || '16'),
    alpha: Number(input.cloraAlpha.trim() || '32'),
    steps: Number(input.cloraSteps.trim() || '80'),
    learning_rate: Number(input.cloraLearningRate.trim() || '0.0001'),
    kl_beta: Number(input.cloraKlBeta.trim() || '0.1'),
    max_rows_per_side: Number(input.cloraMaxRowsPerSide.trim() || '64'),
    merge: input.cloraMerge,
  };
}

function parseCustomSteps(raw: string): { steps: NewFlowStep[] | null; error: string | null } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    return {
      steps: null,
      error: `Custom DAG JSON could not be parsed: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
  if (!Array.isArray(parsed)) {
    return { steps: null, error: 'Custom DAG JSON must be an array of step objects.' };
  }
  if (parsed.length < 1 || parsed.length > MAX_FLOW_STEPS) {
    return { steps: null, error: `Custom DAG must contain between 1 and ${MAX_FLOW_STEPS} steps.` };
  }
  const seen = new Set<string>();
  const steps: NewFlowStep[] = [];
  for (let i = 0; i < parsed.length; i += 1) {
    const item = parsed[i];
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      return { steps: null, error: `Step ${i + 1} must be a JSON object.` };
    }
    const obj = item as Record<string, unknown>;
    if (typeof obj.step_id !== 'string' || !STEP_ID_RE.test(obj.step_id)) {
      return {
        steps: null,
        error: `Step ${i + 1} needs a valid step_id (1-64 ASCII letters, digits, _ or -).`,
      };
    }
    if (seen.has(obj.step_id)) {
      return { steps: null, error: `Duplicate step_id "${obj.step_id}".` };
    }
    seen.add(obj.step_id);
    if (typeof obj.kind !== 'string' || !FLOW_STEP_KINDS.has(obj.kind)) {
      return { steps: null, error: `Step "${obj.step_id}" has an unknown kind.` };
    }
    const dependsOn = obj.depends_on === undefined ? [] : obj.depends_on;
    if (!Array.isArray(dependsOn) || !dependsOn.every((dep) => typeof dep === 'string')) {
      return {
        steps: null,
        error: `Step "${obj.step_id}" depends_on must be an array of step IDs.`,
      };
    }
    const config = obj.config === undefined ? {} : obj.config;
    if (!config || typeof config !== 'object' || Array.isArray(config)) {
      return { steps: null, error: `Step "${obj.step_id}" config must be a JSON object.` };
    }
    steps.push({
      step_id: obj.step_id,
      kind: obj.kind as FlowStepKind,
      depends_on: dependsOn as string[],
      config: config as Record<string, unknown>,
    });
  }
  return { steps, error: null };
}

function findGraphError(steps: NewFlowStep[]): string | null {
  const byId = new Map<string, number>();
  steps.forEach((step, idx) => byId.set(step.step_id, idx));
  const indegree = new Array<number>(steps.length).fill(0);
  const dependents: number[][] = steps.map(() => []);
  for (let i = 0; i < steps.length; i += 1) {
    const seen = new Set<string>();
    for (const dep of steps[i].depends_on ?? []) {
      if (dep === steps[i].step_id) return `Step "${steps[i].step_id}" cannot depend on itself.`;
      if (seen.has(dep)) return `Step "${steps[i].step_id}" lists duplicate dependency "${dep}".`;
      seen.add(dep);
      const depIdx = byId.get(dep);
      if (depIdx === undefined)
        return `Step "${steps[i].step_id}" depends on unknown step "${dep}".`;
      indegree[i] += 1;
      dependents[depIdx].push(i);
    }
  }
  const queue: number[] = [];
  indegree.forEach((deg, idx) => {
    if (deg === 0) queue.push(idx);
  });
  let visited = 0;
  while (queue.length > 0) {
    const node = queue.shift()!;
    visited += 1;
    for (const next of dependents[node]) {
      indegree[next] -= 1;
      if (indegree[next] === 0) queue.push(next);
    }
  }
  if (visited !== steps.length) return 'Flow dependency graph contains a cycle.';
  return null;
}

export function buildTemplateFlow(input: FlowTemplateInput): NewFlow {
  const trimmedName = input.name.trim();
  const base: Omit<NewFlow, 'steps'> = {
    ...(trimmedName ? { name: trimmedName } : {}),
    preauthorize_publish: input.preauthorizePublish,
    fail_fast: input.failFast,
  };
  if (input.template === 'custom') {
    const { steps, error } = parseCustomSteps(input.customStepsJson);
    if (!steps || error) throw new Error(error ?? 'Invalid custom DAG steps.');
    return { ...base, steps };
  }
  const sourceModelId = input.sourceModelId.trim();
  if (input.template === 'quantize_publish') {
    return {
      ...base,
      steps: [
        {
          step_id: 'stock_convert',
          kind: 'convert',
          depends_on: [],
          config: convertConfig({ model_id: sourceModelId }, input.stockHost, input.stockPreset),
        },
        {
          step_id: 'approval_gate',
          kind: 'approval_gate',
          depends_on: ['stock_convert'],
          config: { skippable_when_preauthorized: input.preauthorizePublish },
        },
        {
          step_id: 'upload_stock',
          kind: 'publish_hf',
          depends_on: ['approval_gate'],
          config: {
            source: { from_step: 'stock_convert', output: 'artifact_model_id' },
            repo_id: input.stockRepoId.trim(),
          },
        },
      ],
    };
  }
  const method = input.abliterationMethod;
  const ablitStep: NewFlowStep =
    method === 'heretic'
      ? {
          step_id: 'heretic',
          kind: 'heretic',
          depends_on: ['create_scratch'],
          config: hereticConfig(input),
        }
      : method === 'biprojected_abliterate'
        ? {
            step_id: 'biprojected_abliterate',
            kind: 'biprojected_abliterate',
            depends_on: ['create_scratch'],
            config: biprojectedConfig(input),
          }
        : method === 'contrastive_lora'
          ? {
              step_id: 'contrastive_lora',
              kind: 'contrastive_lora',
              depends_on: ['create_scratch'],
              config: contrastiveLoraConfig(input),
            }
          : {
              step_id: 'rotation_search',
              kind: 'rotation_search',
              depends_on: ['create_scratch'],
              config: rotationConfig(input),
            };
  const ablitOutput = method === 'rotation_search' ? 'final_revision_id' : 'scratch_id';
  return {
    ...base,
    steps: [
      {
        step_id: 'stock_convert',
        kind: 'convert',
        depends_on: [],
        config: convertConfig({ model_id: sourceModelId }, input.stockHost, input.stockPreset),
      },
      {
        step_id: 'create_scratch',
        kind: 'create_scratch',
        depends_on: [],
        config: { source: { model_id: sourceModelId } },
      },
      ablitStep,
      {
        step_id: 'ablit_convert',
        kind: 'convert',
        depends_on: [ablitStep.step_id],
        config: convertConfig(
          { from_step: ablitStep.step_id, output: ablitOutput },
          input.ablitHost,
          input.ablitPreset,
          input.assetsId,
        ),
      },
      {
        step_id: 'approval_gate',
        kind: 'approval_gate',
        depends_on: ['stock_convert', 'ablit_convert'],
        config: { skippable_when_preauthorized: input.preauthorizePublish },
      },
      {
        step_id: 'upload_stock',
        kind: 'publish_hf',
        depends_on: ['approval_gate'],
        config: {
          source: { from_step: 'stock_convert', output: 'artifact_model_id' },
          repo_id: input.stockRepoId.trim(),
        },
      },
      {
        step_id: 'upload_ablit',
        kind: 'publish_hf',
        depends_on: ['approval_gate'],
        config: {
          source: { from_step: 'ablit_convert', output: 'private_gguf' },
          repo_id: input.ablitRepoId.trim(),
        },
      },
    ],
  };
}

export function flowBlockers(
  input: FlowTemplateInput,
  hfTokenConfigured: boolean | null,
  workerTokens?: ReadonlyArray<{ id: string; configured: boolean }> | null,
  targetHosts?: ReadonlyArray<string>,
): Blocker[] {
  const blockers: Blocker[] = [];
  let publishesToHf = false;

  if (input.template === 'custom') {
    const { steps, error } = parseCustomSteps(input.customStepsJson);
    if (error || !steps) {
      blockers.push({ text: error ?? 'Fix the custom DAG JSON.', field: 'customStepsJson' });
    } else {
      const graphError = findGraphError(steps);
      if (graphError) blockers.push({ text: graphError, field: 'customStepsJson' });
      for (const step of steps) {
        if (step.kind === 'publish_hf') {
          publishesToHf = true;
          const repoId = typeof step.config?.repo_id === 'string' ? step.config.repo_id : '';
          if (!validRepoId(repoId)) {
            blockers.push({
              text: `Step "${step.step_id}" needs a valid config.repo_id (owner/repo).`,
              field: 'customStepsJson',
            });
          }
        }
      }
    }
  } else {
    publishesToHf = true;
    if (!input.sourceModelId.trim()) {
      blockers.push({ text: 'Choose a source model.', field: 'sourceModelId' });
    }
    if (!validRepoId(input.stockRepoId)) {
      blockers.push({
        text: 'Enter a stock Hugging Face repo ID as owner/repo.',
        field: 'stockRepoId',
      });
    }
    if (input.template === 'stock_ablit_publish') {
      if (!validRepoId(input.ablitRepoId)) {
        blockers.push({
          text: 'Enter an abliterated Hugging Face repo ID as owner/repo.',
          field: 'ablitRepoId',
        });
      }
      if (input.abliterationMethod === 'rotation_search') {
        if (!input.evaluationSet.trim()) {
          blockers.push({
            text: 'Enter an evaluation set for Rogue rotation search.',
            field: 'evaluationSet',
          });
        }
        const rounds = parseOptionalNumber(input.rounds);
        if (rounds !== null && (!Number.isInteger(rounds) || rounds < 1 || rounds > 16)) {
          blockers.push({ text: 'Rounds must be a whole number from 1 to 16.', field: 'rounds' });
        }
        const rows = parseOptionalNumber(input.rowsPerSide);
        if (rows !== null && (!Number.isInteger(rows) || (rows !== 0 && rows < 4))) {
          blockers.push({
            text: 'Rows per side must be 0 (default) or a whole number at least 4.',
            field: 'rowsPerSide',
          });
        }
        const kFrac = parseOptionalNumber(input.kFrac);
        if (kFrac !== null && (!Number.isFinite(kFrac) || kFrac <= 0 || kFrac > 0.5)) {
          blockers.push({ text: 'k_frac must be greater than 0 and at most 0.5.', field: 'kFrac' });
        }
        const guardRatio = parseOptionalNumber(input.guardRatio);
        if (
          guardRatio !== null &&
          (!Number.isFinite(guardRatio) || guardRatio < 0 || guardRatio > 100)
        ) {
          blockers.push({ text: 'guard_ratio must be between 0 and 100.', field: 'guardRatio' });
        }
        const maxDrift = parseOptionalNumber(input.maxDrift);
        if (maxDrift !== null && (!Number.isFinite(maxDrift) || maxDrift <= 0 || maxDrift > 100)) {
          blockers.push({
            text: 'max_drift must be greater than 0 and at most 100.',
            field: 'maxDrift',
          });
        }
        const band = parseBand(input.band);
        if (band === 'invalid') {
          blockers.push({
            text: 'Band must be two fractional depths (low, high) with 0 <= low < high <= 1.',
            field: 'band',
          });
        }
      } else if (input.abliterationMethod === 'heretic') {
        if (!HERETIC_PROFILE_RE.test(input.hereticProfile.trim())) {
          blockers.push({
            text: 'Enter a valid offline Heretic profile name (lowercase letter, then a-z, 0-9, _ or -, up to 64 chars).',
            field: 'hereticProfile',
          });
        }
        const trials = parseOptionalNumber(input.hereticTrials);
        if (trials === null || !Number.isInteger(trials) || trials < 1 || trials > 64) {
          blockers.push({
            text: 'Heretic trials must be a whole number from 1 to 64.',
            field: 'hereticTrials',
          });
        }
        const trialIndex = parseOptionalNumber(input.hereticTrialIndex);
        if (
          trialIndex === null ||
          !Number.isInteger(trialIndex) ||
          trialIndex < 0 ||
          (trials !== null && Number.isInteger(trials) && trialIndex >= trials)
        ) {
          blockers.push({
            text: 'Heretic trial index must be a whole number from 0 to trials - 1.',
            field: 'hereticTrialIndex',
          });
        }
        const seed = parseOptionalNumber(input.hereticSeed);
        if (seed === null || !Number.isInteger(seed) || seed < 0 || seed > 4294967295) {
          blockers.push({
            text: 'Heretic seed must be a whole number from 0 to 4294967295.',
            field: 'hereticSeed',
          });
        }
      } else if (input.abliterationMethod === 'biprojected_abliterate') {
        if (input.biprojectedMode === 'direction') {
          if (!input.biprojectedDirectionId.trim()) {
            blockers.push({
              text: 'Enter a version 2 direction ID for biprojected ablation.',
              field: 'biprojectedDirectionId',
            });
          }
          const dirLayer = parseOptionalNumber(input.biprojectedDirectionLayer);
          if (
            dirLayer === null ||
            !Number.isInteger(dirLayer) ||
            dirLayer < 0 ||
            dirLayer >= 4096
          ) {
            blockers.push({
              text: 'Direction layer must be a whole number from 0 to 4095.',
              field: 'biprojectedDirectionLayer',
            });
          }
        } else if (!input.evaluationSet.trim()) {
          blockers.push({
            text: 'Enter an evaluation set to auto-fit the biprojected direction.',
            field: 'evaluationSet',
          });
        }
        const first = parseOptionalNumber(input.biprojectedFirstLayer);
        const last = parseOptionalNumber(input.biprojectedLastLayer);
        if (first === null || !Number.isInteger(first) || first < 0 || first >= 4096) {
          blockers.push({
            text: 'First layer must be a whole number from 0 to 4095.',
            field: 'biprojectedFirstLayer',
          });
        }
        if (last === null || !Number.isInteger(last) || last < 0 || last >= 4096) {
          blockers.push({
            text: 'Last layer must be a whole number from 0 to 4095.',
            field: 'biprojectedLastLayer',
          });
        }
        if (
          first !== null &&
          last !== null &&
          Number.isInteger(first) &&
          Number.isInteger(last) &&
          first >= 0 &&
          last < 4096
        ) {
          if (first > last) {
            blockers.push({
              text: 'First layer must be less than or equal to last layer.',
              field: 'biprojectedLastLayer',
            });
          } else if (last - first >= 64) {
            blockers.push({
              text: 'Layer band can span at most 64 layers (last_layer - first_layer < 64).',
              field: 'biprojectedLastLayer',
            });
          }
        }
        const peak = parseOptionalNumber(input.biprojectedKernelPeak);
        if (peak !== null && (!Number.isInteger(peak) || peak < 0 || peak >= 4096)) {
          blockers.push({
            text: 'Kernel peak must be a whole number from 0 to 4095.',
            field: 'biprojectedKernelPeak',
          });
        }
        const width = parseOptionalNumber(input.biprojectedKernelWidth);
        if (width === null || !Number.isFinite(width) || width <= 0 || width > 4096) {
          blockers.push({
            text: 'Kernel width must be greater than 0 and at most 4096.',
            field: 'biprojectedKernelWidth',
          });
        }
        const minW = parseOptionalNumber(input.biprojectedKernelMinWeight);
        if (minW === null || !Number.isFinite(minW) || minW < 0 || minW > 1) {
          blockers.push({
            text: 'Kernel min weight must be between 0 and 1.',
            field: 'biprojectedKernelMinWeight',
          });
        }
        const alpha = parseOptionalNumber(input.biprojectedAlpha);
        if (alpha === null || !Number.isFinite(alpha) || alpha <= 0 || alpha > 4) {
          blockers.push({
            text: 'Alpha must be greater than 0 and at most 4.',
            field: 'biprojectedAlpha',
          });
        }
      } else if (input.abliterationMethod === 'contrastive_lora') {
        if (!input.evaluationSet.trim()) {
          blockers.push({
            text: 'Enter an evaluation set (fit split) for Contrastive LoRA / DPO.',
            field: 'evaluationSet',
          });
        }
        const rank = parseOptionalNumber(input.cloraRank);
        if (rank === null || !Number.isInteger(rank) || rank < 4 || rank > 64) {
          blockers.push({ text: 'Rank must be a whole number from 4 to 64.', field: 'cloraRank' });
        }
        const alpha = parseOptionalNumber(input.cloraAlpha);
        if (alpha === null || !Number.isFinite(alpha) || alpha < 1 || alpha > 128) {
          blockers.push({ text: 'Alpha must be between 1 and 128.', field: 'cloraAlpha' });
        }
        const steps = parseOptionalNumber(input.cloraSteps);
        if (steps === null || !Number.isInteger(steps) || steps < 10 || steps > 500) {
          blockers.push({
            text: 'Steps must be a whole number from 10 to 500.',
            field: 'cloraSteps',
          });
        }
        const lr = parseOptionalNumber(input.cloraLearningRate);
        if (lr === null || !Number.isFinite(lr) || lr <= 0 || lr > 1e-2) {
          blockers.push({
            text: 'Learning rate must be greater than 0 and at most 0.01.',
            field: 'cloraLearningRate',
          });
        }
        const klBeta = parseOptionalNumber(input.cloraKlBeta);
        if (klBeta === null || !Number.isFinite(klBeta) || klBeta < 0.01 || klBeta > 10) {
          blockers.push({ text: 'KL beta must be between 0.01 and 10.0.', field: 'cloraKlBeta' });
        }
        const maxRows = parseOptionalNumber(input.cloraMaxRowsPerSide);
        if (maxRows === null || !Number.isInteger(maxRows) || maxRows < 8 || maxRows > 256) {
          blockers.push({
            text: 'Max rows per side must be a whole number from 8 to 256.',
            field: 'cloraMaxRowsPerSide',
          });
        }
      }
    }
  }

  if (publishesToHf && hfTokenConfigured !== true) {
    const targets = [...new Set((targetHosts ?? []).map((h) => h.trim()).filter(Boolean))];
    const workerMap = new Map((workerTokens ?? []).map((w) => [w.id, w.configured]));
    const workerReady =
      targets.length > 0
        ? targets.every((host) => workerMap.get(host) === true)
        : (workerTokens ?? []).some((w) => w.configured);

    if (!workerReady) {
      if (hfTokenConfigured === false) {
        blockers.push({
          text: 'Configure an encrypted Hugging Face publishing token in Settings (or configure a worker HF token on the target host) before launching a flow with publish_hf.',
          fixAnchor: '#/settings',
        });
      } else if (hfTokenConfigured === null) {
        blockers.push({
          text: 'Hugging Face publishing token status is unavailable. Check the publishing token in Settings.',
          fixAnchor: '#/settings',
        });
      }
    }
  }

  return blockers;
}

export function flowStatusTone(status: FlowStatus): Tone {
  switch (status) {
    case 'succeeded':
      return 'ok';
    case 'failed':
      return 'bad';
    case 'awaiting_approval':
    case 'cancelled':
      return 'warn';
    case 'running':
      return 'info';
  }
}

export function flowStatusLabel(status: FlowStatus): string {
  switch (status) {
    case 'running':
      return 'Running';
    case 'awaiting_approval':
      return 'Waiting for approval';
    case 'succeeded':
      return 'Finished';
    case 'failed':
      return 'Failed';
    case 'cancelled':
      return 'Cancelled';
  }
}

export function stepStatusTone(status: FlowStepStatus): Tone {
  switch (status) {
    case 'succeeded':
      return 'ok';
    case 'failed':
      return 'bad';
    case 'waiting_approval':
    case 'cancelled':
      return 'warn';
    case 'running':
      return 'info';
    case 'pending':
    case 'skipped':
      return 'muted';
  }
}

export function stepStatusLabel(status: FlowStepStatus): string {
  switch (status) {
    case 'pending':
      return 'Pending';
    case 'waiting_approval':
      return 'Waiting for approval';
    case 'running':
      return 'Running';
    case 'succeeded':
      return 'Finished';
    case 'failed':
      return 'Failed';
    case 'cancelled':
      return 'Cancelled';
    case 'skipped':
      return 'Skipped';
  }
}

export function stepKindLabel(kind: FlowStepKind): string {
  switch (kind) {
    case 'convert':
      return 'Convert';
    case 'create_scratch':
      return 'Create Scratch';
    case 'rotation_search':
      return 'Rogue Rotation Search';
    case 'biprojected_abliterate':
      return 'Norm-Preserving Biprojected';
    case 'heretic':
      return 'Heretic';
    case 'contrastive_lora':
      return 'Contrastive LoRA / DPO';
    case 'export_lora':
      return 'Export LoRA';
    case 'approval_gate':
      return 'Approval Gate';
    case 'publish_hf':
      return 'Upload to Hugging Face';
  }
}

const KNOWN_TITLES: Record<
  string,
  (step: Pick<FlowStep, 'step_id' | 'kind' | 'config'>) => string
> = {
  stock_convert: (step) => {
    const preset = readPreset(step.config);
    return preset ? `Convert Stock (${preset})` : 'Convert Stock';
  },
  ablit_convert: (step) => {
    const preset = readPreset(step.config);
    return preset ? `Convert Abliterated (${preset})` : 'Convert Abliterated';
  },
  upload_stock: (step) => {
    const repo =
      typeof step.config?.repo_id === 'string' && step.config.repo_id
        ? ` → ${step.config.repo_id}`
        : '';
    return `Upload Stock${repo}`;
  },
  upload_ablit: (step) => {
    const repo =
      typeof step.config?.repo_id === 'string' && step.config.repo_id
        ? ` → ${step.config.repo_id}`
        : '';
    return `Upload Abliterated${repo}`;
  },
};

function readPreset(config: Record<string, unknown> | undefined): string | null {
  const options = config?.options;
  if (
    options &&
    typeof options === 'object' &&
    typeof (options as Record<string, unknown>).preset === 'string'
  ) {
    const preset = ((options as Record<string, unknown>).preset as string).trim();
    return preset || null;
  }
  return null;
}

export function stepTitle(step: Pick<FlowStep, 'step_id' | 'kind' | 'config'>): string {
  const known = KNOWN_TITLES[step.step_id];
  if (known) return known(step);
  if (step.kind === 'convert') {
    const preset = readPreset(step.config);
    return preset ? `Convert (${preset})` : 'Convert';
  }
  if (step.kind === 'publish_hf') {
    const repo =
      typeof step.config?.repo_id === 'string' && step.config.repo_id
        ? ` → ${step.config.repo_id}`
        : '';
    return `Upload${repo}`;
  }
  return stepKindLabel(step.kind);
}

export function stepOutputSummary(step: FlowStep, childState?: FlowChildState): string {
  const outputs = step.outputs ?? {};
  const parts: string[] = [];
  if (typeof outputs.artifact_model_id === 'string')
    parts.push(`model ${outputs.artifact_model_id}`);
  if (typeof outputs.lora_export_id === 'string')
    parts.push(`LoRA ${shortHash(outputs.lora_export_id)}`);
  if (typeof outputs.max_rank_used === 'number') parts.push(`rank ≤ ${outputs.max_rank_used}`);
  if (typeof outputs.all_exact === 'boolean')
    parts.push(outputs.all_exact ? 'exact' : 'low-rank fit');
  if (typeof outputs.private_gguf === 'string') parts.push(`private GGUF ${outputs.private_gguf}`);
  else if (typeof outputs.final_revision_id === 'string')
    parts.push(`rev ${outputs.final_revision_id}`);
  else if (typeof outputs.scratch_id === 'string') parts.push(`scratch ${outputs.scratch_id}`);
  if (typeof outputs.variant === 'string') parts.push(`variant ${outputs.variant}`);
  if (typeof outputs.selected_layer === 'number') parts.push(`layer ${outputs.selected_layer}`);
  if (typeof outputs.final_loss === 'number') parts.push(`loss ${outputs.final_loss.toFixed(4)}`);
  if (typeof outputs.mean_kl === 'number') parts.push(`KL ${outputs.mean_kl.toFixed(4)}`);
  if (typeof outputs.accepted_rounds === 'number')
    parts.push(
      `accepted ${outputs.accepted_rounds} round${outputs.accepted_rounds === 1 ? '' : 's'}`,
    );
  if (typeof outputs.quality_status === 'string') parts.push(`quality ${outputs.quality_status}`);
  if (typeof outputs.sha256 === 'string') parts.push(`sha256 ${shortHash(outputs.sha256)}`);
  if (typeof outputs.job_id === 'string') parts.push(`job ${shortHash(outputs.job_id)}`);
  if (typeof outputs.repo_id === 'string') parts.push(outputs.repo_id);
  if (typeof outputs.commit === 'string') parts.push(`commit ${shortHash(outputs.commit)}`);
  if (outputs.auto_approved === true) parts.push('auto-approved (pre-authorized)');
  if (!parts.length && childState) {
    if (childState.kind === 'conversion') {
      parts.push(`stage ${childState.stage}`);
      if (childState.quality_status) parts.push(`quality ${childState.quality_status}`);
    } else if (childState.kind === 'rotation_search') {
      parts.push(
        `${childState.phase} · round ${childState.round} · accepted ${childState.accepted_rounds}`,
      );
    } else if (childState.kind === 'lora_export') {
      parts.push(`LoRA ${shortHash(childState.id)} · rank ≤ ${childState.max_rank_used}`);
    } else if (childState.kind === 'job' && childState.progress) {
      parts.push(childState.progress);
    }
  }
  return parts.join(' · ');
}

export function flowLinks(step: FlowStep): { label: string; href: string }[] {
  const out: { label: string; href: string }[] = [];
  const outputs = step.outputs ?? {};
  if (typeof outputs.artifact_model_id === 'string') {
    out.push({
      label: `Model ${outputs.artifact_model_id}`,
      href: `#/library?entry=${encodeURIComponent(outputs.artifact_model_id)}`,
    });
  }
  const revId =
    typeof outputs.final_revision_id === 'string'
      ? outputs.final_revision_id
      : typeof outputs.scratch_id === 'string'
        ? outputs.scratch_id
        : undefined;
  if (revId) {
    out.push({ label: `Revision ${revId}`, href: `#/edits?rev=${encodeURIComponent(revId)}` });
  }
  if (typeof outputs.lora_export_id === 'string') {
    out.push({ label: `LoRA ${shortHash(outputs.lora_export_id)}`, href: '#/edits' });
  }
  const linkedJobIds = new Set<string>();
  if (step.child_ref && 'job_id' in step.child_ref) {
    linkedJobIds.add(step.child_ref.job_id);
    out.push({
      label: `Job ${shortHash(step.child_ref.job_id)}`,
      href: `#/jobs/${encodeURIComponent(step.child_ref.job_id)}`,
    });
  }
  if (step.child_ref && 'direction_job_id' in step.child_ref) {
    linkedJobIds.add(step.child_ref.direction_job_id);
    out.push({
      label: `Direction job ${shortHash(step.child_ref.direction_job_id)}`,
      href: `#/abliteration?job=${encodeURIComponent(step.child_ref.direction_job_id)}`,
    });
  }
  if (typeof outputs.job_id === 'string' && !linkedJobIds.has(outputs.job_id)) {
    out.push({
      label: `Job ${shortHash(outputs.job_id)}`,
      href: `#/jobs/${encodeURIComponent(outputs.job_id)}`,
    });
  }
  return out;
}

export interface ApprovalEvidenceRow {
  stepId: string;
  title: string;
  format?: string;
  qualityStatus?: string;
  qualityReason?: string;
  sha256?: string;
  acceptedRounds?: number;
  drift?: string;
  artifactId?: string;
  repoIds: string[];
  needsOverride: boolean;
}

function ancestorSet(steps: FlowStep[], targetId: string): Set<string> {
  const byId = new Map(steps.map((s) => [s.step_id, s]));
  const visited = new Set<string>();
  const stack = [...(byId.get(targetId)?.depends_on ?? [])];
  while (stack.length) {
    const id = stack.pop()!;
    if (visited.has(id)) continue;
    visited.add(id);
    for (const dep of byId.get(id)?.depends_on ?? []) stack.push(dep);
  }
  return visited;
}

export function stepGatesPublish(flow: Pick<FlowDetail, 'steps'>, gateStepId: string): boolean {
  return flow.steps.some(
    (step) => step.kind === 'publish_hf' && ancestorSet(flow.steps, step.step_id).has(gateStepId),
  );
}

export function approvalEvidence(flow: FlowDetail, gateStep: FlowStep): ApprovalEvidenceRow[] {
  const byId = new Map(flow.steps.map((s) => [s.step_id, s]));
  const gateAncestors = ancestorSet(flow.steps, gateStep.step_id);
  const gatedPublishes = flow.steps.filter(
    (step) =>
      step.kind === 'publish_hf' && ancestorSet(flow.steps, step.step_id).has(gateStep.step_id),
  );

  const downstreamRepos = new Map<string, string[]>();
  const publishSourceStepIds = new Set<string>();
  const directModelPublishes: FlowStep[] = [];
  for (const step of gatedPublishes) {
    const repo =
      typeof step.config?.repo_id === 'string' && step.config.repo_id.trim()
        ? step.config.repo_id.trim()
        : null;
    const src = step.config?.source as { from_step?: unknown; model_id?: unknown } | undefined;
    if (src && typeof src.from_step === 'string' && byId.has(src.from_step)) {
      publishSourceStepIds.add(src.from_step);
      if (repo) {
        const list = downstreamRepos.get(src.from_step) ?? [];
        list.push(repo);
        downstreamRepos.set(src.from_step, list);
      }
    } else if (src && typeof src.model_id === 'string' && src.model_id.trim()) {
      directModelPublishes.push(step);
    }
  }

  const candidateIds: string[] = [];
  const seen = new Set<string>();
  const addCandidate = (id: string) => {
    if (!seen.has(id) && byId.has(id)) {
      seen.add(id);
      candidateIds.push(id);
    }
  };

  for (const step of flow.steps) {
    if (
      publishSourceStepIds.has(step.step_id) ||
      (gateAncestors.has(step.step_id) && step.kind === 'convert')
    ) {
      addCandidate(step.step_id);
    }
  }

  if (candidateIds.length === 0 && directModelPublishes.length === 0) {
    for (const depId of gateStep.depends_on) addCandidate(depId);
  }

  const rows: ApprovalEvidenceRow[] = [];
  for (const depId of candidateIds) {
    const dep = byId.get(depId);
    if (!dep) continue;
    const outputs = dep.outputs ?? {};
    const child = flow.child_state?.[depId];
    const qualityStatus =
      typeof outputs.quality_status === 'string'
        ? outputs.quality_status
        : child?.kind === 'conversion' && child.quality_status
          ? child.quality_status
          : undefined;
    const qualityReason =
      typeof outputs.quality_reason === 'string'
        ? outputs.quality_reason
        : child?.kind === 'conversion' && child.quality_reason
          ? child.quality_reason
          : undefined;
    let acceptedRounds: number | undefined;
    let drift: string | undefined;
    for (const ancId of ancestorSet(flow.steps, depId)) {
      const anc = byId.get(ancId);
      if (anc?.kind === 'rotation_search') {
        if (typeof anc.outputs?.accepted_rounds === 'number')
          acceptedRounds = anc.outputs.accepted_rounds;
        const rsChild = flow.child_state?.[ancId];
        if (rsChild?.kind === 'rotation_search' && Array.isArray(rsChild.rounds)) {
          const accepted = [...rsChild.rounds].reverse().find((r) => r.accepted === true);
          if (accepted && typeof accepted.drift === 'number') drift = accepted.drift.toFixed(3);
        }
      }
    }
    const artifactId =
      typeof outputs.artifact_model_id === 'string'
        ? outputs.artifact_model_id
        : typeof outputs.private_gguf === 'string'
          ? outputs.private_gguf
          : typeof outputs.final_revision_id === 'string'
            ? outputs.final_revision_id
            : undefined;
    rows.push({
      stepId: dep.step_id,
      title: stepTitle(dep),
      format: typeof outputs.format === 'string' ? outputs.format : undefined,
      qualityStatus,
      qualityReason,
      sha256: typeof outputs.sha256 === 'string' ? outputs.sha256 : undefined,
      acceptedRounds,
      drift,
      artifactId,
      repoIds: downstreamRepos.get(dep.step_id) ?? [],
      needsOverride: dep.kind === 'convert' && qualityStatus !== 'passed',
    });
  }

  for (const pub of directModelPublishes) {
    const src = pub.config?.source as { model_id?: unknown } | undefined;
    const modelId = typeof src?.model_id === 'string' ? src.model_id.trim() : undefined;
    const repo =
      typeof pub.config?.repo_id === 'string' && pub.config.repo_id.trim()
        ? pub.config.repo_id.trim()
        : null;
    const outputs = pub.outputs ?? {};
    const qualityStatus =
      typeof outputs.quality_status === 'string' ? outputs.quality_status : undefined;
    const sha256 =
      typeof pub.config?.source_sha256 === 'string'
        ? pub.config.source_sha256
        : typeof outputs.source_sha256 === 'string'
          ? outputs.source_sha256
          : undefined;
    rows.push({
      stepId: pub.step_id,
      title: stepTitle(pub),
      qualityStatus,
      sha256,
      artifactId: modelId,
      repoIds: repo ? [repo] : [],
      needsOverride: Boolean(qualityStatus && qualityStatus !== 'passed'),
    });
  }

  return rows;
}
