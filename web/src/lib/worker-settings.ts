// Worker settings of one lane: names, units, drafts and the state of a weight
// preparation. The controller owns the values; this file only edits a draft.
import type {
  JobErrorCode,
  WorkerDraftCheck,
  WorkerEffectiveValue,
  WorkerLane,
  WorkerOverrides,
  WorkerToolChoice,
  WorkerToolState,
  WorkerWeightProof,
} from './contract.gen';
import { isActive, isSafeSource, newestFirst, type Tone } from './format';
import { obj } from './reports';
import type { JobSummary, Model } from './types';

export type SettingKind = 'switch' | 'count' | 'bytes' | 'duration' | 'choice' | 'paths';
export type SettingSection = 'weight-reading' | 'resources' | 'job-limits';
export interface Setting {
  name: string;
  section: SettingSection;
  kind: SettingKind;
  label: string;
  help: string;
  /** Values of a choice, with their names. Without one the worker decides. */
  choices?: { value: string; label: string }[];
  /** Unit names of the menu, and the one to use when there is no value yet. */
  units?: string[];
  unit?: string;
  /** Limits when neither the controller nor the worker reports them. */
  min?: number;
  max?: number;
  /** Other words that a person can search for. */
  words?: string;
}

const DAYS_30 = 30 * 86400;
export const SETTINGS: Setting[] = [
  {
    name: 'formats.visual',
    section: 'weight-reading',
    kind: 'switch',
    label: 'Visual reading',
    help: 'Read parts of a tensor as a grid and select weights in it.',
    words: 'tile grid inspect format',
  },
  {
    name: 'formats.packed',
    section: 'weight-reading',
    kind: 'switch',
    label: 'Packed-code editing',
    help: 'Change weights stored as compressed values without converting the full model first.',
    words: 'quantized format',
  },
  {
    name: 'formats.hgn',
    section: 'weight-reading',
    kind: 'switch',
    label: 'Native HGN',
    help: 'Inspect and edit supported weights in Model Brewery HGN files.',
    words: 'format',
  },
  {
    name: 'formats.safetensors',
    section: 'weight-reading',
    kind: 'switch',
    label: 'SafeTensors and Hugging Face',
    help: 'Read and edit SafeTensors files and indexed Hugging Face checkpoints.',
    words: 'hf format shard',
  },
  {
    name: 'verify_bytes',
    section: 'weight-reading',
    kind: 'bytes',
    label: 'Verification limit',
    help: 'The largest SafeTensors source that the worker checks in full for each read. A larger source needs a preparation record.',
    units: ['KiB', 'MiB'],
    unit: 'MiB',
    min: 1,
    max: 64 * 1024 ** 2,
    words: 'hash size inspect',
  },
  {
    name: 'answer_cache_bytes',
    section: 'resources',
    kind: 'bytes',
    label: 'Answer cache quota',
    help: 'The private cache of judged answers. The oldest runs leave first. Hand labels stay.',
    units: ['MiB', 'GiB'],
    unit: 'MiB',
    min: 1024 ** 2,
    max: 1024 ** 4,
    words: 'judge answers privacy storage',
  },
  {
    name: 'answer_cache_days',
    section: 'resources',
    kind: 'count',
    label: 'Answer cache retention (days)',
    help: 'The worker removes stored answers after this time.',
    min: 1,
    max: 3650,
    words: 'judge answers privacy storage',
  },
  {
    name: 'answer_device',
    section: 'resources',
    kind: 'choice',
    label: 'Device for model work',
    help: 'Where answer checks, the judge and neuron scores run. Automatic: the GPU when it can serve, answers and judge with llama-server, neuron scores with the Qwen4 ROCm runtime. A GPU run fails if it cannot use the GPU. GPU answers vary between runs.',
    choices: [
      { value: 'gpu', label: 'GPU' },
      { value: 'cpu', label: 'CPU' },
    ],
    words: 'rocm llama server judge score neurons',
  },
  {
    name: 'gpu_libraries',
    section: 'resources',
    kind: 'paths',
    label: 'GPU libraries',
    help: 'Files and folders that only an answer check on the GPU sees, read-only: the ROCm libraries, also those opened at run time. One absolute path on each line. Root or the worker user owns each, and nobody else can write it.',
    words: 'rocm sandbox hip',
  },
  {
    name: 'cpu_threads',
    section: 'resources',
    kind: 'count',
    label: 'CPU threads',
    help: 'Threads that one job can use.',
    min: 1,
    max: 64,
    words: 'cores processor',
  },
  {
    name: 'min_free_ram_bytes',
    section: 'resources',
    kind: 'bytes',
    label: 'Free RAM to keep',
    help: 'A job does not start when the worker has less free memory than this.',
    units: ['MiB', 'GiB', 'TiB'],
    unit: 'GiB',
    min: 0,
    max: 16 * 1024 ** 4,
    words: 'memory minimum',
  },
  {
    name: 'disk_reserve_bytes',
    section: 'resources',
    kind: 'bytes',
    label: 'Disk reserve',
    help: 'Free space that a job must leave on the disk.',
    units: ['MiB', 'GiB', 'TiB'],
    unit: 'GiB',
    min: 0,
    max: 1024 ** 5,
    words: 'storage space',
  },
  {
    name: 'concurrency',
    section: 'resources',
    kind: 'count',
    label: 'Jobs at the same time',
    help: 'Jobs that this worker can run together.',
    min: 1,
    max: 16,
    words: 'concurrent parallel concurrency',
  },
  {
    name: 'engine_deadline_secs',
    section: 'job-limits',
    kind: 'duration',
    label: 'Longest run',
    help: 'The worker stops a job that runs longer than this.',
    units: ['seconds', 'minutes', 'hours', 'days'],
    unit: 'hours',
    min: 1,
    max: DAYS_30,
    words: 'deadline timeout time',
  },
  {
    name: 'engine_stall_secs',
    section: 'job-limits',
    kind: 'duration',
    label: 'Longest stall',
    help: 'The worker stops a job that shows no progress for this time.',
    units: ['seconds', 'minutes', 'hours', 'days'],
    unit: 'minutes',
    min: 1,
    max: DAYS_30,
    words: 'timeout hang time',
  },
  {
    name: 'engine_log_cap_bytes',
    section: 'job-limits',
    kind: 'bytes',
    label: 'Log size',
    help: 'The largest engine log that the worker keeps for one job.',
    units: ['KiB', 'MiB', 'GiB'],
    unit: 'MiB',
    min: 4096,
    max: 4 * 1024 ** 3,
    words: 'stderr output cap',
  },
  {
    name: 'live_lease_ttl_secs',
    section: 'job-limits',
    kind: 'duration',
    label: 'Live session lease',
    help: 'Time before an unrenewed live weight session expires and restores all edits.',
    units: ['seconds', 'minutes'],
    unit: 'seconds',
    min: 15,
    max: 600,
    words: 'live daemon watchdog ttl',
  },
  {
    name: 'live_max_edit_bytes',
    section: 'job-limits',
    kind: 'bytes',
    label: 'Live edit limit',
    help: 'The largest live weight edit that one session holds before restore.',
    units: ['KiB', 'MiB'],
    unit: 'MiB',
    min: 4096,
    max: 256 * 1024 ** 2,
    words: 'live daemon memory size',
  },
  {
    name: 'live_random_controls_default',
    section: 'job-limits',
    kind: 'count',
    label: 'Live random controls',
    help: 'Default number of random control pairs for live self-edit grading.',
    min: 3,
    max: 20,
    words: 'live daemon self-edit scorecard',
  },
  {
    name: 'live_drain_timeout_secs',
    section: 'job-limits',
    kind: 'duration',
    label: 'Live traffic drain wait',
    help: 'Time to wait for active requests to finish before a live weight write.',
    units: ['seconds', 'minutes'],
    unit: 'seconds',
    min: 1,
    max: 120,
    words: 'live daemon slots halogen',
  },
  {
    name: 'live_isolated_enabled',
    section: 'job-limits',
    kind: 'switch',
    label: 'Isolated live containers',
    help: 'Allow launching an isolated Halogen container for live weight editing.',
    words: 'live daemon docker container',
  },
];
const known = new Map(SETTINGS.map((s) => [s.name, s]));

// ---- Units. ----
const FACTORS: Record<string, number> = {
  KiB: 1024,
  MiB: 1024 ** 2,
  GiB: 1024 ** 3,
  TiB: 1024 ** 4,
  seconds: 1,
  minutes: 60,
  hours: 3600,
  days: 86400,
};
export interface Quantity {
  text: string;
  unit: string;
}
const round = (n: number) => String(Number(n.toFixed(2)));

/** A stored number in the largest unit that shows it without a long fraction. */
export function toQuantity(s: Setting, value: number): Quantity {
  if (!s.units) return { text: String(value), unit: '' };
  const units = [...s.units].reverse();
  const unit =
    (value === 0 ? s.unit : undefined) ??
    units.find((u) => value >= FACTORS[u] && Math.abs(((value / FACTORS[u]) * 100) % 1) < 1e-9) ??
    units.find((u) => value >= FACTORS[u]) ??
    units.at(-1)!;
  return convert(value, unit);
}
/** The same number in another unit. The text converts back to the exact number. */
export function convert(value: number, unit: string): Quantity {
  const n = value / (FACTORS[unit] ?? 1);
  // Plain decimals: 1e-7 is not valid input.
  return { text: n > 0 && n < 1e-6 ? n.toFixed(20).replace(/0+$/, '') : String(n), unit };
}
export function fromQuantity(s: Setting, { text, unit }: Quantity): number | null {
  const plain = text.trim();
  if (!(s.units ? /^(?:\d+(?:\.\d*)?|\.\d+)$/ : /^\d+$/).test(plain)) return null;
  const n = Math.round(Number(plain) * (s.units ? (FACTORS[unit] ?? NaN) : 1));
  return Number.isSafeInteger(n) ? n : null;
}
/** A stored value as text with its unit, for example "24 hours". */
export function showValue(
  s: Setting,
  value: number | boolean | string | string[] | null | undefined,
): string {
  if (Array.isArray(value) || s.kind === 'paths') {
    const list = Array.isArray(value)
      ? value
      : String(value ?? '')
          .split(':')
          .filter(Boolean);
    return list.length ? list.join(', ') : 'Not set';
  }
  if (s.choices) return s.choices.find((c) => c.value === value)?.label ?? 'Automatic';
  if (value === null || value === undefined) return 'Not set';
  if (typeof value === 'boolean') return value ? 'On' : 'Off';
  if (!s.units || typeof value === 'string') return String(value);
  if (s.kind === 'bytes' && value > 0 && value < 1024)
    return `${value} ${value === 1 ? 'byte' : 'bytes'}`;
  const { unit } = toQuantity(s, value);
  const text = round(value / FACTORS[unit]);
  return `${text} ${s.kind === 'duration' && text === '1' ? unit.slice(0, -1) : unit}`;
}

// ---- Lanes. ----
export const LANE_STATUS: Record<WorkerLane['status'], { tone: Tone; label: string }> = {
  unchecked: { tone: 'muted', label: 'Not checked' },
  checking: { tone: 'info', label: 'Checking' },
  verified: { tone: 'ok', label: 'Verified' },
  stale: { tone: 'warn', label: 'Check is out of date' },
  unsupported: { tone: 'warn', label: 'Worker too old' },
  failed: { tone: 'bad', label: 'Check failed' },
};
export const TOO_OLD = 'This worker is too old for this setting.';

/** Null when the controller does not report lanes. */
export function readLanes(value: unknown): WorkerLane[] | null {
  if (!Array.isArray(value)) return null;
  return value.filter((raw): raw is WorkerLane => {
    const l = obj(raw);
    return (
      !!l &&
      typeof l.id === 'string' &&
      typeof l.label === 'string' &&
      Number.isSafeInteger(l.revision) &&
      typeof l.status === 'string' &&
      Object.hasOwn(LANE_STATUS, l.status) &&
      !!obj(l.requested) &&
      Array.isArray(l.fields) &&
      Array.isArray(l.proofs)
    );
  });
}
/** The lanes of one host in an administration reply. */
export function lanesOf(state: unknown, host: string): WorkerLane[] {
  const hosts = obj(state)?.hosts;
  return (
    readLanes(Array.isArray(hosts) ? obj(hosts.find((h) => obj(h)?.id === host))?.lanes : null) ??
    []
  );
}
const has = (lane: WorkerLane, prefix: string) =>
  lane.fields.some((f) => f.name.startsWith(prefix));
/** The lane that reads weights: the editor when there is one. */
export function weightLane(lanes: WorkerLane[]): WorkerLane | undefined {
  const reads = lanes.filter((l) => has(l, 'formats.'));
  return (
    ['editor', 'download', 'worker'].flatMap((id) => reads.filter((l) => l.id === id))[0] ??
    lanes.find((l) => l.id === 'editor')
  );
}
/** The lane to show for a section link. The current one stays when it has the section. */
export function laneForSection(
  lanes: WorkerLane[],
  section: string,
  current: string,
): WorkerLane | undefined {
  if (section === 'weight-reading') return weightLane(lanes);
  const prefixes =
    section === 'tools'
      ? ['tools.']
      : section === 'directories'
        ? ['directories']
        : SETTINGS.filter((s) => s.section === section).map((s) => s.name);
  const fits = lanes.filter((l) => prefixes.some((p) => has(l, p)));
  return fits.find((l) => l.id === current) ?? fits[0];
}
/** The last check covers the saved settings of this worker. */
export const isCurrent = (lane: WorkerLane) =>
  lane.status === 'verified' && lane.verified?.revision === lane.revision;
/** The worker takes no settings at all. The controller lists a single unsupported field as not editable. */
export const tooOld = (lane: WorkerLane) => lane.status === 'unsupported';
export function verifiedText(
  s: Setting,
  v: WorkerEffectiveValue | undefined,
  asked?: number | boolean | string | string[],
): string {
  if (!v) return 'Not reported';
  const shown = showValue(s, v.value);
  if (v.source === 'clamped')
    return `${shown}, limited by the worker${asked === undefined ? '' : ` (you asked for ${showValue(s, asked)})`}`;
  return v.source === 'baseline' ? `${shown}, the worker’s default` : shown;
}

// ---- Tools. ----
const ACRONYMS: Record<string, string> = {
  gguf: 'GGUF',
  hgn: 'HGN',
  hf: 'HF',
  qsa: 'QSA',
  exl3: 'EXL3',
  gpu: 'GPU',
  cuda: 'CUDA',
  rocm: 'ROCm',
  rocmfpx: 'ROCmFPX',
  cupti: 'CUPTI',
  ple: 'PLE',
  strata: 'STRATA',
  llama: 'llama',
  cpp: 'cpp',
  safetensors: 'SafeTensors',
  python: 'Python',
  qwen4: 'Qwen4',
  hfr: 'hfr',
  advbench: 'AdvBench',
  thinkingcap: 'ThinkingCap',
  stdlib: 'standard library',
  lib: 'library',
  dir: 'folder',
};
export const toolId = (name: string) => name.replace(/^tools\./, '');
// The wire name of the GPU queue is older than its use.
const TOOL_NAMES: Record<string, string> = { exl3_gpu_queue: 'GPU queue' };
export function toolLabel(id: string): string {
  if (Object.hasOwn(TOOL_NAMES, id)) return TOOL_NAMES[id];
  const text = id
    .split('_')
    .map((w) => ACRONYMS[w] ?? w)
    .join(' ')
    .replace('llama cpp', 'llama.cpp');
  return /^(llama|hfr)/.test(text) ? text : text[0].toUpperCase() + text.slice(1);
}
const FAMILIES: [string, RegExp][] = [
  ['Weight editing', /^(weight_|compiled_program_|layer_hgn_helper)/],
  ['GPU', /^exl3_gpu_queue$/],
  ['EXL3', /^exl3_/],
  ['Conversion', /converter|^admission$|_admission$|_build_queue$/],
  ['GGUF and llama.cpp', /^(gguf_|llama_cpp)/],
  ['Qwen4', /^qwen4_/],
  ['Lanternfish', /^lanternfish/],
  ['Inspection and traces', /^(inspect_|hgn_trace_|cupti_|offline_python)/],
  ['Evaluation and checks', /^(eval|runtime_eval|judge_|scratch_checks|heretic)/],
  ['STRATA', /^strata_/],
  ['QSA training', /^qsa_/],
  ['Hugging Face', /^(hfr|publish_)/],
];
export function toolFamilies(names: string[]): { family: string; tools: string[] }[] {
  const groups = new Map<string, string[]>(FAMILIES.map(([family]) => [family, []]));
  for (const name of names) {
    const family = FAMILIES.find(([, test]) => test.test(toolId(name)))?.[0] ?? 'Other';
    groups.set(family, [...(groups.get(family) ?? []), name]);
  }
  return [...groups]
    .filter(([, tools]) => tools.length)
    .map(([family, tools]) => ({ family, tools }));
}

// ---- Drafts. ----
/** One changed field. Null asks for the worker's default. */
export type Edit = null | boolean | string | Quantity | string[] | WorkerToolChoice;
export type Edits = Record<string, Edit>;

/** The saved override of one field. Undefined means that the worker's default applies. */
export function savedValue(o: WorkerOverrides, name: string): unknown {
  if (name.startsWith('formats.'))
    return (o.formats as Record<string, unknown> | undefined)?.[name.slice(8)];
  if (name.startsWith('tools.')) return o.tools?.[toolId(name)];
  return (o as Record<string, unknown>)[name];
}
const badPath = (path: string) =>
  !path.startsWith('/') ||
  path === '/' ||
  path.trim() !== path ||
  /[\u0000-\u001f\u007f\u202a-\u202e\u2066-\u2069]/u.test(path);
export const pathProblem = (path: string): string | undefined =>
  badPath(path) ? 'Enter an absolute path on this worker, for example /opt/tools/name.' : undefined;

export function limitsOf(lane: WorkerLane, s: Setting): { min: number; max: number } {
  const field = lane.fields.find((f) => f.name === s.name);
  const bound = lane.verified?.effective.bounds[s.name];
  return {
    min: field?.min ?? bound?.min ?? s.min ?? 0,
    max: field?.max ?? bound?.max ?? s.max ?? Number.MAX_SAFE_INTEGER,
  };
}
export const rangeText = (lane: WorkerLane, s: Setting) => {
  const { min, max } = limitsOf(lane, s);
  return `${showValue(s, min)} to ${showValue(s, max)}`;
};

/** The value that an edit asks for, or the reason that it is not valid. */
export function editValue(
  lane: WorkerLane,
  name: string,
  edit: Edit,
): { value?: unknown; error?: string } {
  if (edit === null) return {};
  if (typeof edit === 'boolean' || typeof edit === 'string') return { value: edit };
  if (Array.isArray(edit)) {
    // A typed list of paths can have empty lines; an empty one asks for the default.
    const typed = known.get(name)?.kind === 'paths';
    const list = typed ? edit.map((path) => path.trim()).filter(Boolean) : edit;
    if (typed && !list.length) return {};
    const wrong = list.find(badPath);
    return wrong === undefined ? { value: list } : { error: pathProblem(wrong) };
  }
  if ('path' in edit) {
    if (!edit.path) return {};
    const error = pathProblem(edit.path);
    if (error) return { error };
    const saved = savedValue(lane.requested, name) as WorkerToolChoice | undefined;
    return { value: !edit.sha256 && saved?.path === edit.path ? saved : edit };
  }
  if (!edit.text.trim()) return {};
  const s = known.get(name)!;
  const value = fromQuantity(s, edit);
  const { min, max } = limitsOf(lane, s);
  return value === null || value < min || value > max
    ? { error: `Enter ${s.units ? 'a value' : 'a whole number'} from ${rangeText(lane, s)}.` }
    : { value };
}
const sorted = (v: unknown): unknown =>
  Array.isArray(v)
    ? v.map(sorted)
    : obj(v)
      ? Object.fromEntries(
          Object.entries(v as object)
            .sort(([a], [b]) => (a < b ? -1 : 1))
            .map(([k, x]) => [k, sorted(x)]),
        )
      : v;
const same = (a: unknown, b: unknown) => JSON.stringify(sorted(a)) === JSON.stringify(sorted(b));
/** The controller keeps one draft check for a lane. This one is about exactly these overrides. */
export const isCheckOf = (check: WorkerDraftCheck | undefined, overrides: WorkerOverrides) =>
  !!check && same(check.overrides, overrides);
/** Fields whose draft is not the saved value. An invalid text is a change too. */
export function changedFields(lane: WorkerLane, edits: Edits): string[] {
  return Object.keys(edits).filter((name) => {
    const { value, error } = editValue(lane, name, edits[name]);
    return !!error || !same(value, savedValue(lane.requested, name));
  });
}
/** The saved overrides with the draft on top. A newer revision keeps its other fields. */
export function compose(
  lane: WorkerLane,
  edits: Edits,
): { overrides: WorkerOverrides; errors: Record<string, string> } {
  const out = JSON.parse(JSON.stringify(lane.requested)) as Record<string, unknown>;
  const errors: Record<string, string> = {};
  for (const [name, edit] of Object.entries(edits)) {
    const { value, error } = editValue(lane, name, edit);
    if (error) {
      errors[name] = error;
      continue;
    }
    const [group, key] = name.includes('.') ? name.split('.') : [null, name];
    const target = group ? { ...obj(out[group]) } : out;
    if (value === undefined) delete target[key];
    else target[key] = value;
    if (!group) continue;
    if (Object.keys(target).length) out[group] = target;
    else delete out[group];
  }
  return { overrides: out as WorkerOverrides, errors };
}
/** Tools of the draft that have no measured hash yet. */
export const uncheckedTools = (lane: WorkerLane, edits: Edits) =>
  changedFields(lane, edits).filter((name) => {
    const edit = edits[name];
    return !!edit && typeof edit === 'object' && 'path' in edit && !!edit.path && !edit.sha256;
  });
/** The answer of a check for exactly this path. Null when the reply does not cover it. */
export function toolAnswer(
  check: WorkerDraftCheck | undefined,
  name: string,
  path: string,
): WorkerToolState | null {
  const state = check?.effective?.tools[toolId(name)];
  return state && state.requested_path === path ? state : null;
}
const FIXED_NAMES: Record<string, string> = {
  offline_system_libraries: 'System libraries of the offline tools',
  BREWERY_HALOGEN_IMAGE_ID: 'Halogen container image pin',
  BREWERY_LIVE_DAEMON_SOCKET: 'Live daemon socket path',
  BREWERY_LIVE_DAEMON_TOKEN_PATH: 'Live daemon token path',
  BREWERY_LIVE_PROBE_IMAGE_ID: 'Live probe image pin',
  BREWERY_LIVE_ALLOWED_CONTAINER_PREFIX: 'Allowed live container prefix',
};
export const settingLabel = (name: string) =>
  known.get(name)?.label ??
  FIXED_NAMES[name] ??
  (name === 'directories'
    ? 'Model directories'
    : name.startsWith('tools.')
      ? toolLabel(toolId(name))
      : name);

const below = (root: string, path: string) => path === root || path.startsWith(`${root}/`);
export const holds = (folder: string, path: string) =>
  !path.split('/').includes('..') && below(folder.replace(/\/+$/, ''), path);
/**
 * Registered models of a host that a list of folders leaves out. The controller
 * reports them for the saved list only, so a draft uses its rule here. A job
 * output is not in a model folder, and the worker reads it anyway.
 */
export const outsideModels = (models: readonly Model[], host: string, folders: readonly string[]) =>
  models.filter(
    (m) =>
      m.host === host &&
      !m.job_id &&
      ['gguf', 'hf', 'safetensors', 'hgn'].includes(m.kind) &&
      !folders.some((f) => holds(f, m.path)),
  );

/** All words of the query are in one of the texts of a setting. */
export function matches(query: string, ...texts: (string | undefined)[]): boolean {
  const text = texts.join(' ').toLowerCase();
  return query
    .toLowerCase()
    .split(/\s+/)
    .every((word) => text.includes(word));
}

// ---- Preparation for weight reading. ----
/** The worker reads a source up to this size without a record. */
export const DIRECT_READ_BYTES = 64 * 1024 ** 2;
export const isPreparable = (m: Pick<Model, 'kind'>) => isSafeSource(m.kind);
/** An indexed checkpoint has no size in Library, so an unknown size counts as large. */
export const needsRecord = (m: Model) =>
  isPreparable(m) && !(typeof m.bytes === 'number' && m.bytes <= DIRECT_READ_BYTES);

export type Preparation =
  | { state: 'none' | 'failed'; job?: JobSummary }
  | { state: 'preparing'; job: JobSummary }
  | { state: 'ready' | 'changed' | 'unknown'; proof: WorkerWeightProof; job?: JobSummary };
export const PREPARATION: Record<Preparation['state'], { tone: Tone; label: string }> = {
  none: { tone: 'muted', label: 'Not prepared' },
  failed: { tone: 'bad', label: 'Preparation failed' },
  preparing: { tone: 'info', label: 'Preparing' },
  ready: { tone: 'ok', label: 'Ready' },
  changed: { tone: 'warn', label: 'Files changed' },
  unknown: { tone: 'muted', label: 'Record not checked' },
};
export function preparation(
  lane: WorkerLane | undefined,
  model: Model,
  jobs: readonly JobSummary[],
): Preparation {
  const job = newestFirst(
    jobs.filter(
      (j) => j.kind === 'weight_prepare' && j.host === model.host && j.input_ids.includes(model.id),
    ),
  )[0];
  if (job && isActive(job.state)) return { state: 'preparing', job };
  const proof = lane?.proofs
    .filter((p) => p.model_id === model.id)
    .sort((a, b) => b.completed_at_ms - a.completed_at_ms)[0];
  if (proof) return { state: proof.state, proof, job };
  return {
    state: job && job.state !== 'succeeded' && job.state !== 'cancelled' ? 'failed' : 'none',
    job,
  };
}

// ---- Links. ----
export const settingsLink = (host: string, section: string, model?: string) =>
  `#/settings/infrastructure?host=${encodeURIComponent(host)}&section=${section}${model ? `&model=${encodeURIComponent(model)}` : ''}`;

const FIXES: Record<JobErrorCode, { text: string; label: string }> = {
  weight_prepare_required: {
    text: 'This source is too large to check for each read. Prepare it one time.',
    label: 'Prepare for weight reading',
  },
  weight_source_changed: {
    text: 'The files changed after the preparation. Prepare the source again.',
    label: 'Prepare again',
  },
  weight_proof_invalid: {
    text: 'The worker could not use the preparation record. Prepare the source again.',
    label: 'Prepare again',
  },
  setting_unavailable: {
    text: 'The worker could not use a setting of this job.',
    label: 'Weight reading settings',
  },
};
/** The setting that can correct a failed weight job. Null when the failure has another cause. */
export function weightFix(
  job: Pick<JobSummary, 'kind' | 'state' | 'host' | 'input_ids' | 'error' | 'error_code'>,
): { text: string; label: string; href: string } | null {
  if (
    !job.host ||
    job.host === 'auto' ||
    job.state === 'succeeded' ||
    !job.kind.startsWith('weight_')
  )
    return null;
  const fix =
    job.error_code && Object.hasOwn(FIXES, job.error_code)
      ? FIXES[job.error_code]
      : /Worker could not prepare the inputs/.test(job.error ?? '')
        ? {
            text: 'A large SafeTensors or Hugging Face source needs a preparation record before the worker can read it.',
            label: 'Weight reading settings',
          }
        : null;
  return fix && { ...fix, href: settingsLink(job.host, 'weight-reading', job.input_ids[0]) };
}
