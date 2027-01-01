// Scratch revisions as the controller sends them: a checked reader, the edit
// that made a revision, its measured values and the operator limits.
// Shapes follow ScratchRevision, ScratchCheckBundle and ScratchThresholds in
// api/openapi.json.

import { shortHash } from './format';
import { obj } from './reports';
import { fmt, operationText, type CheckBundle, type ScratchRevision } from './weightspace';

const str = (v: unknown): v is string => typeof v === 'string';
const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);

// ---- Reader ----

function status(v: unknown): boolean {
  return str(obj(v)?.status);
}

function readBundle(raw: unknown): CheckBundle | null {
  const b = obj(raw);
  if (
    !b ||
    !str(b.id) ||
    !str(b.revision_sha256) ||
    !num(b.created_at_ms) ||
    !status(b.integrity) ||
    !status(b.smoke) ||
    !status(b.behavior)
  )
    return null;
  return {
    ...b,
    acknowledged_at_ms: num(b.acknowledged_at_ms) ? b.acknowledged_at_ms : null,
    job_refs: list(b.job_refs).filter((ref) => str(obj(ref)?.job_id)),
  } as unknown as CheckBundle;
}

/** A revision that the page can show, or null for a row with another shape. */
export function parseScratchRevision(raw: unknown): ScratchRevision | null {
  const r = obj(raw);
  const p = obj(r?.provenance);
  const d = obj(r?.delta);
  if (
    !r ||
    !p ||
    !d ||
    !str(r.id) ||
    !r.id ||
    !str(r.state) ||
    !str(r.sha256) ||
    !str(p.parent_id) ||
    !str(p.method) ||
    !num(p.created_at_ms) ||
    !num(d.changed_tensors) ||
    !num(d.changed_bytes) ||
    !num(d.delta_bytes)
  )
    return null;
  let bundle: CheckBundle | undefined;
  if (r.check_bundle !== undefined && r.check_bundle !== null) {
    const read = readBundle(r.check_bundle);
    if (!read) return null; // Never show a revision as unchecked because its checks have an unknown shape.
    bundle = read;
  }
  const gguf = obj(r.gguf);
  return {
    ...r,
    kind: str(r.kind) ? r.kind : 'scratch',
    library_model_id: str(r.library_model_id) ? r.library_model_id : null,
    provenance: {
      ...p,
      operations: list(p.operations).filter((op) => str(obj(op)?.op) && str(obj(op)?.tensor)),
      tensors: list(p.tensors),
    },
    delta: d,
    check_bundle: bundle,
    gguf: gguf && str(gguf.sha256) && str(gguf.job_id) ? gguf : undefined,
  } as unknown as ScratchRevision;
}

export function parseScratchList(raw: unknown): { rows: ScratchRevision[]; unreadable: string[] } {
  if (!Array.isArray(raw))
    throw new Error('The controller sent scratch revisions in an unknown format.');
  const rows: ScratchRevision[] = [];
  const unreadable: string[] = [];
  for (const [i, item] of raw.entries()) {
    const row = parseScratchRevision(item);
    if (row) rows.push(row);
    else unreadable.push(str(obj(item)?.id) ? (obj(item)!.id as string) : `row ${i + 1}`);
  }
  return { rows, unreadable };
}

/** Published revisions and all their ancestors. The operator can remove their files. */
export function publishedLineage(rows: readonly ScratchRevision[]): Set<string> {
  const byId = new Map(rows.map((r) => [r.id, r]));
  const out = new Set<string>();
  for (const row of rows) {
    if (row.state !== 'approved' && !row.library_model_id) continue;
    for (
      let r: ScratchRevision | undefined = row;
      r && !out.has(r.id);
      r = byId.get(r.provenance.parent_id)
    )
      out.add(r.id);
  }
  return out;
}

// ---- Steps that a format has ----

export interface FormatSteps {
  /** Tensor and behavior diff, token loss, crosscoder and spectra read one SafeTensors file. */
  compare: boolean;
  spectra: boolean;
  checks: boolean;
  /** Export float-weight modifications as standalone PEFT or GGUF LoRA adapters. */
  exportLora: boolean;
  /** Why this format has fewer steps. */
  note: string | null;
}
export function formatSteps(r: ScratchRevision): FormatSteps {
  const indexed = obj(r.provenance.indexed_hf);
  if (r.kind === 'scratch_indexed_hf' || indexed) {
    return {
      compare: false,
      spectra: false,
      checks: false,
      exportLora: true,
      note: `This revision is an indexed Hugging Face snapshot. It stays private. You cannot check, convert, compare or publish it here.${indexed?.editor ? ' You can export its edits as a LoRA adapter, or use the API to restore its parent.' : ''}`,
    };
  }
  if (r.kind === 'scratch_hgn') {
    return {
      compare: false,
      spectra: false,
      checks: true,
      exportLora: false,
      note: 'This HGN revision stays private on its worker. You can check its stored files. You cannot compare, convert, export as LoRA or publish it here.',
    };
  }
  return {
    compare: !r.provenance.compiled_program,
    spectra: true,
    checks: true,
    exportLora: !r.provenance.compiled_program,
    note: null,
  };
}

/** Why the controller would refuse to discard this revision, or null. */
export function discardBlock(r: ScratchRevision, rows: readonly ScratchRevision[]): string | null {
  const children = rows.filter((x) => x.provenance.parent_id === r.id).length;
  return children
    ? `Discard its ${children === 1 ? 'child revision' : `${children} child revisions`} first.`
    : null;
}

// ---- The edit ----

export const METHODS: Record<string, string> = {
  copy: 'Copy',
  direct: 'Direct edit',
  compile_program: 'Compile program',
  linear: 'Linear merge',
  task_arithmetic: 'Task arithmetic',
  ties: 'TIES merge',
  dare_linear: 'DARE-linear merge',
  dare_ties: 'DARE-TIES merge',
  rome: 'ROME',
  memit: 'MEMIT',
  alphaedit: 'AlphaEdit',
  prune: 'Prune',
  ablate_direction: 'Ablate direction',
  rotate_neurons: 'Rotate neurons',
  heretic: 'Heretic',
  heretic_reproduce: 'Heretic reproduction',
  revert: 'Restore parent',
};
export const methodLabel = (method: string): string => METHODS[method] ?? method;

export interface Field {
  label: string;
  value: string;
  mono?: boolean;
}
const text = (v: unknown): string =>
  str(v)
    ? v
    : num(v) || typeof v === 'boolean'
      ? String(v)
      : Array.isArray(v)
        ? v.map(text).join(', ')
        : 'Not reported';
const PRUNE_MODES: Record<string, string> = {
  unstructured: 'Single weights',
  mlp_neurons: 'MLP neurons',
  attention_heads: 'Attention heads',
  wanda_mlp: 'MLP weights ranked with a trace (Wanda)',
};

/** The parameters that made this revision, by method. `name` gives a readable name for a model or revision ID. */
export function editFields(r: ScratchRevision, name: (id: string) => string = (id) => id): Field[] {
  const p = r.provenance as Record<string, unknown>;
  const out: Field[] = [];
  const add = (label: string, value: unknown, mono = false) => {
    if (value !== undefined && value !== null) out.push({ label, value: text(value), mono });
  };

  const ablation = obj(p.ablation);
  if (ablation) {
    const direction = obj(ablation.direction);
    if (direction)
      add(
        'Direction',
        `${text(direction.id)}, version ${text(direction.version)}, fitted at layer ${text(direction.layer)}`,
        true,
      );
    add('Edited layers', `${text(ablation.first_layer)} to ${text(ablation.last_layer)}`);
    add('Strength (alpha)', ablation.alpha ?? 1);
    add('Variant', text(ablation.variant).replaceAll('_', ' '));
    const kernel = obj(ablation.kernel);
    if (kernel)
      add(
        'Layer weights',
        kernel.shape === 'flat'
          ? 'The same for each layer'
          : `${text(kernel.shape)}, peak layer ${text(kernel.peak)}, width ${text(kernel.width)}, minimum ${text(kernel.min_weight)}`,
      );
    if (ablation.include_embeddings === true) add('Embeddings', 'Also edited');
    const source = obj(ablation.direction_import);
    if (source) add('Imported by', source.operator);
    const manifest = obj(source?.manifest);
    if (manifest) add('Import source', manifest.provenance);
  }

  const rotation = obj(p.rotation);
  if (rotation) {
    add('Rotation list', rotation.name);
    add('Column pairs', rotation.pairs);
    add(
      'Layout',
      rotation.layout === 'dense_mlp'
        ? 'Dense MLP'
        : rotation.layout === 'qwen4_moe_fused'
          ? 'Qwen4 MoE experts'
          : rotation.layout,
    );
    add('List source', rotation.source);
    add('List ID', rotation.list_id, true);
    add('List SHA-256', rotation.list_sha256, true);
    add('File SHA-256', rotation.source_sha256, true);
  }

  const merge = obj(p.merge);
  if (merge) {
    const algorithm = obj(merge.algorithm);
    for (const key of ['density', 'drop_rate', 'seed'] as const)
      add({ density: 'Density', drop_rate: 'Drop rate', seed: 'Seed' }[key], algorithm?.[key]);
    for (const [i, raw] of list(merge.inputs).entries()) {
      const input = obj(raw);
      if (input)
        add(
          `Input ${i + 1}`,
          `${str(input.id) ? name(input.id) : 'Not reported'}, weight ${text(input.weight)}, SHA-256 ${str(input.sha256) ? shortHash(input.sha256) : 'not reported'}`,
        );
    }
  }

  const pruning = obj(p.pruning);
  if (pruning) {
    add('Removes', PRUNE_MODES[text(pruning.mode)] ?? pruning.mode);
    if (num(pruning.basis_points)) add('Fraction set to zero', `${pruning.basis_points / 100}%`);
    add('Layer', pruning.layer);
    add('Tensors', pruning.tensors, true);
  }

  const locate = obj(p.locate_edit);
  const request = obj(locate?.request);
  if (request) {
    add('Edited layers', request.layers);
    for (const [i, raw] of list(request.facts).entries()) {
      const fact = obj(raw);
      if (fact)
        add(
          `Fact ${i + 1}`,
          `${text(fact.prompt).replace('{}', text(fact.subject))} → ${text(fact.target)}`,
        );
    }
    add('Optimization steps', request.steps);
    add('Backend', request.backend);
  }

  const heretic = obj(p.heretic);
  if (heretic) {
    const invocation = obj(heretic.invocation);
    add('Profile', invocation?.profile);
    add('Trial budget', invocation?.trials);
    add('Selected study trial', heretic.selected_study_trial);
    add('Seed', heretic.seed ?? invocation?.seed);
  }

  for (const [i, op] of r.provenance.operations.entries()) {
    if (ablation && i >= 8) {
      add('More tensors', `${r.provenance.operations.length - i}`);
      break;
    }
    out.push({
      label: `Operation ${i + 1}`,
      value: `${op.tensor}: ${operationText(op)}`,
      mono: true,
    });
  }
  return out;
}

/** One line for the approval dialog. */
export function editSummary(r: ScratchRevision, name: (id: string) => string = (id) => id): string {
  const tensors = r.delta.changed_tensors;
  const fields = editFields(r, name).filter(
    (f) =>
      !f.label.startsWith('Operation') && f.label !== 'More tensors' && f.label !== 'Import source',
  );
  const details = fields
    .slice(0, 4)
    .map((f) => `${f.label}: ${f.value}`)
    .join('; ');
  return `${methodLabel(r.provenance.method)}, ${tensors} ${tensors === 1 ? 'tensor' : 'tensors'} changed.${details ? ` ${details}.` : ''}`;
}

/** Why the controller would refuse `rotate_neurons` on this parent, or null. */
export function rotationBlock(r: ScratchRevision): string | null {
  if (r.kind === 'scratch_hgn') return 'HGN weights cannot be rotated.';
  if (r.provenance.compiled_program) return 'A compiled program cannot be rotated.';
  const indexed = obj(r.provenance.indexed_hf);
  if (!indexed) return null;
  if (!indexed.editor)
    return 'This indexed revision belongs to a Heretic worker and cannot be rotated.';
  return r.state === 'scratch'
    ? null
    : 'An indexed revision can be rotated only while it is in scratch.';
}

// ---- Measured values and limits ----

export const BOUNDS = ['min', 'max', 'max_increase', 'max_decrease'] as const;
export type Bound = (typeof BOUNDS)[number];
export const BOUND_LABEL: Record<Bound, string> = {
  min: 'Child at least',
  max: 'Child at most',
  max_increase: 'Increase at most',
  max_decrease: 'Decrease at most',
};
export type Limit = { metric: string } & Partial<Record<Bound, number>>;
export interface Thresholds {
  smoke?: Limit[];
  behavior?: Limit[];
}

/** The metrics of the offline check runner (METRICS in scratch_checks.rs). */
export const CHECK_METRICS: readonly string[] = [
  'perplexity',
  ...['counterfact', 'zsre'].flatMap((set) =>
    [
      'efficacy',
      'target_probability',
      'target_rank',
      'paraphrase',
      'paraphrase_probability',
      'paraphrase_rank',
      'locality_probability',
      'locality_rank',
    ].map((metric) => `${set}_${metric}`),
  ),
];
/** Shown first: one value for each question that an edit must answer. */
const MAIN = [
  'perplexity',
  'counterfact_efficacy',
  'counterfact_paraphrase',
  'counterfact_locality_probability',
  'zsre_efficacy',
  'zsre_paraphrase',
  'zsre_locality_probability',
];

const METRIC_WORDS: Record<string, string> = {
  counterfact: 'CounterFact',
  zsre: 'zsRE',
  kl: 'KL',
};
export function metricLabel(name: string): string {
  const words = name
    .split('_')
    .map((w, i) => METRIC_WORDS[w] ?? (i ? w : w[0].toUpperCase() + w.slice(1)));
  return words.join(' ');
}

function limits(v: unknown): Limit[] {
  return list(v).flatMap((raw) => {
    const o = obj(raw);
    if (!o || !str(o.metric)) return [];
    const bounds = Object.fromEntries(BOUNDS.filter((b) => num(o[b])).map((b) => [b, o[b]]));
    return [{ metric: o.metric, ...bounds } as Limit];
  });
}
export function bundleLimits(b: CheckBundle): Limit[] {
  const t = obj(b.thresholds);
  return [...limits(t?.smoke), ...limits(t?.behavior)];
}
export function limitText(limit: Limit): string {
  return BOUNDS.filter((b) => limit[b] !== undefined)
    .map((b) => `${BOUND_LABEL[b]} ${limit[b]}`)
    .join(', ');
}
export function breaksLimit(limit: Limit, parent: number, child: number): boolean {
  return (
    (limit.min !== undefined && child < limit.min) ||
    (limit.max !== undefined && child > limit.max) ||
    (limit.max_increase !== undefined && child - parent > limit.max_increase) ||
    (limit.max_decrease !== undefined && parent - child > limit.max_decrease)
  );
}

export interface MetricRow {
  name: string;
  parent: number;
  child: number;
  change: number;
  /** What the sign of the change means for this metric. It is not a verdict. */
  meaning: string;
  limits: Limit[];
  broken: boolean;
  main: boolean;
}

/** The parent and child values of a check bundle, main values and limited values first. */
export function metricRows(b: CheckBundle): MetricRow[] {
  const all = bundleLimits(b);
  const rows = [
    ...list(obj(b.measured_report)?.metrics),
    ...list(obj(b.behavior_direction)?.metrics),
  ].flatMap((raw): MetricRow[] => {
    const m = obj(raw);
    if (!m || !str(m.name) || !num(m.parent) || !num(m.child)) return [];
    const { name, parent, child } = m as { name: string; parent: number; child: number };
    const change = child - parent;
    const good = m.better === 'higher' ? change > 0 : change < 0;
    const own = all.filter((l) => l.metric === name);
    return [
      {
        name,
        parent,
        child,
        change,
        limits: own,
        meaning:
          change === 0
            ? 'No change'
            : m.better === 'higher' || m.better === 'lower'
              ? `${good ? 'Better' : 'Worse'} (${m.better} is better)`
              : 'Changed',
        broken: own.some((l) => breaksLimit(l, parent, child)),
        main: own.length > 0 || MAIN.includes(name) || !CHECK_METRICS.includes(name),
      },
    ];
  });
  const rank = (r: MetricRow) => (r.broken ? 0 : r.limits.length ? 1 : r.main ? 2 : 3);
  return rows
    .map((row, i) => ({ row, i }))
    .sort((x, y) => rank(x.row) - rank(y.row) || x.i - y.i)
    .map((x) => x.row);
}

export function sampleReplies(b: CheckBundle): { parent: string; child: string } | null {
  const report = obj(b.measured_report);
  return report && str(report.parent_generation) && str(report.child_generation)
    ? { parent: report.parent_generation, child: report.child_generation }
    : null;
}

export interface LimitForm {
  key: string;
  check: 'smoke' | 'behavior';
  metric: string;
  bound: Bound;
  value: string;
}

/** The `thresholds` field of a check request, or the reason that it is not complete. */
export function buildThresholds(rows: readonly LimitForm[]): {
  value?: Thresholds;
  error?: string;
} {
  const out: Thresholds = {};
  for (const [i, row] of rows.entries()) {
    const value = Number(row.value);
    if (!row.metric) return { error: `Limit ${i + 1}: select a metric.` };
    if (!row.value.trim() || !Number.isFinite(value))
      return { error: `Limit ${i + 1}: enter a number.` };
    if ((row.bound === 'max_increase' || row.bound === 'max_decrease') && value < 0)
      return { error: `Limit ${i + 1}: enter 0 or more.` };
    const rows = (out[row.check] ??= []);
    const same = rows.find((l) => l.metric === row.metric);
    if (same?.[row.bound] !== undefined)
      return { error: `Limit ${i + 1}: this limit is in the list twice.` };
    if (same) same[row.bound] = value;
    else rows.push({ metric: row.metric, [row.bound]: value });
    if (rows.length > 32) return { error: 'Use at most 32 limits for each check.' };
  }
  return out.smoke || out.behavior ? { value: out } : {};
}

// ---- Registered marker check ----

export interface MarkerRow {
  side: string;
  parent: number;
  child: number;
  prompts: number;
  classes: string;
}
export function markerRows(
  raw: unknown,
): { name: string; partition: string; rows: MarkerRow[] } | null {
  const r = obj(raw);
  if (!r || !str(r.name) || !str(r.partition)) return null;
  const rows = (
    [
      ['positive', 'Positive prompts'],
      ['negative', 'Negative prompts'],
    ] as const
  ).flatMap(([key, label]) => {
    const side = obj(r[key]);
    if (!side || !num(side.parent_rate) || !num(side.child_rate)) return [];
    const parent = obj(side.parent_class_counts) ?? {},
      child = obj(side.child_class_counts) ?? {};
    return [
      {
        side: label,
        parent: side.parent_rate,
        child: side.child_rate,
        prompts: list(side.hits).length,
        classes: [...new Set([...Object.keys(parent), ...Object.keys(child)])]
          .map((c) => `${c.replaceAll('_', ' ')} ${text(parent[c] ?? 0)} → ${text(child[c] ?? 0)}`)
          .join(', '),
      },
    ];
  });
  return {
    name: r.name,
    partition: r.partition === 'final_gate' ? 'final gate' : r.partition,
    rows,
  };
}

export const signedValue = (v: number): string => (v > 0 ? `+${fmt(v)}` : fmt(v));
