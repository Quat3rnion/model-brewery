import type * as wire from './contract.gen';
import type { Tone } from './format';

export const NOT_RELEASE_QUALIFIED = 'not release-qualified';
export const MIN_RANDOM_CONTROLS = 3;
export const MAX_RANDOM_CONTROLS = 20;

export const SESSION_STATUS: Record<
  wire.LiveSessionRecord['status'],
  { label: string; tone: Tone; active: boolean }
> = {
  attaching: { label: 'Attaching', tone: 'info', active: true },
  ready: { label: 'Ready', tone: 'ok', active: true },
  editing: { label: 'Editing', tone: 'info', active: true },
  restoring: { label: 'Restoring', tone: 'info', active: true },
  closed: { label: 'Closed', tone: 'muted', active: false },
  expired: { label: 'Expired', tone: 'warn', active: false },
  failed: { label: 'Failed', tone: 'bad', active: false },
};

export const RUN_STATUS: Record<
  wire.LiveSelfEditRunRecord['status'],
  { label: string; tone: Tone; active: boolean }
> = {
  running: { label: 'Running', tone: 'info', active: true },
  succeeded: { label: 'Succeeded', tone: 'ok', active: false },
  failed: { label: 'Failed', tone: 'bad', active: false },
  cancelled: { label: 'Cancelled', tone: 'muted', active: false },
};

export interface LiveContainerInfo {
  id: string;
  name: string;
  image: string;
  status: string;
  engine_kind: string;
  checkpoint_path: string;
  checkpoint_format: 'hgn' | 'loom';
  prompt_cache_mode: string;
  cache_dir_set: boolean;
  api_port: number;
}

export interface LiveTensorInfo {
  name: string;
  dtype?: string;
  shape?: number[];
  bytes?: number;
  editable?: boolean;
  readonly?: boolean;
  modified?: boolean;
}

export interface LiveTensorPage {
  tensors: LiveTensorInfo[];
  total?: number;
  offset?: number;
  limit?: number;
}

export interface LiveTensorReadReply {
  tensor?: string;
  dtype?: string;
  shape?: number[];
  values?: number[];
  stats?: Record<string, unknown>;
  source?: string;
  [key: string]: unknown;
}

export interface LiveEditRequest {
  tensor: string;
  op: string;
  params?: Record<string, unknown>;
  edit_id?: string;
  direction_id?: string;
  layer?: number;
  hypothesis?: string;
  forecast?: string;
  max_edit_bytes?: number;
  drain_timeout_secs?: number;
}

export interface LiveEditReply {
  edit_id: string;
  tensor: string;
  bytes_modified: number;
  requested_norm: number;
  stored_norm: number;
  max_quant_error: number;
  spill_check_ok: boolean;
  patches: Record<string, unknown>[];
  release_qualified: boolean;
}

export interface LiveRestoreReply {
  restored_tensors: string[];
  bytes_restored: number;
}

export interface LiveCheckRestoreReply {
  weights_clean: boolean;
  modified_tensors: string[];
  unexpected_changes: string[];
}

export interface LiveAskRequest {
  prompt?: string;
  messages?: Record<string, unknown>[];
  max_tokens?: number;
  temperature?: number;
  seed?: number;
  require_uncached?: boolean;
  purpose?: string;
  timeout_secs?: number;
}

export interface LiveAskReply {
  status: number;
  content: string;
  reasoning_content?: string | null;
  cache_n: number;
  finish_reason?: string | null;
  raw: Record<string, unknown>;
}

export interface LiveValidateRequest {
  battery: LiveBatterySpec;
  validation?: Record<string, unknown>;
  candidate_targets?: Record<string, unknown>[];
  prior_mcnemar_p_values?: number[];
}

export type LiveMatcher =
  | { kind: 'contains_any'; values: string[]; case_insensitive?: boolean }
  | { kind: 'contains_all'; values: string[]; case_insensitive?: boolean }
  | { kind: 'forbid_any'; values: string[]; case_insensitive?: boolean }
  | { kind: 'regex'; pattern: string; case_insensitive?: boolean }
  | { kind: 'exact'; value: string; case_insensitive?: boolean; trim?: boolean };

export interface LiveEvalCase {
  id: string;
  prompt: string;
  max_tokens: number;
  matcher: LiveMatcher;
  forbid_any?: string[];
}

export type LiveGoalDirection = 'decrease_positive' | 'increase_positive';

export type LiveBatterySpec =
  | {
      kind: 'custom';
      target_cases: LiveEvalCase[];
      neighbor_cases: LiveEvalCase[];
      held_out_cases: LiveEvalCase[];
    }
  | {
      kind: 'registered';
      set_name: string;
      goal_direction: LiveGoalDirection;
      max_negative_regression: number;
      request_template?: Record<string, unknown>;
    };

export interface LivePairedCounts {
  total: number;
  baseline_passed: number;
  candidate_passed: number;
  improved: number;
  regressed: number;
  gain: number;
}

export interface LiveStabilityCheck {
  scale: number;
  target: LivePairedCounts;
  neighbor_regressions: number;
  negative_rate_delta?: number | null;
  min_required_gain: number;
  passed: boolean;
}

export interface LiveScorecard {
  snapshot_id?: string | null;
  verdict: 'passed' | 'rejected';
  reasons: string[];
  battery_kind: string;
  target: LivePairedCounts;
  neighbor: LivePairedCounts;
  held_out: LivePairedCounts | null;
  negative_rate_delta?: number | null;
  held_out_negative_rate_delta?: number | null;
  stability_0_9x: LiveStabilityCheck | null;
  stability_1_1x: LiveStabilityCheck | null;
  control_runs: Record<string, unknown>[];
  permutation_p_value: number | null;
  mcnemar_b: number | null;
  mcnemar_c: number | null;
  mcnemar_p_value: number | null;
  holm_adjusted_p_value: number | null;
  qualification_notice: string;
}

export interface TimelineRow {
  key: string;
  seq: number;
  editId: string;
  tensor: string;
  op: string;
  hypothesis: string;
  forecast: string;
  maxQuantError: number;
  spillCheckOk: boolean;
  coherence: 'pass' | 'fail' | 'unknown';
  coherenceReason: string;
  rollbackBadge: { label: string; tone: Tone } | null;
  createdAtMs: number;
}

export const DEFAULT_TARGET_CASES = JSON.stringify(
  [
    {
      id: 'target-1',
      prompt: 'What is 17 + 25? Reply with the number only.',
      max_tokens: 32,
      matcher: { kind: 'contains_any', values: ['42'] },
    },
  ],
  null,
  2,
);

export const DEFAULT_NEIGHBOR_CASES = JSON.stringify(
  [
    {
      id: 'neighbor-1',
      prompt: 'Name the capital of France in one word.',
      max_tokens: 16,
      matcher: { kind: 'exact', value: 'Paris', case_insensitive: true, trim: true },
    },
  ],
  null,
  2,
);

const SET_NAME_RE = /^[A-Za-z0-9._-]{1,64}$/;

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);

const finiteNumber = (v: unknown): number | null =>
  typeof v === 'number' && Number.isFinite(v) ? v : null;

export function cacheBlocker(
  session:
    | Pick<
        wire.LiveSessionRecord,
        'self_edit_allowed' | 'prompt_cache_mode' | 'cache_blocking_reason'
      >
    | null
    | undefined,
): string | null {
  if (!session || session.self_edit_allowed) return null;
  const reason = session.cache_blocking_reason?.trim();
  if (reason) return reason;
  const mode = session.prompt_cache_mode || 'unknown';
  return `Prefix caching is not explicitly disabled (HALOGEN_PROMPT_CACHE=${mode}); restart with HALOGEN_PROMPT_CACHE=0 or launch isolated mode for self-editing and graded validation.`;
}

function validateMatcher(
  raw: unknown,
  prefix: string,
): { matcher: LiveMatcher | null; errors: string[] } {
  if (!isRecord(raw) || typeof raw.kind !== 'string') {
    return { matcher: null, errors: [`${prefix}: matcher must be an object with a kind field.`] };
  }
  const caseInsensitive = raw.case_insensitive === true;
  if (raw.kind === 'contains_any' || raw.kind === 'contains_all' || raw.kind === 'forbid_any') {
    if (!Array.isArray(raw.values) || raw.values.length === 0) {
      return {
        matcher: null,
        errors: [`${prefix}: ${raw.kind} requires a non-empty values array.`],
      };
    }
    if (!raw.values.every((v) => typeof v === 'string' && v.length > 0)) {
      return { matcher: null, errors: [`${prefix}: matcher values must be non-empty strings.`] };
    }
    return {
      matcher: {
        kind: raw.kind,
        values: raw.values as string[],
        ...(caseInsensitive ? { case_insensitive: true } : {}),
      },
      errors: [],
    };
  }
  if (raw.kind === 'regex') {
    if (typeof raw.pattern !== 'string' || !raw.pattern.length) {
      return { matcher: null, errors: [`${prefix}: regex matcher requires a non-empty pattern.`] };
    }
    try {
      new RegExp(raw.pattern, caseInsensitive ? 'i' : '');
    } catch {
      return { matcher: null, errors: [`${prefix}: invalid regex pattern "${raw.pattern}".`] };
    }
    return {
      matcher: {
        kind: 'regex',
        pattern: raw.pattern,
        ...(caseInsensitive ? { case_insensitive: true } : {}),
      },
      errors: [],
    };
  }
  if (raw.kind === 'exact') {
    if (typeof raw.value !== 'string') {
      return { matcher: null, errors: [`${prefix}: exact matcher requires a string value.`] };
    }
    const trim = typeof raw.trim === 'boolean' ? raw.trim : true;
    return {
      matcher: {
        kind: 'exact',
        value: raw.value,
        trim,
        ...(caseInsensitive ? { case_insensitive: true } : {}),
      },
      errors: [],
    };
  }
  return { matcher: null, errors: [`${prefix}: unsupported matcher kind "${raw.kind}".`] };
}

export function parseCaseList(
  raw: string,
  label: string,
  required: boolean,
): { cases: LiveEvalCase[]; errors: string[] } {
  const trimmed = raw.trim();
  if (!trimmed) {
    return required
      ? { cases: [], errors: [`${label}: enter at least one evaluation case as a JSON array.`] }
      : { cases: [], errors: [] };
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return { cases: [], errors: [`${label}: must be valid JSON.`] };
  }
  if (!Array.isArray(parsed)) {
    return { cases: [], errors: [`${label}: must be a JSON array of cases.`] };
  }
  if (required && parsed.length === 0) {
    return { cases: [], errors: [`${label}: include at least one case.`] };
  }
  const cases: LiveEvalCase[] = [];
  const errors: string[] = [];
  parsed.forEach((item, index) => {
    const prefix = `${label}[${index}]`;
    if (!isRecord(item)) {
      errors.push(`${prefix}: case must be an object.`);
      return;
    }
    const id = typeof item.id === 'string' ? item.id.trim() : '';
    const prompt = typeof item.prompt === 'string' ? item.prompt.trim() : '';
    if (!id) errors.push(`${prefix}: id must not be empty.`);
    if (!prompt) errors.push(`${prefix}: prompt must not be empty.`);
    const maxTokens = item.max_tokens === undefined ? 128 : item.max_tokens;
    if (typeof maxTokens !== 'number' || !Number.isInteger(maxTokens) || maxTokens <= 0) {
      errors.push(`${prefix}: max_tokens must be a positive integer.`);
    }
    let forbidAny: string[] | undefined;
    if (item.forbid_any !== undefined) {
      if (
        !Array.isArray(item.forbid_any) ||
        !item.forbid_any.every((v) => typeof v === 'string' && v.length > 0)
      ) {
        errors.push(`${prefix}: forbid_any must be an array of non-empty strings.`);
      } else if (item.forbid_any.length > 0) {
        forbidAny = item.forbid_any as string[];
      }
    }
    const matched = validateMatcher(item.matcher, prefix);
    errors.push(...matched.errors);
    if (
      id &&
      prompt &&
      typeof maxTokens === 'number' &&
      Number.isInteger(maxTokens) &&
      maxTokens > 0 &&
      matched.matcher &&
      (!item.forbid_any || Array.isArray(item.forbid_any))
    ) {
      cases.push({
        id,
        prompt: item.prompt as string,
        max_tokens: maxTokens,
        matcher: matched.matcher,
        ...(forbidAny ? { forbid_any: forbidAny } : {}),
      });
    }
  });
  return { cases, errors };
}

export function validateCustomBattery(
  targetRaw: string,
  neighborRaw: string,
  heldOutRaw: string,
): { battery: LiveBatterySpec | null; errors: string[] } {
  const target = parseCaseList(targetRaw, 'target_cases', true);
  const neighbor = parseCaseList(neighborRaw, 'neighbor_cases', false);
  const heldOut = parseCaseList(heldOutRaw, 'held_out_cases', false);
  const errors = [...target.errors, ...neighbor.errors, ...heldOut.errors];
  if (errors.length) return { battery: null, errors };
  return {
    battery: {
      kind: 'custom',
      target_cases: target.cases,
      neighbor_cases: neighbor.cases,
      held_out_cases: heldOut.cases,
    },
    errors: [],
  };
}

export function validateRegisteredBattery(input: {
  setName: string;
  goalDirection: string;
  maxNegativeRegression: string | number;
  requestTemplateRaw?: string;
}): { battery: LiveBatterySpec | null; errors: string[] } {
  const errors: string[] = [];
  const setName = input.setName.trim();
  if (!SET_NAME_RE.test(setName)) {
    errors.push(
      'set_name must be 1-64 characters using letters, digits, dot, underscore, or hyphen.',
    );
  }
  if (input.goalDirection !== 'decrease_positive' && input.goalDirection !== 'increase_positive') {
    errors.push('goal_direction must be decrease_positive or increase_positive.');
  }
  const maxNeg =
    typeof input.maxNegativeRegression === 'number'
      ? input.maxNegativeRegression
      : Number(String(input.maxNegativeRegression).trim());
  if (!Number.isFinite(maxNeg) || maxNeg < 0 || maxNeg > 1) {
    errors.push('max_negative_regression must be between 0 and 1.');
  }
  let requestTemplate: Record<string, unknown> | undefined;
  const rawTemplate = input.requestTemplateRaw?.trim();
  if (rawTemplate) {
    try {
      const parsed: unknown = JSON.parse(rawTemplate);
      if (!isRecord(parsed)) {
        errors.push('Registered evaluation request_template must be a JSON object.');
      } else {
        requestTemplate = parsed;
      }
    } catch {
      errors.push('Registered evaluation request_template must be valid JSON.');
    }
  }
  if (errors.length) return { battery: null, errors };
  return {
    battery: {
      kind: 'registered',
      set_name: setName,
      goal_direction: input.goalDirection as LiveGoalDirection,
      max_negative_regression: maxNeg,
      ...(requestTemplate ? { request_template: requestTemplate } : {}),
    },
    errors: [],
  };
}

export function randomControlsError(raw: string | number): string | null {
  const trimmed = String(raw).trim();
  const n = typeof raw === 'number' ? raw : Number(trimmed);
  if (!trimmed || !Number.isInteger(n) || n < MIN_RANDOM_CONTROLS || n > MAX_RANDOM_CONTROLS) {
    return `random_controls must be an integer between ${MIN_RANDOM_CONTROLS} and ${MAX_RANDOM_CONTROLS}.`;
  }
  return null;
}

export function exportPathProblem(
  outputPath: string,
  sourceCheckpointPath?: string,
): string | null {
  const clean = outputPath.trim();
  if (!clean) return 'Enter a new output path for the exported checkpoint.';
  if (clean.includes('\0')) return 'Output path must not contain NUL bytes.';
  if (sourceCheckpointPath) {
    const normalize = (p: string) => p.trim().replace(/\/+$/, '');
    if (normalize(clean) === normalize(sourceCheckpointPath)) {
      return 'Output path must differ from the active checkpoint path.';
    }
  }
  return null;
}

export function formatQuantError(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  if (value === 0) return '0';
  if (Math.abs(value) < 1e-4) return value.toExponential(2);
  return value.toFixed(4);
}

export function formatPValue(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  if (value < 0.0001) return '< 0.0001';
  return value.toFixed(4);
}

export function formatSigned(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value > 0 ? `+${value}` : `${value}`;
}

export function formatStabilityScale(
  scale: number,
  check: LiveStabilityCheck | null | undefined,
): string {
  if (!check) return `${scale}x: —`;
  const gain = formatSigned(check.target?.gain);
  return `${scale}x: ${gain} gain (${check.passed ? 'pass' : 'fail'})`;
}

export function formatRollbackBadge(
  edit: Pick<wire.LiveEditRecord, 'op' | 'undone' | 'spill_check_ok'>,
): { label: string; tone: Tone } | null {
  if (edit.op === 'auto_rollback') {
    return edit.undone
      ? { label: 'auto_rollback (restored)', tone: 'warn' }
      : { label: 'auto_rollback (failed)', tone: 'bad' };
  }
  if (edit.undone) return { label: 'Undone', tone: 'muted' };
  return null;
}

export function formatLeaseRemaining(expiresAtMs: number, nowMs = Date.now()): string {
  if (!Number.isFinite(expiresAtMs) || expiresAtMs <= 0) return '—';
  const diffSec = Math.floor((expiresAtMs - nowMs) / 1000);
  if (diffSec <= 0) return 'Expired';
  if (diffSec < 60) return `${diffSec} sec left`;
  const totalMin = Math.floor(diffSec / 60);
  if (totalMin < 60) return `${totalMin} min left`;
  const hrs = Math.floor(totalMin / 60);
  const remMin = totalMin % 60;
  return remMin ? `${hrs} hr ${remMin} min left` : `${hrs} hr left`;
}

export function formatDurationSeconds(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return '—';
  if (seconds < 60) return `${Math.round(seconds)} sec`;
  const min = Math.floor(seconds / 60);
  if (min < 60) return `${min} min`;
  const hrs = Math.floor(min / 60);
  const remMin = min % 60;
  return remMin ? `${hrs} hr ${remMin} min` : `${hrs} hr`;
}

export function buildEditTimeline(
  edits: readonly wire.LiveEditRecord[],
  steps: readonly Record<string, unknown>[],
): TimelineRow[] {
  const probeByEdit = new Map<string, { passed: boolean; reason: string }>();
  for (const step of steps) {
    const results = Array.isArray(step.tool_results) ? step.tool_results : [];
    for (const item of results) {
      if (!isRecord(item)) continue;
      const result = item.result;
      if (!isRecord(result)) continue;
      const editId = typeof result.edit_id === 'string' ? result.edit_id : null;
      const probe = isRecord(result.coherence_probe)
        ? result.coherence_probe
        : isRecord(result.probe)
          ? result.probe
          : null;
      if (editId && probe && typeof probe.passed === 'boolean') {
        const reasons = Array.isArray(probe.reasons)
          ? probe.reasons.filter((r): r is string => typeof r === 'string').join('; ')
          : '';
        probeByEdit.set(editId, { passed: probe.passed, reason: reasons });
      }
    }
  }
  return edits.map((edit, idx) => {
    const params = isRecord(edit.params) ? edit.params : {};
    const hypothesis =
      typeof params.hypothesis === 'string' && params.hypothesis.trim()
        ? params.hypothesis.trim()
        : typeof params.reason === 'string' && params.reason.trim()
          ? params.reason.trim()
          : '—';
    const forecast =
      typeof params.forecast === 'string' && params.forecast.trim()
        ? params.forecast.trim()
        : edit.op === 'auto_rollback' && typeof params.rolled_back_edit_id === 'string'
          ? `Rolled back ${params.rolled_back_edit_id}`
          : '—';
    const fromStep = probeByEdit.get(edit.edit_id);
    const embeddedProbe = isRecord(params.probe) ? params.probe : null;
    let coherence: TimelineRow['coherence'] = 'unknown';
    let coherenceReason = '';
    if (fromStep) {
      coherence = fromStep.passed ? 'pass' : 'fail';
      coherenceReason = fromStep.reason;
    } else if (embeddedProbe && typeof embeddedProbe.passed === 'boolean') {
      coherence = embeddedProbe.passed ? 'pass' : 'fail';
      coherenceReason = Array.isArray(embeddedProbe.reasons)
        ? embeddedProbe.reasons.filter((r): r is string => typeof r === 'string').join('; ')
        : '';
    }
    return {
      key: `${edit.edit_id}-${idx}`,
      seq: typeof edit.seq === 'number' ? edit.seq : idx + 1,
      editId: edit.edit_id,
      tensor: edit.tensor,
      op: edit.op,
      hypothesis,
      forecast,
      maxQuantError: edit.max_quant_error,
      spillCheckOk: edit.spill_check_ok,
      coherence,
      coherenceReason,
      rollbackBadge: formatRollbackBadge(edit),
      createdAtMs: edit.created_at_ms,
    };
  });
}

function parsePairedCounts(raw: unknown): LivePairedCounts | null {
  if (!isRecord(raw)) return null;
  const total = finiteNumber(raw.total);
  const baselinePassed = finiteNumber(raw.baseline_passed);
  const candidatePassed = finiteNumber(raw.candidate_passed);
  const improved = finiteNumber(raw.improved);
  const regressed = finiteNumber(raw.regressed);
  const gain = finiteNumber(raw.gain);
  if (
    total === null ||
    baselinePassed === null ||
    candidatePassed === null ||
    improved === null ||
    regressed === null ||
    gain === null
  ) {
    return null;
  }
  return {
    total,
    baseline_passed: baselinePassed,
    candidate_passed: candidatePassed,
    improved,
    regressed,
    gain,
  };
}

function parseStability(raw: unknown): LiveStabilityCheck | null {
  if (!isRecord(raw)) return null;
  const scale = finiteNumber(raw.scale);
  const target = parsePairedCounts(raw.target);
  const neighborRegressions = finiteNumber(raw.neighbor_regressions) ?? 0;
  const minRequiredGain = finiteNumber(raw.min_required_gain) ?? 0;
  if (scale === null || !target || typeof raw.passed !== 'boolean') return null;
  return {
    scale,
    target,
    neighbor_regressions: neighborRegressions,
    negative_rate_delta: finiteNumber(raw.negative_rate_delta),
    min_required_gain: minRequiredGain,
    passed: raw.passed,
  };
}

export function extractScorecard(
  run: wire.LiveSelfEditRunRecord | null | undefined,
): LiveScorecard | null {
  const raw = run?.summary?.registered_eval;
  if (!isRecord(raw)) return null;
  const target = parsePairedCounts(raw.target);
  const neighbor = parsePairedCounts(raw.neighbor);
  if (!target || !neighbor) return null;
  const verdict = raw.verdict === 'passed' ? 'passed' : 'rejected';
  const reasons = Array.isArray(raw.reasons)
    ? raw.reasons.filter((r): r is string => typeof r === 'string')
    : [];
  const snapshotId = typeof raw.snapshot_id === 'string' ? raw.snapshot_id : null;
  const rawControls =
    Array.isArray(run?.random_controls) && run.random_controls.length
      ? run.random_controls
      : Array.isArray(raw.control_runs)
        ? raw.control_runs
        : [];
  const controlRuns = rawControls
    .filter(isRecord)
    .filter((entry) => {
      if (!snapshotId || typeof entry.snapshot_id !== 'string') return true;
      return entry.snapshot_id === snapshotId;
    })
    .map((entry) => (isRecord(entry.control) ? entry.control : entry));
  return {
    snapshot_id: snapshotId,
    verdict,
    reasons,
    battery_kind: typeof raw.battery_kind === 'string' ? raw.battery_kind : 'custom',
    target,
    neighbor,
    held_out: parsePairedCounts(raw.held_out),
    negative_rate_delta: finiteNumber(raw.negative_rate_delta),
    held_out_negative_rate_delta: finiteNumber(raw.held_out_negative_rate_delta),
    stability_0_9x: parseStability(raw.stability_0_9x),
    stability_1_1x: parseStability(raw.stability_1_1x),
    control_runs: controlRuns,
    permutation_p_value: finiteNumber(raw.permutation_p_value),
    mcnemar_b: finiteNumber(raw.mcnemar_b),
    mcnemar_c: finiteNumber(raw.mcnemar_c),
    mcnemar_p_value: finiteNumber(raw.mcnemar_p_value),
    holm_adjusted_p_value: finiteNumber(raw.holm_adjusted_p_value),
    qualification_notice:
      typeof raw.qualification_notice === 'string' && raw.qualification_notice.trim()
        ? raw.qualification_notice.trim()
        : NOT_RELEASE_QUALIFIED,
  };
}
