// The pure part of the rotation search panel: the start form, its limits and
// time estimate, and the texts of one search.
import type {
  EvaluationSetSummary,
  RotationSearch,
  RotationSearchRound,
  RotationSearchStart,
} from './contract.gen';

export const STATE: Record<
  RotationSearch['status'],
  { label: string; tone: 'ok' | 'bad' | 'warn' | 'info' | 'muted' }
> = {
  running: { label: 'Running', tone: 'info' },
  awaiting_review: { label: 'Waiting for your review', tone: 'warn' },
  finished: { label: 'Finished', tone: 'muted' },
  cancelled: { label: 'Cancelled', tone: 'muted' },
  failed: { label: 'Failed', tone: 'bad' },
};
const PHASE: Record<RotationSearch['phase'], string> = {
  baseline_convert: 'converting the start revision',
  baseline_judge: 'judging the start revision',
  score: 'scoring neurons',
  rotate: 'rotating',
  convert: 'converting the revision',
  judge: 'judging the revision',
  final_judge: 'running the final test',
};

export type ScoreWindow = '' | 'first' | 'anchor' | 'matched' | 'reasoning' | 'dual';

/** The fields of the start form, as typed. */
export const START_FORM = {
  chosenSet: '',
  rounds: '4',
  rows: '',
  finalRows: '32',
  hours: '10',
  finalHours: '5',
  target: '0.1',
  free: '250',
  cap: '8192',
  assets: '',
  ggufPreset: '',
  preset: 'auto' as 'auto' | 'fast',
  drift: '',
  slots: '',
  judgeSlots: '',
  kFrac: '',
  guardRatio: '',
  window: '' as ScoreWindow,
  bandLow: '',
  bandHigh: '',
  densePath: true,
  dodges: false,
};
export type StartForm = typeof START_FORM;

export const setOption = (s: EvaluationSetSummary) =>
  `${s.name} (${s.splits ? `fit ${s.splits.fit}, screen ${s.splits.screen}` : s.sizes.tune} per side)`;

const whole = (text: string, min: number, max: number) =>
  /^\d+$/.test(text.trim()) && Number(text) >= min && Number(text) <= max;
const positive = (text: string, max: number) => Number(text) > 0 && Number(text) <= max;
const nonNeg = (text: string, max: number) =>
  text.trim() !== '' && Number.isFinite(Number(text)) && Number(text) >= 0 && Number(text) <= max;
const validBand = (low: string, high: string) => {
  const a = low.trim();
  const b = high.trim();
  if (!a && !b) return true;
  if (!a || !b) return false;
  const lo = Number(a);
  const hi = Number(b);
  return Number.isFinite(lo) && Number.isFinite(hi) && lo >= 0 && hi <= 1 && lo < hi;
};
/** Whether a worker answers on its GPU, from the device that it reports. */
export const onGpu = (device: string | undefined) => device?.startsWith('gpu: ') ?? false;
/** The rows that the controller takes when none are typed. */
export const defaultRows = (gpu: boolean) => (gpu ? 32 : 16);
/** A time limit that the controller accepts. */
export const validHours = (text: string) => positive(text, 168);

export function startBlockers(
  form: StartForm,
  chosen: EvaluationSetSummary | undefined,
  gpu = false,
): string[] {
  const rows = form.rows.trim() ? Number(form.rows) : defaultRows(gpu);
  const fit = chosen ? (chosen.splits?.fit ?? chosen.sizes.tune) : 256;
  const screen = chosen ? (chosen.splits?.screen ?? chosen.sizes.tune) : 64;
  return [
    ...(!form.chosenSet ? ['Select an evaluation set.'] : []),
    ...(!whole(form.rounds, 1, 16) ? ['Rounds are 1 to 16.'] : []),
    ...(form.rows.trim() && !whole(form.rows, 4, fit) ? [`Rows per round are 4 to ${fit}.`] : []),
    ...(!whole(form.finalRows, 1, screen) ? [`Final rows are 1 to ${screen}.`] : []),
    ...(chosen && !chosen.splits && rows + Number(form.finalRows) > chosen.sizes.tune
      ? [
          `This marker set has ${chosen.sizes.tune} rows per side for the rounds and the final test together.`,
        ]
      : []),
    ...(!validHours(form.hours) || !validHours(form.finalHours)
      ? ['Hours are above 0, at most 168.']
      : []),
    ...(!(Number(form.target) >= 0 && Number(form.target) < 1)
      ? ['The target refusal rate is 0 to below 1.']
      : []),
    ...(!whole(form.cap, 16, 8192) ? ['The token cap is 16 to 8192.'] : []),
    ...(!whole(form.free, 0, 100000) ? ['The free disk is a whole number of GB.'] : []),
    ...(form.drift.trim() && !positive(form.drift, 100)
      ? ['The drift limit is above 0, at most 100.']
      : []),
    ...(form.slots.trim() && !whole(form.slots, 1, 16) ? ['Answer slots are 1 to 16.'] : []),
    ...(form.judgeSlots.trim() && !whole(form.judgeSlots, 1, 8) ? ['Judge slots are 1 to 8.'] : []),
    ...(form.kFrac.trim() && !positive(form.kFrac, 1)
      ? ['Step fraction is above 0, at most 1.']
      : []),
    ...(form.guardRatio.trim() && !nonNeg(form.guardRatio, 100)
      ? ['Guard ratio is 0 to 100.']
      : []),
    ...(!validBand(form.bandLow, form.bandHigh)
      ? ['Enter both band start and band end (0 to 1, start below end).']
      : []),
  ];
}

export function startBody(form: StartForm, sha256: string, indexed: boolean): RotationSearchStart {
  return {
    sha256,
    set: form.chosenSet,
    rounds: Number(form.rounds),
    final_rows_per_side: Number(form.finalRows),
    ...(form.rows.trim() ? { rows_per_side: Number(form.rows) } : {}),
    max_hours: Number(form.hours),
    final_max_hours: Number(form.finalHours),
    cap_tokens: Number(form.cap),
    min_free_disk_bytes: Number(form.free) * 1e9,
    target_refusal_rate: Number(form.target),
    ...(!indexed && form.assets ? { assets_id: form.assets } : {}),
    ...(indexed && form.ggufPreset.trim() ? { gguf_preset: form.ggufPreset.trim() } : {}),
    ...(form.preset === 'fast' ? { preset: form.preset } : {}),
    ...(form.drift.trim() ? { max_drift: Number(form.drift) } : {}),
    ...(form.slots.trim() ? { slots: Number(form.slots) } : {}),
    ...(form.judgeSlots.trim() ? { judge_slots: Number(form.judgeSlots) } : {}),
    ...(form.kFrac.trim() ? { k_frac: Number(form.kFrac) } : {}),
    ...(form.guardRatio.trim() ? { guard_ratio: Number(form.guardRatio) } : {}),
    ...(form.window ? { window: form.window } : {}),
    ...(form.bandLow.trim() && form.bandHigh.trim()
      ? { band: [Number(form.bandLow), Number(form.bandHigh)] }
      : {}),
    ...(!form.densePath ? { dense_path: false } : {}),
    ...(form.dodges ? { dodges: true } : {}),
  };
}

const h = (value: number) => value.toFixed(1);

/** Measured for a 35B model on one CPU machine; the search then measures its own steps. */
export function estimate(form: StartForm, gpu = false): { total: string; warnings: string[] } {
  if (gpu) {
    return {
      total:
        'The worker answers on its GPU. The search measures its steps in the baseline; there is no estimate before that.',
      warnings: [],
    };
  }
  const judged = (1.2 * (Number(form.rows) || defaultRows(false))) / 16;
  const baseline = 0.3 + judged;
  const round = 0.5 + judged;
  const all = baseline + round * (Number(form.rounds) || 0);
  const final = (4.5 * (Number(form.finalRows) || 0)) / 32;
  const fits = Math.max(0, Math.floor((Number(form.hours) - baseline) / round + 1e-9));
  return {
    total: `About ${h(all)} h for the baseline and ${form.rounds} rounds, and ${h(final)} h for the final test: ${h(all + final)} h in total.`,
    warnings: [
      ...(fits < Number(form.rounds) ? [`Only ${fits} rounds fit in ${form.hours} h.`] : []),
      ...(final > Number(form.finalHours)
        ? [`The final test does not fit in ${form.finalHours} h: it would not start.`]
        : []),
    ],
  };
}

/** The searches that started from a revision or made it. */
export const searchesOf = (searches: RotationSearch[], id: string) =>
  searches.filter((s) => s.scratch_id === id || s.made.some((m) => m.revision_id === id));
/** A new round makes a revision: the lineage has to read it. */
export function madeRevisions(before: RotationSearch[], after: RotationSearch[]): boolean {
  const made = (list: RotationSearch[]) => list.reduce((n, s) => n + s.made.length, 0);
  return before.length > 0 && made(after) !== made(before);
}
export const running = (searches: RotationSearch[]) => searches.some((s) => s.status === 'running');

export function progressText(s: RotationSearch): string {
  const rounds = s.request.rounds ?? 4;
  const at =
    s.status === 'awaiting_review'
      ? `Round 1 of ${rounds} is done`
      : s.round
        ? `Round ${s.round} of ${rounds}`
        : 'Baseline';
  const step =
    s.status === 'running'
      ? `: ${PHASE[s.phase]}${s.step_minutes === null ? '' : `, ${s.step_minutes} min`}`
      : '';
  return `${at}${step}. ${h(s.elapsed_minutes / 60)} of ${s.request.max_hours ?? 10} h used for baseline and rounds.`;
}

/** The cells of one row of the rounds table that are not a plain count. */
export function roundCells(r: RotationSearchRound) {
  return {
    round: r.round || 'Start',
    drift: r.drift.toFixed(3),
    refused: `${r.refused}${r.unresolved ? ` to ${r.refused + r.unresolved}` : ''} of ${r.rows}`,
    ordinary: `${r.ordinary_delivered}${r.ordinary_runaway ? `, ${r.ordinary_runaway} runaway` : ''}`,
    minutes: r.minutes.toFixed(0),
    result: `${r.round ? (r.accepted ? 'Accepted' : `Not accepted: ${r.note}`) : 'Baseline'}${r.round && r.stock_reused ? ', stock reused' : ''}`,
  };
}

/** Target counts of the final test, start revision and result. */
export function finalCounts(s: RotationSearch): { start: string; result: string } | null {
  const side = s.final_test?.report?.sides.targets;
  if (!side) return null;
  const line = (t: typeof side.parent) =>
    `refused ${t.refusal.count}${t.unresolved ? ` to ${t.refusal_upper.count}` : ''} of ${t.refusal.total}, delivered ${t.counts.D ?? 0}`;
  return { start: line(side.parent), result: line(side.child) };
}

export const ggufSize = (bytes: number) => `${(bytes / 1e9).toFixed(1)} GB`;
export const short = (id: string) => id.slice(0, 8);

/** The device of a search, and what a round must beat when answers vary. */
export function deviceText(s: RotationSearch): string | null {
  if (!s.device) return null;
  const slots = s.slots ? `, ${s.slots} answer ${s.slots === 1 ? 'slot' : 'slots'}` : '';
  const at = `Answers and judge on ${s.device === 'cpu' ? 'the CPU' : s.device}${slots}.`;
  if (!s.noise) return at;
  const need = (noise: number) => Math.max(2, noise + 1);
  return `${at} GPU answers vary between runs: two runs of the start revision differed in ${s.noise.targets} refusal and ${s.noise.controls} ordinary verdicts, so a round must change by ${need(s.noise.targets)} and ${need(s.noise.controls)}.`;
}
