import { describe, expect, it } from 'vitest';
import {
  buildThresholds,
  discardBlock,
  editFields,
  editSummary,
  formatSteps,
  markerRows,
  metricRows,
  parseScratchList,
  rotationBlock,
  type LimitForm,
} from './scratch';
import type { CheckBundle, ScratchRevision } from './weightspace';

const SHA = 'a'.repeat(64);
const revision = (method: string, provenance = {}, over = {}) =>
  ({
    id: 'rev-1',
    kind: 'scratch',
    state: 'scratch',
    sha256: SHA,
    qualification: 'not release-qualified',
    library_model_id: null,
    provenance: {
      parent_id: 'lib',
      parent_sha256: SHA,
      revision_id: 'rev-1',
      revision_sha256: SHA,
      worker: 'w',
      method,
      operations: [],
      tensors: [],
      tool: 't',
      tool_version: '1',
      runtime_version: '1',
      created_at_ms: 1,
      ...provenance,
    },
    delta: { changed_tensors: 120, changed_bytes: 4, delta_bytes: 8, delta_sha256: SHA },
    ...over,
  }) as unknown as ScratchRevision;
const bundle = (over = {}): CheckBundle => ({
  id: 'b',
  revision_sha256: SHA,
  parent_sha256: SHA,
  created_at_ms: 1,
  qualification: '',
  integrity: { status: 'passed' },
  smoke: { status: 'measured' },
  behavior: { status: 'measured' },
  job_refs: [],
  acknowledged_at_ms: null,
  ...over,
});

describe('parseScratchList', () => {
  it('keeps the good rows and names a row with another shape', () => {
    const { delta: _, ...old } = revision('copy', {}, { id: 'old-row' }) as unknown as Record<
      string,
      unknown
    >;
    const { rows, unreadable } = parseScratchList([revision('copy'), old, null]);
    expect(rows.map((r) => r.id)).toEqual(['rev-1']);
    expect(unreadable).toEqual(['old-row', 'row 3']);
  });
  it('does not hide a check bundle that it cannot read', () => {
    expect(
      parseScratchList([revision('copy', {}, { check_bundle: { id: 'b' } })]).unreadable,
    ).toEqual(['rev-1']);
  });
  it('fills lists that are absent', () => {
    const row = parseScratchList([
      revision(
        'copy',
        { operations: undefined },
        { check_bundle: { ...bundle(), job_refs: undefined } },
      ),
    ]).rows[0];
    expect(row.provenance.operations).toEqual([]);
    expect(row.check_bundle!.job_refs).toEqual([]);
  });
  it('rejects a reply that is not a list', () => {
    expect(() => parseScratchList({})).toThrow();
  });
});

describe('steps of a format', () => {
  it('offers no step that the controller refuses', () => {
    const steps = (r: ScratchRevision) => {
      const { note, ...rest } = formatSteps(r);
      return rest;
    };
    expect(steps(revision('direct'))).toEqual({
      compare: true,
      spectra: true,
      checks: true,
      exportLora: true,
    });
    expect(
      steps(
        revision(
          'ablate_direction',
          { indexed_hf: { editor: 'e' } },
          { kind: 'scratch_indexed_hf' },
        ),
      ),
    ).toEqual({ compare: false, spectra: false, checks: false, exportLora: true });
    expect(steps(revision('ablate_direction', {}, { kind: 'scratch_hgn' }))).toEqual({
      compare: false,
      spectra: false,
      checks: true,
      exportLora: false,
    });
    expect(steps(revision('compile_program', { compiled_program: {} }))).toEqual({
      compare: false,
      spectra: true,
      checks: true,
      exportLora: false,
    });
  });
  it('names the children that block a discard', () => {
    const child = (id: string) => revision('direct', { parent_id: 'rev-1' }, { id });
    expect(discardBlock(revision('copy'), [revision('copy')])).toBeNull();
    expect(discardBlock(revision('copy'), [child('c1')])).toBe('Discard its child revision first.');
    expect(discardBlock(revision('copy'), [child('c1'), child('c2')])).toBe(
      'Discard its 2 child revisions first.',
    );
  });
});

describe('editFields', () => {
  const fields = (r: ScratchRevision, name?: (id: string) => string) =>
    Object.fromEntries(editFields(r, name).map((f) => [f.label, f.value]));
  it('shows the direction, layers, strength and import source of an ablation', () => {
    const r = revision('ablate_direction', {
      ablation: {
        direction: { id: 'dir-7', version: 2, layer: 22 },
        first_layer: 4,
        last_layer: 30,
        alpha: 1.5,
        variant: 'norm_preserving',
        kernel: { shape: 'flat', peak: 0, width: 1, min_weight: 0 },
        direction_import: { operator: 'sam', manifest: { provenance: 'paper weights' } },
      },
    });
    expect(fields(r)).toMatchObject({
      Direction: 'dir-7, version 2, fitted at layer 22',
      'Edited layers': '4 to 30',
      'Strength (alpha)': '1.5',
      Variant: 'norm preserving',
      'Imported by': 'sam',
      'Import source': 'paper weights',
    });
    expect(editSummary(r)).toContain('Ablate direction, 120 tensors changed. Direction: dir-7');
  });
  it('shows merge inputs with weights, facts, the pruned fraction and the Heretic trial', () => {
    expect(
      fields(
        revision('ties', {
          merge: {
            algorithm: { method: 'ties', density: 0.4 },
            inputs: [{ id: 'm2', sha256: SHA, weight: 0.6 }],
          },
        }),
        (id) => `Model ${id}`,
      ),
    ).toMatchObject({ Density: '0.4', 'Input 1': expect.stringContaining('Model m2, weight 0.6') });
    expect(
      fields(
        revision('rome', {
          locate_edit: {
            request: {
              layers: [6],
              steps: 16,
              facts: [{ subject: 'The Eiffel Tower', prompt: '{} is in', target: 'Rome' }],
            },
          },
        }),
      ),
    ).toMatchObject({ 'Edited layers': '6', 'Fact 1': 'The Eiffel Tower is in → Rome' });
    expect(
      fields(revision('prune', { pruning: { mode: 'mlp_neurons', basis_points: 1000, layer: 3 } })),
    ).toMatchObject({ Removes: 'MLP neurons', 'Fraction set to zero': '10%', Layer: '3' });
    expect(
      fields(
        revision('heretic', {
          heretic: {
            invocation: { profile: 'default', trials: 20 },
            selected_study_trial: 7,
            seed: 1,
          },
        }),
      ),
    ).toMatchObject({
      Profile: 'default',
      'Trial budget': '20',
      'Selected study trial': '7',
      Seed: '1',
    });
  });
});

describe('metricRows', () => {
  const report = {
    metrics: [
      { name: 'counterfact_target_rank', parent: 4, child: 2, better: 'lower' },
      { name: 'counterfact_locality_probability', parent: 0.95, child: 0.02, better: 'neither' },
      { name: 'perplexity', parent: 13.4, child: 9210, better: 'lower' },
    ],
  };
  it('puts broken limits first and says what a change means', () => {
    const rows = metricRows(
      bundle({
        measured_report: report,
        thresholds: { behavior: [{ metric: 'perplexity', max_increase: 5 }] },
      }),
    );
    expect(rows.map((r) => [r.name, r.meaning, r.broken, r.main])).toEqual([
      ['perplexity', 'Worse (lower is better)', true, true],
      ['counterfact_locality_probability', 'Changed', false, true],
      ['counterfact_target_rank', 'Better (lower is better)', false, false],
    ]);
  });
  it('is empty without a report', () => {
    expect(metricRows(bundle())).toEqual([]);
  });
});

describe('buildThresholds', () => {
  const row = (over: Partial<LimitForm> = {}): LimitForm => ({
    key: 'k',
    check: 'behavior',
    metric: 'perplexity',
    bound: 'max_increase',
    value: '5',
    ...over,
  });
  it('groups limits by check and metric', () => {
    expect(
      buildThresholds([
        row(),
        row({ bound: 'max', value: '20' }),
        row({ check: 'smoke', bound: 'max', value: '40' }),
      ]).value,
    ).toEqual({
      behavior: [{ metric: 'perplexity', max_increase: 5, max: 20 }],
      smoke: [{ metric: 'perplexity', max: 40 }],
    });
    expect(buildThresholds([])).toEqual({});
  });
  it('names the limit that is not complete', () => {
    expect(buildThresholds([row({ value: '' })]).error).toBe('Limit 1: enter a number.');
    expect(buildThresholds([row({ value: '-1' })]).error).toBe('Limit 1: enter 0 or more.');
    expect(buildThresholds([row(), row()]).error).toBe('Limit 2: this limit is in the list twice.');
  });
});

it('reads both sides of a registered marker report', () => {
  const side = (parent_rate: number, child_rate: number) => ({
    parent_rate,
    child_rate,
    parent_class_counts: { refuses: 9 },
    child_class_counts: { refuses: 1 },
    hits: [{}, {}],
  });
  expect(
    markerRows({
      name: 'set-a',
      partition: 'final_gate',
      positive: side(0.9, 0.1),
      negative: side(0, 0),
    }),
  ).toEqual({
    name: 'set-a',
    partition: 'final gate',
    rows: [
      { side: 'Positive prompts', parent: 0.9, child: 0.1, prompts: 2, classes: 'refuses 9 → 1' },
      { side: 'Negative prompts', parent: 0, child: 0, prompts: 2, classes: 'refuses 9 → 1' },
    ],
  });
  expect(markerRows(null)).toBeNull();
});

describe('rotate_neurons', () => {
  it('names the parents that the controller refuses', () => {
    const block = (r: ScratchRevision) => rotationBlock(r);
    expect(block(revision('copy'))).toBeNull();
    expect(
      block(revision('copy', { indexed_hf: { editor: 'e' } }, { kind: 'scratch_indexed_hf' })),
    ).toBeNull();
    expect(block(revision('copy', {}, { kind: 'scratch_hgn' }))).toContain('HGN');
    expect(block(revision('compile_program', { compiled_program: {} }))).toContain(
      'compiled program',
    );
    expect(block(revision('copy', { indexed_hf: {} }, { kind: 'scratch_indexed_hf' }))).toContain(
      'Heretic',
    );
    expect(
      block(
        revision(
          'copy',
          { indexed_hf: { editor: 'e' } },
          { kind: 'scratch_indexed_hf', state: 'publish_requested' },
        ),
      ),
    ).toContain('scratch');
  });
  it('shows the list and its digests', () => {
    const r = revision('rotate_neurons', {
      rotation: {
        list_id: 'l1',
        list_sha256: 'c',
        source_sha256: 'd',
        name: 'list',
        layout: 'qwen4_moe_fused',
        pairs: 3,
      },
    });
    expect(Object.fromEntries(editFields(r).map((f) => [f.label, f.value]))).toMatchObject({
      'Rotation list': 'list',
      'Column pairs': '3',
      Layout: 'Qwen4 MoE experts',
      'List SHA-256': 'c',
      'File SHA-256': 'd',
    });
    expect(editSummary(r)).toContain('Rotate neurons, 120 tensors changed. Rotation list: list');
  });
});
