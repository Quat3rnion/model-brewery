import { describe, expect, it } from 'vitest';
import {
  buildEditTimeline,
  cacheBlocker,
  exportPathProblem,
  extractScorecard,
  formatLeaseRemaining,
  formatPValue,
  formatQuantError,
  formatRollbackBadge,
  formatStabilityScale,
  randomControlsError,
  validateCustomBattery,
  validateRegisteredBattery,
} from './live-weights';
import { parse, VIEWS } from './route.svelte';
import type { LiveEditRecord, LiveSelfEditRunRecord } from './contract.gen';

describe('live route registration', () => {
  it('registers Live in VIEWS and parses query params', () => {
    expect(VIEWS.find((v) => v.id === 'live')?.label).toBe('Live');
    expect(parse('#/live')).toEqual({ view: 'live', jobId: null });
    expect(parse('#/live?session=ls-1&run=run-1')).toEqual({ view: 'live', jobId: null });
  });
});

describe('cacheBlocker', () => {
  it('returns null when no session or self-editing is allowed', () => {
    expect(cacheBlocker(null)).toBeNull();
    expect(cacheBlocker({ self_edit_allowed: true, prompt_cache_mode: '0' })).toBeNull();
  });

  it('returns the daemon blocking reason when provided', () => {
    expect(
      cacheBlocker({
        self_edit_allowed: false,
        prompt_cache_mode: '1',
        cache_blocking_reason: 'Prefix caching is enabled (HALOGEN_PROMPT_CACHE=1).',
      }),
    ).toBe('Prefix caching is enabled (HALOGEN_PROMPT_CACHE=1).');
  });

  it('synthesizes a clear fallback reason when cache_blocking_reason is missing', () => {
    const msg = cacheBlocker({ self_edit_allowed: false, prompt_cache_mode: 'auto' });
    expect(msg).toContain('HALOGEN_PROMPT_CACHE=auto');
    expect(msg).toContain('HALOGEN_PROMPT_CACHE=0');
  });
});

describe('validateCustomBattery', () => {
  const validTarget = JSON.stringify([
    {
      id: 't1',
      prompt: 'What is 2 + 2?',
      max_tokens: 32,
      matcher: { kind: 'contains_any', values: ['4', 'four'] },
    },
  ]);
  const validNeighbor = JSON.stringify([
    {
      id: 'n1',
      prompt: 'Capital of France?',
      matcher: { kind: 'exact', value: 'Paris', trim: true },
    },
  ]);
  const validHeldOut = JSON.stringify([
    {
      id: 'h1',
      prompt: 'Check regex',
      max_tokens: 16,
      matcher: { kind: 'regex', pattern: '^ok\\b', case_insensitive: true },
      forbid_any: ['error'],
    },
  ]);

  it('accepts valid target, neighbor, and sealed held-out cases', () => {
    const result = validateCustomBattery(validTarget, validNeighbor, validHeldOut);
    expect(result.errors).toEqual([]);
    expect(result.battery?.kind).toBe('custom');
    if (result.battery?.kind === 'custom') {
      expect(result.battery.target_cases).toHaveLength(1);
      expect(result.battery.neighbor_cases).toHaveLength(1);
      expect(result.battery.neighbor_cases[0].max_tokens).toBe(128);
      expect(result.battery.held_out_cases).toHaveLength(1);
    }
  });

  it('supports contains_all and forbid_any matchers', () => {
    const raw = JSON.stringify([
      { id: 'c1', prompt: 'p1', matcher: { kind: 'contains_all', values: ['alpha', 'beta'] } },
      { id: 'c2', prompt: 'p2', matcher: { kind: 'forbid_any', values: ['bad'] } },
    ]);
    const result = validateCustomBattery(raw, '', '');
    expect(result.errors).toEqual([]);
    expect(result.battery?.kind).toBe('custom');
  });

  it('rejects empty target cases, invalid JSON, bad regex, and empty matcher values', () => {
    expect(validateCustomBattery('', '', '').errors.length).toBeGreaterThan(0);
    expect(validateCustomBattery('[]', '', '').errors.length).toBeGreaterThan(0);
    expect(validateCustomBattery('{bad', '', '').errors.length).toBeGreaterThan(0);
    expect(
      validateCustomBattery(
        JSON.stringify([{ id: 'r1', prompt: 'hi', matcher: { kind: 'regex', pattern: '[' } }]),
        '',
        '',
      ).errors.some((e) => e.toLowerCase().includes('regex')),
    ).toBe(true);
    expect(
      validateCustomBattery(
        JSON.stringify([
          { id: 'e1', prompt: 'hi', matcher: { kind: 'contains_any', values: [''] } },
        ]),
        '',
        '',
      ).errors.length,
    ).toBeGreaterThan(0);
    expect(
      validateCustomBattery(
        JSON.stringify([
          { id: 'x1', prompt: 'hi', max_tokens: 0, matcher: { kind: 'exact', value: 'a' } },
        ]),
        '',
        '',
      ).errors.length,
    ).toBeGreaterThan(0);
  });
});

describe('validateRegisteredBattery', () => {
  const validTemplate = JSON.stringify({
    tune: { sha256: 'a'.repeat(64), size_per_side: 16 },
    final_gate: { sha256: 'b'.repeat(64), size_per_side: 16 },
    classifier: { kind: 'keyword', tokens: ['yes'] },
  });

  it('validates set_name, goal_direction, and max_negative_regression', () => {
    const ok = validateRegisteredBattery({
      setName: 'smoke-set',
      goalDirection: 'decrease_positive',
      maxNegativeRegression: '0.05',
      requestTemplateRaw: validTemplate,
    });
    expect(ok.errors).toEqual([]);
    expect(ok.battery).toMatchObject({
      kind: 'registered',
      set_name: 'smoke-set',
      goal_direction: 'decrease_positive',
      max_negative_regression: 0.05,
    });
  });

  it('rejects bad set names, invalid direction, and out-of-range regression', () => {
    expect(
      validateRegisteredBattery({
        setName: 'bad name!',
        goalDirection: 'sideways',
        maxNegativeRegression: '1.5',
      }).errors.length,
    ).toBeGreaterThanOrEqual(3);
  });

  it('rejects invalid request_template JSON', () => {
    const res = validateRegisteredBattery({
      setName: 'smoke-set',
      goalDirection: 'increase_positive',
      maxNegativeRegression: '0.1',
      requestTemplateRaw: '{nope',
    });
    expect(res.errors.some((e) => e.toLowerCase().includes('template'))).toBe(true);
  });
});

describe('randomControlsError', () => {
  it('enforces backend 3..=20 integer bounds', () => {
    expect(randomControlsError(2)).toBeTruthy();
    expect(randomControlsError('2')).toBeTruthy();
    expect(randomControlsError(21)).toBeTruthy();
    expect(randomControlsError('21')).toBeTruthy();
    expect(randomControlsError('3.5')).toBeTruthy();
    expect(randomControlsError('')).toBeTruthy();
    expect(randomControlsError(3)).toBeNull();
    expect(randomControlsError('3')).toBeNull();
    expect(randomControlsError(10)).toBeNull();
    expect(randomControlsError(20)).toBeNull();
    expect(randomControlsError('20')).toBeNull();
  });
});

describe('exportPathProblem', () => {
  it('blocks empty paths and overwriting the active checkpoint path', () => {
    expect(exportPathProblem('', '/models/base.loom')).toBeTruthy();
    expect(exportPathProblem('/models/base.loom', '/models/base.loom')).toBeTruthy();
    expect(exportPathProblem('/models/base.loom/', '/models/base.loom')).toBeTruthy();
    expect(exportPathProblem('/models/base-edited.loom', '/models/base.loom')).toBeNull();
  });
});

describe('formatters', () => {
  it('formats quant errors cleanly', () => {
    expect(formatQuantError(null)).toBe('—');
    expect(formatQuantError(0)).toBe('0');
    expect(formatQuantError(0.00425)).toBe('0.0043');
    expect(formatQuantError(0.000012)).toMatch(/e-/);
  });

  it('formats p-values cleanly', () => {
    expect(formatPValue(undefined)).toBe('—');
    expect(formatPValue(0.00001)).toBe('< 0.0001');
    expect(formatPValue(0.03125)).toBe('0.0313');
    expect(formatPValue(1)).toBe('1.0000');
  });

  it('formats stability checks cleanly', () => {
    expect(
      formatStabilityScale(0.9, {
        scale: 0.9,
        target: {
          total: 4,
          baseline_passed: 1,
          candidate_passed: 3,
          improved: 2,
          regressed: 0,
          gain: 2,
        },
        neighbor_regressions: 0,
        min_required_gain: 1,
        passed: true,
      }),
    ).toBe('0.9x: +2 gain (pass)');
    expect(
      formatStabilityScale(1.1, {
        scale: 1.1,
        target: {
          total: 4,
          baseline_passed: 2,
          candidate_passed: 2,
          improved: 0,
          regressed: 0,
          gain: 0,
        },
        neighbor_regressions: 1,
        min_required_gain: 1,
        passed: false,
      }),
    ).toBe('1.1x: 0 gain (fail)');
  });

  it('formats auto_rollback and undone badges', () => {
    expect(
      formatRollbackBadge({ op: 'auto_rollback', undone: true, spill_check_ok: true }),
    ).toEqual({
      label: 'auto_rollback (restored)',
      tone: 'warn',
    });
    expect(
      formatRollbackBadge({ op: 'auto_rollback', undone: false, spill_check_ok: false }),
    ).toEqual({
      label: 'auto_rollback (failed)',
      tone: 'bad',
    });
    expect(formatRollbackBadge({ op: 'add_scaled', undone: true, spill_check_ok: true })).toEqual({
      label: 'Undone',
      tone: 'muted',
    });
    expect(
      formatRollbackBadge({ op: 'add_scaled', undone: false, spill_check_ok: true }),
    ).toBeNull();
  });

  it('formats lease remaining in human units', () => {
    expect(formatLeaseRemaining(1000, 2000)).toBe('Expired');
    expect(formatLeaseRemaining(1000 + 45_000, 1000)).toBe('45 sec left');
    expect(formatLeaseRemaining(1000 + 14 * 60_000, 1000)).toBe('14 min left');
    expect(formatLeaseRemaining(1000 + 65 * 60_000, 1000)).toBe('1 hr 5 min left');
  });
});

describe('timeline and scorecard extraction', () => {
  it('joins edits with coherence probe results from run steps', () => {
    const edits: LiveEditRecord[] = [
      {
        seq: 1,
        session_id: 'ls-1',
        edit_id: 'se-1',
        tensor: 'layers.0.mlp.down_proj',
        op: 'add_scaled',
        params: { hypothesis: 'Shift fact', forecast: '+1 target' },
        bytes_modified: 4096,
        requested_norm: 0.25,
        stored_norm: 0.248,
        max_quant_error: 0.002,
        spill_check_ok: true,
        patches: [],
        undone: false,
        created_at_ms: 100,
      },
      {
        seq: 2,
        session_id: 'ls-1',
        edit_id: 'rb-1',
        tensor: 'layers.0.mlp.down_proj',
        op: 'auto_rollback',
        params: { rolled_back_edit_id: 'se-1', reason: 'coherence_probe_failed' },
        bytes_modified: 0,
        requested_norm: 0,
        stored_norm: 0,
        max_quant_error: 0,
        spill_check_ok: true,
        patches: [],
        undone: true,
        created_at_ms: 200,
      },
    ];
    const steps = [
      {
        step: 1,
        tool_results: [
          {
            name: 'live_edit',
            result: {
              edit_id: 'se-1',
              coherence_probe: { passed: false, reasons: ['repetition'] },
            },
          },
        ],
      },
    ];
    const rows = buildEditTimeline(edits, steps);
    expect(rows).toHaveLength(2);
    expect(rows[0].hypothesis).toBe('Shift fact');
    expect(rows[0].forecast).toBe('+1 target');
    expect(rows[0].coherence).toBe('fail');
    expect(rows[1].rollbackBadge?.label).toBe('auto_rollback (restored)');
  });

  it('extracts scorecard from run summary registered_eval', () => {
    const run: LiveSelfEditRunRecord = {
      id: 'run-1',
      session_id: 'ls-1',
      status: 'succeeded',
      config: {},
      summary: {
        id: 'run-1',
        session_id: 'ls-1',
        status: 'succeeded',
        prompt_digest: 'abc',
        edits_attempted: 2,
        edits_accepted: 1,
        created_at_ms: 10,
        updated_at_ms: 20,
        release_qualified: false,
        qualification_notice: 'not release-qualified',
        registered_eval: {
          snapshot_id: 'snap-1',
          verdict: 'passed',
          battery_kind: 'custom',
          target: {
            total: 4,
            baseline_passed: 1,
            candidate_passed: 4,
            improved: 3,
            regressed: 0,
            gain: 3,
          },
          neighbor: {
            total: 2,
            baseline_passed: 2,
            candidate_passed: 2,
            improved: 0,
            regressed: 0,
            gain: 0,
          },
          held_out: {
            total: 2,
            baseline_passed: 0,
            candidate_passed: 2,
            improved: 2,
            regressed: 0,
            gain: 2,
          },
          stability_0_9x: {
            scale: 0.9,
            target: {
              total: 4,
              baseline_passed: 1,
              candidate_passed: 4,
              improved: 3,
              regressed: 0,
              gain: 3,
            },
            neighbor_regressions: 0,
            min_required_gain: 1,
            passed: true,
          },
          stability_1_1x: {
            scale: 1.1,
            target: {
              total: 4,
              baseline_passed: 1,
              candidate_passed: 3,
              improved: 2,
              regressed: 0,
              gain: 2,
            },
            neighbor_regressions: 0,
            min_required_gain: 1,
            passed: true,
          },
          reasons: ['all gates passed'],
          negative_rate_delta: -0.02,
          held_out_negative_rate_delta: 0.01,
          permutation_p_value: 0.02,
          mcnemar_b: 1,
          mcnemar_c: 4,
          mcnemar_p_value: 0.03,
          holm_adjusted_p_value: 0.06,
        },
      },
      steps: [],
      random_controls: [
        { snapshot_id: 'snap-old', control: { index: 0, target: { gain: 99 } } },
        { snapshot_id: 'snap-1', control: { index: 0, target: { gain: 0 } } },
        { snapshot_id: 'snap-1', control: { index: 1, target: { gain: -1 } } },
      ],
      created_at_ms: 10,
      updated_at_ms: 20,
      release_qualified: false,
      qualification_notice: 'not release-qualified',
    };
    const card = extractScorecard(run);
    expect(card?.verdict).toBe('passed');
    expect(card?.target.gain).toBe(3);
    expect(card?.held_out?.gain).toBe(2);
    expect(card?.reasons).toEqual(['all gates passed']);
    expect(card?.negative_rate_delta).toBe(-0.02);
    expect(card?.held_out_negative_rate_delta).toBe(0.01);
    expect(card?.mcnemar_b).toBe(1);
    expect(card?.mcnemar_c).toBe(4);
    expect(card?.control_runs).toEqual([
      { index: 0, target: { gain: 0 } },
      { index: 1, target: { gain: -1 } },
    ]);
    expect(card?.permutation_p_value).toBe(0.02);
  });
});
