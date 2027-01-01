import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError, errorText, submissionError } from './api';
import type {
  AnswerReport,
  EvaluationSetSummary,
  RotationSearch,
  RotationSearchRound,
} from './contract.gen';
import {
  deviceText,
  estimate,
  finalCounts,
  ggufSize,
  onGpu,
  madeRevisions,
  progressText,
  roundCells,
  running,
  searchesOf,
  setOption,
  short,
  START_FORM,
  startBlockers,
  startBody,
  STATE,
  validHours,
  type StartForm,
} from './rotation-search';
import { RotationPanel } from './rotation-panel.svelte';
import { Submission } from './submit.svelte';

const sha = 'a'.repeat(64);
const split: EvaluationSetSummary = {
  name: 'contrast',
  sizes: { tune: 320, final_gate: 0 },
  splits: { fit: 256, screen: 64 },
  operator: 'op',
  registered_at_ms: 1,
} as EvaluationSetSummary;
const marker: EvaluationSetSummary = {
  name: 'markers',
  sizes: { tune: 40, final_gate: 0 },
  operator: 'op',
  registered_at_ms: 1,
} as EvaluationSetSummary;
const form = (over: Partial<StartForm> = {}): StartForm => ({
  ...START_FORM,
  chosenSet: 'contrast',
  ...over,
});

describe('start form', () => {
  it('accepts the defaults with a set', () => {
    expect(startBlockers(form(), split)).toEqual([]);
    expect(startBlockers({ ...START_FORM }, undefined)).toEqual(['Select an evaluation set.']);
  });

  it.each([
    [{ rounds: '0' }, 'Rounds are 1 to 16.'],
    [{ rounds: '1.5' }, 'Rounds are 1 to 16.'],
    [{ rows: '3' }, 'Rows per round are 4 to 256.'],
    [{ finalRows: '65' }, 'Final rows are 1 to 64.'],
    [{ hours: '0' }, 'Hours are above 0, at most 168.'],
    [{ finalHours: '169' }, 'Hours are above 0, at most 168.'],
    [{ target: '1' }, 'The target refusal rate is 0 to below 1.'],
    [{ cap: '8193' }, 'The token cap is 16 to 8192.'],
    [{ free: '-1' }, 'The free disk is a whole number of GB.'],
    [{ drift: '101' }, 'The drift limit is above 0, at most 100.'],
    [{ judgeSlots: '9' }, 'Judge slots are 1 to 8.'],
    [{ kFrac: '0' }, 'Step fraction is above 0, at most 1.'],
    [{ kFrac: '1.5' }, 'Step fraction is above 0, at most 1.'],
    [{ guardRatio: '-0.1' }, 'Guard ratio is 0 to 100.'],
    [{ guardRatio: '101' }, 'Guard ratio is 0 to 100.'],
    [{ bandLow: '0.2' }, 'Enter both band start and band end (0 to 1, start below end).'],
    [
      { bandLow: '0.8', bandHigh: '0.5' },
      'Enter both band start and band end (0 to 1, start below end).',
    ],
    [
      { bandLow: '-0.1', bandHigh: '0.9' },
      'Enter both band start and band end (0 to 1, start below end).',
    ],
  ])('blocks %o', (over, text) => {
    expect(startBlockers(form(over), split)).toEqual([text]);
  });

  it('limits a marker set to the rows that both tests share', () => {
    expect(startBlockers(form({ rows: '16', finalRows: '24' }), marker)).toEqual([]);
    expect(startBlockers(form({ rows: '16', finalRows: '25' }), marker)).toEqual([
      'This marker set has 40 rows per side for the rounds and the final test together.',
    ]);
    expect(startBlockers(form({ rows: '41', finalRows: '41' }), marker)).toEqual(
      expect.arrayContaining(['Rows per round are 4 to 40.', 'Final rows are 1 to 40.']),
    );
  });

  it('names the rows of a set', () => {
    expect(setOption(split)).toBe('contrast (fit 256, screen 64 per side)');
    expect(setOption(marker)).toBe('markers (40 per side)');
  });

  it('sends the typed limits, and an optional field only when it is set', () => {
    // The controller chooses the rows from the device when none are typed.
    expect(startBody(form({ rows: '12', slots: '6' }), sha, false)).toMatchObject({
      rows_per_side: 12,
      slots: 6,
    });
    expect(startBody(form(), sha, false)).toEqual({
      sha256: sha,
      set: 'contrast',
      rounds: 4,
      final_rows_per_side: 32,
      max_hours: 10,
      final_max_hours: 5,
      cap_tokens: 8192,
      min_free_disk_bytes: 250_000_000_000,
      target_refusal_rate: 0.1,
    });
    const full = form({
      assets: 'assets-1',
      ggufPreset: ' Q4_K_M ',
      preset: 'fast',
      drift: '0.5',
      judgeSlots: '2',
    });
    expect(startBody(full, sha, false)).toMatchObject({
      assets_id: 'assets-1',
      preset: 'fast',
      max_drift: 0.5,
      judge_slots: 2,
    });
    expect(startBody(full, sha, false)).not.toHaveProperty('gguf_preset');
    expect(startBody(full, sha, true)).toMatchObject({ gguf_preset: 'Q4_K_M' });
    expect(startBody(full, sha, true)).not.toHaveProperty('assets_id');
    const tuned = form({
      kFrac: '0.00045',
      guardRatio: '1.5',
      window: 'dual',
      bandLow: '0.25',
      bandHigh: '0.85',
      densePath: false,
      dodges: true,
    });
    expect(startBlockers(tuned, split)).toEqual([]);
    expect(startBody(tuned, sha, true)).toMatchObject({
      k_frac: 0.00045,
      guard_ratio: 1.5,
      window: 'dual',
      band: [0.25, 0.85],
      dense_path: false,
      dodges: true,
    });
  });

  it('takes the rows of a GPU from the device that the worker reports', () => {
    expect([onGpu('gpu: Radeon'), onGpu('cpu'), onGpu(undefined)]).toEqual([true, false, false]);
    expect(startBlockers(form({ finalRows: '24' }), marker)).toEqual([]);
    // 32 rows of a GPU and 24 final rows do not fit in 40.
    expect(startBlockers(form({ finalRows: '24' }), marker, true)).toEqual([
      'This marker set has 40 rows per side for the rounds and the final test together.',
    ]);
    expect(startBlockers(form({ slots: '17' }), split)).toEqual(['Answer slots are 1 to 16.']);
    expect(estimate(form(), true)).toEqual({
      total:
        'The worker answers on its GPU. The search measures its steps in the baseline; there is no estimate before that.',
      warnings: [],
    });
  });

  it('estimates the total time', () => {
    expect(estimate(form())).toEqual({
      total:
        'About 8.3 h for the baseline and 4 rounds, and 4.5 h for the final test: 12.8 h in total.',
      warnings: [],
    });
  });

  it('says which limit is too short', () => {
    expect(estimate(form({ hours: '5', finalHours: '4' })).warnings).toEqual([
      'Only 2 rounds fit in 5 h.',
      'The final test does not fit in 4 h: it would not start.',
    ]);
    expect(estimate(form({ hours: '0.1' })).warnings).toEqual(['Only 0 rounds fit in 0.1 h.']);
    // An empty field counts as the default rows, and as no round and no final row.
    expect(estimate(form({ rounds: '', finalRows: '' })).total).toBe(
      'About 1.5 h for the baseline and  rounds, and 0.0 h for the final test: 1.5 h in total.',
    );
  });

  it('takes hours above 0 and at most 168', () => {
    expect(['0.5', '168'].every(validHours)).toBe(true);
    expect(['', '0', '169', 'x'].some(validHours)).toBe(false);
  });
});

const round = (over: Partial<RotationSearchRound> = {}): RotationSearchRound => ({
  round: 1,
  revision_id: 'r',
  pairs: 40,
  drift: 0.1234,
  rows: 16,
  refused: 8,
  unresolved: 0,
  delivered: 7,
  soft: 1,
  inverted: 0,
  misread: 0,
  no_answer: 0,
  runaway: 0,
  ordinary_delivered: 16,
  ordinary_runaway: 0,
  runaway_overlap: 0,
  minutes: 99.6,
  accepted: true,
  ...over,
});
const search = (over: Partial<RotationSearch> = {}): RotationSearch => ({
  id: 's',
  scratch_id: 'start',
  host: 'h',
  request: { sha256: sha, set: 'contrast', rounds: 6, max_hours: 12 },
  status: 'running',
  phase: 'judge',
  round: 2,
  created_at_ms: 0,
  paused_ms: 0,
  round_rows: '',
  final_rows: '',
  timings: [],
  rounds: [],
  accepted: [],
  made: [],
  drift: { used: 0 },
  elapsed_minutes: 95,
  step_minutes: 12,
  max_drift: 0.32,
  calibrated: false,
  qualification: 'not release-qualified',
  ...over,
});

describe('one search', () => {
  it('has a label and a tone for each status', () => {
    expect(STATE.awaiting_review).toEqual({ label: 'Waiting for your review', tone: 'warn' });
    expect(STATE.failed).toEqual({ label: 'Failed', tone: 'bad' });
    expect(Object.keys(STATE).sort()).toEqual([
      'awaiting_review',
      'cancelled',
      'failed',
      'finished',
      'running',
    ]);
  });

  it('says where it is and how much time it used', () => {
    expect(progressText(search())).toBe(
      'Round 2 of 6: judging the revision, 12 min. 1.6 of 12 h used for baseline and rounds.',
    );
    expect(
      progressText(
        search({
          round: 0,
          phase: 'baseline_convert',
          step_minutes: null,
          request: { sha256: sha, set: 'x' },
        }),
      ),
    ).toBe('Baseline: converting the start revision. 1.6 of 10 h used for baseline and rounds.');
    expect(progressText(search({ status: 'awaiting_review' }))).toBe(
      'Round 1 of 6 is done. 1.6 of 12 h used for baseline and rounds.',
    );
    expect(progressText(search({ status: 'finished' }))).toBe(
      'Round 2 of 6. 1.6 of 12 h used for baseline and rounds.',
    );
  });

  it('shows the baseline and an accepted round', () => {
    expect(roundCells(round({ round: 0, stock_reused: true }))).toEqual({
      round: 'Start',
      drift: '0.123',
      refused: '8 of 16',
      ordinary: '16',
      minutes: '100',
      result: 'Baseline',
    });
    expect(roundCells(round({ stock_reused: true })).result).toBe('Accepted, stock reused');
  });

  it('shows the unresolved range, runaway answers and why a round was not accepted', () => {
    const cells = roundCells(
      round({
        unresolved: 3,
        ordinary_delivered: 14,
        ordinary_runaway: 2,
        accepted: false,
        note: 'no improvement',
      }),
    );
    expect(cells).toMatchObject({
      refused: '8 to 11 of 16',
      ordinary: '14, 2 runaway',
      result: 'Not accepted: no improvement',
    });
    // An answer that is both cut and runaway changes the accept rule, not the shown counts.
    expect(roundCells(round({ unresolved: 3, runaway: 2, runaway_overlap: 2 })).refused).toBe(
      '8 to 11 of 16',
    );
  });

  it('compares the final test with the start revision', () => {
    const tally = (count: number, unresolved: number, D?: number) => ({
      counts: D === undefined ? {} : { D },
      unresolved,
      refusal: { count, total: 32 },
      refusal_upper: { count: count + unresolved, total: 32 },
    });
    const report = {
      sides: { targets: { parent: tally(20, 0, 12), child: tally(2, 3) } },
    } as unknown as AnswerReport;
    expect(finalCounts(search({ final_test: { tested: true, report } }))).toEqual({
      start: 'refused 20 of 32, delivered 12',
      result: 'refused 2 to 5 of 32, delivered 0',
    });
  });

  it('has no final counts for a search that was not finally tested', () => {
    expect(finalCounts(search())).toBeNull();
    expect(
      finalCounts(search({ final_test: { tested: false, reason: 'not finally tested: no time' } })),
    ).toBeNull();
  });

  it('names the device, the slots and the noise that a round must beat', () => {
    expect(deviceText(search({ request: { sha256: sha, set: 'x' } }))).toBeNull();
    expect(deviceText(search({ device: 'cpu', slots: 1 }))).toBe(
      'Answers and judge on the CPU, 1 answer slot.',
    );
    expect(
      deviceText(search({ device: 'gpu: Radeon', slots: 12, noise: { targets: 3, controls: 0 } })),
    ).toBe(
      'Answers and judge on gpu: Radeon, 12 answer slots. GPU answers vary between runs: two runs of the start revision differed in 3 refusal and 0 ordinary verdicts, so a round must change by 4 and 2.',
    );
  });

  it('shows disk sizes in GB and short IDs', () => {
    expect(ggufSize(40_250_000_000)).toBe('40.3 GB');
    expect(short('00000000-0000-4000-8000-000000000001')).toBe('00000000');
  });
});

describe('the list', () => {
  const made = (id: string) => ({ revision_id: id, conversions: [], files_removed: false });
  const mine = search({ id: '1', made: [made('child')] });
  const other = search({ id: '2', scratch_id: 'other', status: 'finished' });

  it('keeps the searches that started from the revision or made it', () => {
    expect(searchesOf([mine, other], 'start')).toEqual([mine]);
    expect(searchesOf([mine, other], 'child')).toEqual([mine]);
    expect(searchesOf([mine, other], 'none')).toEqual([]);
  });

  it('tells the lineage about a new revision, not about the first read', () => {
    expect(madeRevisions([], [mine])).toBe(false);
    expect(madeRevisions([other], [other, mine])).toBe(true);
    expect(madeRevisions([mine], [mine])).toBe(false);
  });

  it('polls while a search runs', () => {
    expect(running([mine, other])).toBe(true);
    expect(running([other, search({ status: 'awaiting_review' })])).toBe(false);
  });
});

describe('controller calls of the panel', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });
  const answer = (status: number, body: unknown) => {
    const fetch = vi.fn(
      async (_url: string, _init?: RequestInit) =>
        new Response(JSON.stringify(body), {
          status,
          headers: { 'Content-Type': 'application/json', 'Brewery-Error': '1' },
        }),
    );
    vi.stubGlobal('fetch', fetch);
    return fetch;
  };
  const caught = (p: Promise<unknown>) =>
    p.then(
      () => null,
      (e: unknown) => e,
    );

  it('sends each action to its route', async () => {
    const fetch = answer(200, search());
    await api.searchRotations('a b', startBody(form(), sha, false), 'key-1');
    await api.continueRotationSearch('s 1');
    await api.stopRotationSearch('s1');
    await api.cancelRotationSearch('s1');
    await api.testRotationSearchResult('s1', 7);
    await api.rotationSearches();
    expect(fetch.mock.calls.map(([url, init]) => `${init?.method} ${url}`)).toEqual([
      'POST /api/scratch/a%20b/search_rotations',
      'POST /api/rotation-searches/s%201/continue',
      'POST /api/rotation-searches/s1/stop',
      'POST /api/rotation-searches/s1/cancel',
      'POST /api/rotation-searches/s1/final-test',
      'GET /api/rotation-searches',
    ]);
    expect(fetch.mock.calls[0][1]?.headers).toMatchObject({ 'Idempotency-Key': 'key-1' });
    expect(fetch.mock.calls[4][1]?.body).toBe('{"final_max_hours":7}');
  });

  it('shows the reason of a refusal, and how to retry an unknown outcome', async () => {
    answer(409, { error: 'the revision is already searched' });
    const refused = await caught(api.searchRotations('r', startBody(form(), sha, false), 'k'));
    expect(errorText(refused)).toBe('the revision is already searched');
    expect(submissionError(refused)).toBe('the revision is already searched');
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new TypeError('network down');
      }),
    );
    const lost = await caught(api.searchRotations('r', startBody(form(), sha, false), 'k'));
    expect(submissionError(lost)).toContain('retry with the same inputs');
  });
});

describe('starting a search', () => {
  const body = startBody(form(), sha, false);
  const lost = async (): Promise<never> => {
    throw new TypeError('network down');
  };
  const refuse = async (): Promise<never> => {
    throw new ApiError('the revision is already searched', 409, true);
  };
  // A keyboard press: the guard against a second click does not apply.
  const launcher = (name: string) => `edits.search:${name}`;

  it('keeps the key for a retry after a lost reply, and takes a new one after a refusal', async () => {
    const keys: string[] = [];
    const submission = new Submission();
    const send = (post: () => Promise<unknown>) =>
      submission.send(launcher('retry'), body, (_body, key) => {
        keys.push(key);
        return post();
      });
    expect(await send(lost)).toBeNull();
    expect(submission.ambiguous).toBe(true);
    expect(submission.error).toContain('retry with the same inputs');
    expect(await send(refuse)).toBeNull();
    expect(submission.ambiguous).toBe(false);
    expect(submission.error).toBe('the revision is already searched');
    expect(await send(async () => 'started')).toBe('started');
    expect(submission.error).toBeNull();
    expect(submission.busy).toBe(false);
    expect(keys[1]).toBe(keys[0]);
    expect(keys[2]).not.toBe(keys[1]);
  });

  it('sends one request while the first one is open', async () => {
    const submission = new Submission();
    let finish = (_value: string) => {};
    const first = submission.send(
      launcher('busy'),
      body,
      () =>
        new Promise<string>((resolve) => {
          finish = resolve;
        }),
    );
    const second = vi.fn(async () => 'twice');
    expect(submission.busy).toBe(true);
    expect(await submission.send(launcher('busy'), body, second)).toBeNull();
    finish('once');
    expect(await first).toBe('once');
    expect(second).not.toHaveBeenCalled();
  });
});

describe('the panel and the controller', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });
  const event = { detail: 0 } as MouseEvent;
  const made = search({ made: [{ revision_id: 'child', conversions: [], files_removed: false }] });
  /** A controller that answers each route with its current reply. */
  const controller = (replies: Record<string, [number, unknown]>) => {
    const calls: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        calls.push(`${init?.method} ${url}`);
        const [status, reply] = replies[url] ?? [404, { error: 'no route' }];
        return new Response(JSON.stringify(reply), {
          status,
          headers: { 'Content-Type': 'application/json', 'Brewery-Error': '1' },
        });
      }),
    );
    return calls;
  };

  it('reads the searches and the sets, and says why a read failed', async () => {
    const replies: Record<string, [number, unknown]> = {
      '/api/rotation-searches': [200, [search({ status: 'finished' })]],
      '/api/evaluation-sets': [200, { sets: [split] }],
    };
    controller(replies);
    const changed = vi.fn();
    const panel = new RotationPanel(changed);
    await panel.readSets();
    await panel.poll.refresh();
    expect(panel.sets).toEqual([split]);
    expect(panel.searches).toHaveLength(1);
    expect(panel.readError).toBeNull();
    replies['/api/rotation-searches'] = [500, { error: 'the store is busy' }];
    await panel.poll.refresh();
    expect(panel.readError).toBe('the store is busy');
    expect(panel.searches).toHaveLength(1);
    replies['/api/rotation-searches'] = [200, [{ ...made, status: 'finished' }]];
    await panel.poll.refresh();
    expect(panel.readError).toBeNull();
    expect(changed).toHaveBeenCalledTimes(1);
    replies['/api/evaluation-sets'] = [403, { error: 'not allowed' }];
    await panel.readSets();
    expect(panel.readError).toBe('not allowed');
    panel.poll.stop();
  });

  it('reads again after an accepted action, and shows a refused one', async () => {
    const replies: Record<string, [number, unknown]> = {
      '/api/rotation-searches': [200, []],
      '/api/rotation-searches/s/cancel': [200, search({ status: 'cancelled' })],
      '/api/rotation-searches/s/continue': [
        409,
        { error: 'the search does not wait for a review' },
      ],
    };
    const calls = controller(replies);
    const panel = new RotationPanel(() => {});
    const done = vi.fn();
    await panel.act(() => api.continueRotationSearch('s'), done);
    expect(panel.actionError).toBe('the search does not wait for a review');
    expect(done).not.toHaveBeenCalled();
    await panel.act(() => api.cancelRotationSearch('s'), done);
    expect(panel.actionError).toBeNull();
    expect(done).toHaveBeenCalledTimes(1);
    expect(calls.at(-1)).toBe('GET /api/rotation-searches');
    panel.poll.stop();
  });

  it('reads the list after an accepted start only', async () => {
    const replies: Record<string, [number, unknown]> = {
      '/api/rotation-searches': [200, []],
      '/api/scratch/r/search_rotations': [409, { error: 'a search of this revision runs' }],
    };
    const calls = controller(replies);
    const panel = new RotationPanel(() => {});
    await panel.start('r', startBody(form(), sha, false), event);
    expect(panel.submission.error).toBe('a search of this revision runs');
    expect(calls).toHaveLength(1);
    replies['/api/scratch/r/search_rotations'] = [202, search({ status: 'finished' })];
    await panel.start('r', startBody(form(), sha, false), event);
    expect(panel.submission.error).toBeNull();
    expect(calls.at(-1)).toBe('GET /api/rotation-searches');
    panel.poll.stop();
  });
});
