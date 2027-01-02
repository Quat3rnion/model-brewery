import { test, expect } from './fixtures.mjs';
import { detail, job, scenario } from './mock/scenarios.mjs';

const SHA = 'a'.repeat(64);
const summary = ({ result, events, prompt_text, ...rest }) => rest;

/** A live-like snapshot: each poll changes the job named `ticking` and rewrites every job object. */
function liveState(controller, jobs, extra = {}) {
  const data = { ...scenario('live-shaped'), ...extra };
  let polls = 0;
  controller.respond('GET', '/api/state', () => {
    polls += 1;
    return {
      json: {
        hosts: data.hosts,
        models: data.models,
        prompts: data.prompts,
        capabilities: data.capabilities,
        eligibility: data.eligibility,
        event_cursor: polls,
        jobs: jobs()
          .map(summary)
          .map((j) => ({ ...j, updated_at: j.updated_at + polls })),
      },
    };
  });
  return () => polls;
}
const settle = (page, ms) => page.waitForTimeout(ms);

for (const route of ['convert', 'convert?format=gguf', 'profiles', 'profiles?format=gguf']) {
  test(`${route} asks once for each catalog that fails and offers Retry`, async ({
    page,
    controller,
  }) => {
    const paths = ['/api/profiles', '/api/profiles/catalog', '/api/profiles/gguf-catalog'];
    for (const path of paths)
      controller.respond('GET', path, { status: 500, json: { error: 'catalog storage failed' } });
    await controller.open(page, route);
    const retry = page.getByRole('button', { name: 'Retry', exact: true });
    await expect(retry.first()).toBeVisible();
    await settle(page, 3500);
    for (const path of paths) expect(controller.requests('GET', path), path).toHaveLength(1);
    await retry.first().click();
    await expect.poll(() => controller.requests('GET', paths[0]).length).toBe(2);
    await expect(retry.first()).toBeVisible();
    for (const path of paths) expect(controller.requests('GET', path), path).toHaveLength(2);
  });
}

test('a failed HGN catalog does not hide the GGUF catalog', async ({ page, controller }) => {
  controller.respond('GET', '/api/profiles/catalog', {
    status: 500,
    json: { error: 'catalog storage failed' },
  });
  await controller.open(page, 'convert?format=gguf');
  await expect(page.getByRole('combobox', { name: /source/i }).first()).toBeVisible();
  await expect(page.getByText('Loading GGUF types…')).toHaveCount(0);
  await expect(page.getByText('The GGUF catalog could not be loaded.')).toHaveCount(0);
});

test('a running job makes one live-progress request in each period', async ({
  page,
  controller,
}) => {
  const running = detail(job('running-job', 'inspect', { state: 'running', progress: 'Working' }));
  liveState(controller, () => [running]);
  // Slower than the state poll: a loop without a single-flight guard starts one chain for each poll.
  controller.respond('GET', '/live-progress/current.json', async () => {
    await new Promise((resolve) => setTimeout(resolve, 1800));
    return { json: {} };
  });
  await controller.open(page, 'queue');
  await settle(page, 12_000);
  // One request takes 1.8 s and the period is 3 s, so 12 s hold at most three starts.
  const count = controller.requests('GET', '/live-progress/current.json').length;
  expect(count).toBeGreaterThan(0);
  expect(count).toBeLessThanOrEqual(3);
});

function traceFixture(controller, { layers, positions, sliceMs = 0, prompts = 1 }) {
  const trace = detail(job('trace-1', 'trace', { state: 'succeeded', input_ids: ['gguf-a'] }), {
    kind: 'trace',
    prompts: Array.from({ length: prompts }, () => ({ bytes: 4096, manifest_sha256: SHA })),
  });
  controller.respond('GET', '/api/jobs/trace-1', { json: trace });
  controller.respond('GET', '/api/jobs/trace-1/trace', ({ search }) => ({
    json: {
      prompt: Number(new URLSearchParams(search).get('prompt')),
      model_id: 'gguf-a',
      model_sha256: SHA,
      lanternfish_commit: 'c'.repeat(40),
      spec: { layers, roles: ['l_out', 'ffn_out'], positions, top_k: 0 },
      tokens: positions.map((position) => ({ position, token_id: 100 + position })),
      tensor_count: layers.length * positions.length,
      missing_count: 0,
      intervention_count: 0,
      logit_lens_count: 0,
      model_logits_count: 0,
      bytes: 4096,
      manifest_sha256: SHA,
    },
  }));
  controller.respond('GET', '/api/jobs/trace-1/trace/tensor', async ({ search }) => {
    const layer = Number(new URLSearchParams(search).get('layer'));
    if (sliceMs) await new Promise((resolve) => setTimeout(resolve, sliceMs));
    return {
      json: {
        layer,
        role: 'l_out',
        missing_positions: [],
        rows: positions.map((position) => ({
          position,
          shape: [2],
          data_base64: Buffer.from(new Float32Array([layer + 1, position]).buffer).toString(
            'base64',
          ),
        })),
      },
    };
  });
  return trace;
}
const traceReads = (controller) =>
  controller.requests('GET').filter((r) => r.path.startsWith('/api/jobs/trace-1/trace')).length;

test('a 64-layer trace shows its heat map and keeps the selected cell across state polls', async ({
  page,
  controller,
}) => {
  test.setTimeout(60_000);
  const trace = traceFixture(controller, {
    layers: Array.from({ length: 64 }, (_, i) => i),
    positions: [0, 1, 2, 3],
    sliceMs: 120,
  });
  const polls = liveState(controller, () => [trace]);
  await controller.open(page, 'trace?job=trace-1');
  const grid = page.getByRole('grid', { name: /L2 norm of l_out/ });
  await expect(grid).toBeVisible({ timeout: 15_000 });
  await grid.focus();
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('Enter');
  const readout = page.getByText('Layer 1, position 1 (#101): L2 norm', { exact: false });
  await expect(readout).toBeVisible();
  const before = { reads: traceReads(controller), polls: polls() };
  await settle(page, 10_000);
  expect(polls() - before.polls).toBeGreaterThanOrEqual(4);
  await expect(readout).toBeVisible();
  await expect(grid).toBeFocused();
  expect(traceReads(controller)).toBe(before.reads);
});

test('the selected trace prompt survives state polls', async ({ page, controller }) => {
  const trace = traceFixture(controller, { layers: [0, 1], positions: [0, 1], prompts: 2 });
  liveState(controller, () => [trace]);
  await controller.open(page, 'trace?job=trace-1');
  const prompt = page.getByRole('combobox', { name: 'Prompt', exact: true });
  await prompt.selectOption({ label: 'Prompt 2' });
  await expect(page.getByRole('grid', { name: /L2 norm of l_out/ })).toBeVisible();
  await settle(page, 5000);
  await expect(prompt).toHaveValue('1');
  expect(controller.requests('GET', '/api/jobs/trace-1/trace').map((r) => r.search)).toEqual([
    '?prompt=0',
    '?prompt=1',
  ]);
});

test('a finished job whose result fails to load shows the error, not an empty result', async ({
  page,
  controller,
}) => {
  let state = 'running';
  const row = () =>
    detail(
      job('verify-1', 'verify', { input_ids: ['bundle-a'], state, progress: 'Working' }),
      state === 'succeeded'
        ? { file_verification: { status: 'passed' }, report: { passed: true } }
        : undefined,
    );
  liveState(controller, () => [row()]);
  controller.respond('GET', '/api/jobs/verify-1', () => ({ json: row() }));
  await controller.open(page, 'jobs/verify-1');
  await expect(page.getByText('No result yet.')).toBeVisible();
  state = 'succeeded';
  controller.respond('GET', '/api/jobs/verify-1', {
    status: 500,
    json: { error: 'result storage failed' },
  });
  const result = page.getByRole('region', { name: 'Result' });
  await expect(result.getByRole('alert')).toContainText('result storage failed');
  await expect(result.getByText('No result recorded.')).toHaveCount(0);
  controller.respond('GET', '/api/jobs/verify-1', () => ({ json: row() }));
  await result.getByRole('button', { name: 'Retry' }).click();
  await expect(result.getByRole('heading', { name: 'File verification' })).toBeVisible();
  await expect(result.getByRole('alert')).toHaveCount(0);
});

test('Job detail shows the start, the end and the run time that the controller reports', async ({
  page,
  controller,
}) => {
  const times = [
    ['2026-01-01T10:00:00Z', '2026-01-01T12:05:00Z'],
    [Date.UTC(2026, 0, 1, 10), Date.UTC(2026, 0, 1, 12, 5)],
    [null, null],
  ];
  const rows = times.map(([started_at, finished_at], i) =>
    detail(job(`timed-${i}`, 'verify', { state: 'succeeded', started_at, finished_at }), {
      text: 'x',
    }),
  );
  liveState(controller, () => rows);
  for (const row of rows) controller.respond('GET', `/api/jobs/${row.id}`, { json: row });
  const request = page.getByRole('region', { name: 'Request' });
  for (const id of ['timed-0', 'timed-1']) {
    await controller.open(page, `jobs/${id}`);
    await expect(request).toContainText('2 h 5 min');
    await expect(request.getByText('Started', { exact: true })).toBeVisible();
    await expect(request.getByText('Finished', { exact: true })).toBeVisible();
  }
  await controller.open(page, 'jobs/timed-2');
  await expect(request.getByText('Created', { exact: true })).toBeVisible();
  await expect(request.getByText('Started', { exact: true })).toHaveCount(0);
});

test('a slow job record lands and is not requested again by each poll', async ({
  page,
  controller,
}) => {
  const row = detail(
    job('slow-1', 'inspect', { input_ids: ['source-a'], state: 'running', progress: 'Working' }),
  );
  row.events = [{ state: 'running', progress: 'Reading the header', at: row.created_at }];
  liveState(controller, () => [row]);
  controller.respond('GET', '/api/jobs/slow-1', async () => {
    await new Promise((resolve) => setTimeout(resolve, 2500));
    return { json: row };
  });
  await controller.open(page, 'jobs/slow-1');
  await expect(page.getByText('Reading the header')).toBeVisible({ timeout: 6000 });
  await settle(page, 4000);
  expect(controller.requests('GET', '/api/jobs/slow-1').length).toBeLessThanOrEqual(3);
});

test('an open recent result stays mounted across polls', async ({ page, controller }) => {
  const done = detail(
    job('generate-1', 'generate', { input_ids: ['bundle-a'], state: 'succeeded' }),
    { text: 'Hello.' },
  );
  liveState(controller, () => [done]);
  controller.respond('GET', '/api/jobs/generate-1', { json: done });
  await controller.open(page, 'evaluate');
  await page.getByRole('button', { name: /^Show result: Generat/ }).click();
  const text = page.getByText('Hello.', { exact: true });
  await expect(text).toBeVisible();
  await text.evaluate((node) => {
    node.dataset.mark = 'kept';
  });
  await settle(page, 4000);
  await expect(text).toHaveAttribute('data-mark', 'kept');
});

test('a state request that hangs shows Retrying', async ({ page, controller }) => {
  test.setTimeout(45_000);
  await controller.open(page, 'queue');
  await expect(page.getByText('Connected', { exact: true })).toBeVisible();
  controller.respond('GET', '/api/state', () => new Promise(() => {}));
  await expect(page.getByText('Retrying', { exact: true })).toBeVisible({ timeout: 15_000 });
  await expect(
    page.getByRole('alert').filter({ hasText: 'This page shows the state from' }),
  ).toBeVisible();
  controller.load('live-shaped');
  await expect(page.getByText('Connected', { exact: true })).toBeVisible({ timeout: 30_000 });
});

test('one failed detail read does not end an inspection', async ({ page, controller }) => {
  const data = scenario('live-shaped');
  data.hosts[0].capabilities = { portable_inspect: true };
  data.models.push({
    id: 'portable',
    name: 'Sample',
    kind: 'weights',
    host: 'worker-a',
    path: '/fixtures/sample.npy',
  });
  const rows = [];
  liveState(controller, () => rows, data);
  controller.respond('POST', '/api/jobs', ({ body }) => {
    rows.push(job('read-1', body.kind, { ...body, state: 'running' }));
    return { json: summary(rows[0]) };
  });
  let reads = 0;
  controller.respond('GET', '/api/jobs/read-1', () => {
    if (++reads <= 2) return { status: 500, json: { error: 'busy' } };
    rows[0].state = 'succeeded';
    return {
      json: detail(rows[0], {
        report: {
          format: 'NumPy',
          total: 1,
          offset: 0,
          next_offset: null,
          tensors: [{ name: 'first', dtype: 'F32', shape: [4], bytes: 16 }],
        },
      }),
    };
  });
  await controller.open(page);
  await page.getByRole('button', { name: 'Inspect weights of Sample' }).click();
  await expect(page.getByRole('button', { name: 'Select first' })).toBeVisible({ timeout: 15_000 });
});

test('Start conversion keeps focus while the same request is checked again', async ({
  page,
  controller,
}) => {
  const data = scenario('conversions');
  const source = data.models.find((m) => m.id === 'source-a');
  source.available = true;
  liveState(controller, () => [], data);
  controller.respond('POST', '/api/conversions/eligibility', async () => {
    await new Promise((resolve) => setTimeout(resolve, 600));
    return { json: { eligible: true, reasons: [] } };
  });
  await controller.open(page, 'convert?model=source-a&profile=v2');
  const start = page.getByRole('button', { name: 'Start conversion' });
  await expect(start).toBeEnabled();
  await start.focus();
  await start.evaluate((node) => {
    window.wasDisabled = 0;
    new MutationObserver(() => {
      if (node.disabled) window.wasDisabled += 1;
    }).observe(node, { attributes: true });
  });
  const checks = controller.requests('POST', '/api/conversions/eligibility').length;
  source.available = null;
  await settle(page, 3000);
  source.available = true;
  await settle(page, 3000);
  expect(controller.requests('POST', '/api/conversions/eligibility').length).toBeGreaterThan(
    checks,
  );
  expect(await page.evaluate(() => window.wasDisabled)).toBe(0);
  await expect(start).toBeFocused();
});

test('cancelling one agent session does not show it under another session', async ({
  page,
  controller,
}) => {
  const session = (id, status) => ({
    id,
    goal: `Goal ${id}`,
    model_id: 'gguf-a',
    status,
    message: null,
    steps: 1,
    tokens: 1,
    scratch_ids: [],
    created_at_ms: 1,
    updated_at_ms: 1,
    entries: [],
  });
  controller.respond('GET', '/api/agent/sessions', {
    json: [session('one', 'running'), session('two', 'completed')],
  });
  controller.respond('GET', '/api/agent/sessions/one', { json: session('one', 'running') });
  controller.respond('GET', '/api/agent/sessions/two', { json: session('two', 'completed') });
  let release;
  controller.respond('POST', '/api/agent/sessions/one/cancel', async () => {
    await new Promise((resolve) => {
      release = resolve;
    });
    return { json: session('one', 'cancelled') };
  });
  await controller.open(page, 'agent?session=one');
  await page.getByRole('button', { name: /^Cancel session/ }).click();
  await page.getByRole('button', { name: /^Confirm cancel/ }).click();
  await expect
    .poll(() => controller.requests('POST', '/api/agent/sessions/one/cancel').length)
    .toBe(1);
  await page.getByRole('link', { name: /Goal two/ }).click();
  const detailPanel = page.locator('.layout > :last-child');
  await expect(detailPanel).toContainText('Goal two');
  release();
  await settle(page, 1500);
  await expect(detailPanel).toContainText('Goal two');
  await expect(detailPanel).not.toContainText('Goal one');
});
