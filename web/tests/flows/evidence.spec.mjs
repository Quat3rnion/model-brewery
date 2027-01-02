// Screens that must state only what was measured, and why something is missing.
import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { revision, SHA, uuid } from './mock/scratch.mjs';
import { detail, job, scenario } from './mock/scenarios.mjs';
import { adminState } from './mock/settings.mjs';

const wcag = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
async function scan(page, selector) {
  const { violations } = await new AxeBuilder({ page }).include(selector).withTags(wcag).analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
}
const noOverflow = async (page) =>
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
  ).toBeLessThanOrEqual(1);
const shot = async (page, name) => {
  if (process.env.EVIDENCE_SHOTS)
    await page.screenshot({
      path: `${process.env.EVIDENCE_SHOTS}/${name}-${test.info().project.name}.png`,
    });
};

test('a write that is refused during a release update shows the drain state', async ({
  page,
  controller,
}) => {
  let state = 'draining';
  controller.respond('GET', '/api/releases/activation', () => ({
    json: {
      state,
      id: uuid(1),
      release: 'rev-1234',
      message: 'Waiting for one conversion.',
      busy: true,
    },
  }));
  controller.respond('POST', '/api/prompts', {
    status: 503,
    json: {
      error: 'Controller is draining for release activation; check /api/releases/activation.',
    },
  });
  await controller.open(page);
  expect(controller.requests('GET', '/api/releases/activation')).toHaveLength(0);
  const save = page.getByRole('button', { name: 'Save prompt' });
  await page.locator('#p-name').fill('Test');
  await page.locator('#p-text').fill('Hello');
  await save.click();
  await expect(
    page.getByText('The controller is installing a release and accepts no new work now.', {
      exact: false,
    }),
  ).toBeVisible();
  const banner = page.getByRole('status', { name: 'The controller accepts no new work' });
  await expect(banner).toContainText('Waiting for running work');
  await expect(banner).toContainText('Waiting for one conversion.');
  await scan(page, '.release');
  await noOverflow(page);
  await page.evaluate(() => scrollTo(0, 0));
  await shot(page, 'drain');
  state = 'succeeded';
  await expect(banner).toHaveCount(0, { timeout: 10_000 });
  const reads = controller.requests('GET', '/api/releases/activation').length;
  await page.waitForTimeout(6000);
  expect(controller.requests('GET', '/api/releases/activation')).toHaveLength(reads);
});

test('weight health marks a layer whose tensor changes cancel in the mean', async ({
  page,
  controller,
}) => {
  const side = (er) => ({
    dtype: 'BF16',
    shape: [8, 8],
    method: 'randomized',
    singular_values: [4, 2, 1],
    effective_rank: er,
    stable_rank: 2,
    alpha: 3,
    captured_energy_fraction: 0.41,
    alpha_tail_count: 9,
    alpha_xmin: 0.2,
    alpha_ks: 0.31,
  });
  const tensor = (name, er) => ({
    name: `model.layers.2.${name}.weight`,
    layer: 2,
    source: side(er),
    reference: side(10),
    delta: { effective_rank: er - 10, stable_rank: 0, alpha: 0, sigma_max: 0 },
  });
  const done = detail(
    job('spectra-1', 'weight_spectra', {
      state: 'succeeded',
      input_ids: [uuid(1), 'library-source'],
    }),
    {
      kind: 'weight_spectra',
      qualification: 'not release-qualified',
      source: { id: uuid(1), sha256: SHA, format: 'safetensors' },
      reference: { id: 'library-source', sha256: SHA, format: 'safetensors' },
      tensors: [tensor('a', 12), tensor('b', 8), tensor('c', 10)],
    },
  );
  const data = scenario('live-shaped');
  data.jobs = [done];
  controller.respond('GET', '/api/state', { json: data });
  controller.respond('GET', '/api/jobs/spectra-1', { json: done });
  controller.respond('GET', '/api/scratch', { json: [revision(1)] });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  const health = page.getByRole('region', { name: 'Weight health' });
  const row = health
    .getByRole('table', { name: /^Per-layer values/ })
    .getByRole('row', { name: /^(Layer )?2 / });
  await expect(row).toContainText('Changed');
  await expect(row).toContainText('2 of 3 tensors');
  await expect(row.getByText('Unchanged', { exact: true })).toHaveCount(0);
  await expect(health.getByText('No tensor changed by 1% or more.', { exact: false })).toHaveCount(
    2,
  ); // stable rank and alpha
  await health.getByText('All tensor values').click();
  const values = health.getByRole('table', { name: 'Values for each tensor' });
  await expect(values.getByRole('row').nth(1)).toContainText('41.0%');
  await expect(values.getByRole('row').nth(1)).toContainText('0.31');
  await scan(page, '#weight-health');
  await noOverflow(page);
  await health.scrollIntoViewIfNeeded();
  await shot(page, 'weight-health');
});

test('a setup link to the policy section states what this page cannot add, and a runtime is Ready only when it can run', async ({
  page,
  controller,
}) => {
  const data = scenario('capabilities-off');
  const reason = {
    text: 'Enable benchmark in the controller worker policy.',
    fix_anchor: '#/settings/infrastructure?host=worker-a&section=policy',
  };
  controller.respond('GET', '/api/state', { json: data });
  const admin = adminState();
  admin.workers[0].runtimes = [
    { id: 'ready', label: 'Ready runtime', enabled: true, installed: true, available: true },
    {
      id: 'gone',
      label: 'Missing runtime',
      enabled: true,
      installed: false,
      available: false,
      reason: 'Helper not configured',
    },
  ];
  controller.respond('GET', '/api/admin/state', { json: admin });
  await controller.open(page, reason.fix_anchor.slice(2));
  await expect(page.getByRole('heading', { name: 'Admission and resource limits' })).toBeFocused();
  const missing = page.locator('#host-missing');
  await expect(missing).toContainText('Not available on this host:');
  await expect(missing).toContainText('Benchmark run');
  await expect(missing).not.toContainText('Convert step'); // it has a checkbox below
  await expect(missing).toContainText('No control in this section adds these job types.');
  await expect(missing).toBeInViewport();
  await shot(page, 'policy');
  await missing.getByRole('link', { name: 'Runtime enrollment' }).click();
  await expect(page.getByRole('heading', { name: 'Runtime enrollment' })).toBeFocused();
  await expect(
    page.getByRole('row', { name: /^Ready runtime/ }).getByText('Ready', { exact: true }),
  ).toHaveClass(/\bok\b/);
  const gone = page.getByRole('row', { name: /^Missing runtime/ });
  await expect(gone.getByText('Enabled, not usable', { exact: true })).toHaveClass(/\bwarn\b/);
  await expect(gone.locator('.badge.ok')).toHaveCount(0);
});

test('Evaluate keeps the last verdict while a newer verify waits', async ({ page, controller }) => {
  const passed = detail(
    job('verify-1', 'verify', { state: 'succeeded', input_ids: ['source-a', 'bundle-a'] }),
    {
      file_verification: { status: 'passed' },
      report: { passed: true },
      inputs: [{ id: 'bundle-a', kind: 'hgn', bundle_sha256: SHA }],
    },
  );
  const data = scenario('live-shaped');
  data.jobs = [passed, job('verify-2', 'verify', { input_ids: ['source-a', 'bundle-a'] })];
  controller.respond('GET', '/api/state', { json: data });
  controller.respond('GET', '/api/jobs/verify-1', { json: passed });
  await controller.open(page, 'evaluate');
  const cell = page
    .getByRole('table', { name: /Latest file verification/ })
    .getByRole('row')
    .nth(1)
    .getByRole('cell')
    .first();
  await expect(cell).toContainText('Queued');
  await expect(cell).toContainText('Previous: Files verified');
  await expect(cell).toContainText(`Bundle SHA-256 ${SHA.slice(0, 8)}`);
  await scan(page, 'main');
  await noOverflow(page);
  await shot(page, 'evaluate');
});

test('a large attention map uses a bounded number of elements and stays keyboard-operable', async ({
  page,
  controller,
}) => {
  const n = 512;
  const trace = detail(job('trace-1', 'trace', { state: 'succeeded', input_ids: ['gguf-a'] }), {
    kind: 'trace',
    prompts: [{}],
  });
  const data = scenario('live-shaped');
  data.jobs = [trace];
  const positions = Array.from({ length: n }, (_, i) => i);
  controller.respond('GET', '/api/state', { json: data });
  controller.respond('GET', '/api/jobs/trace-1', { json: trace });
  controller.respond('GET', '/api/jobs/trace-1/trace', {
    json: {
      prompt: 0,
      model_id: 'gguf-a',
      model_sha256: SHA,
      lanternfish_commit: 'c'.repeat(40),
      spec: { layers: [0], roles: ['kq_soft_max'], positions, top_k: 0 },
      tokens: positions.map((position) => ({ position, token_id: position })),
      tensor_count: n,
      missing_count: 0,
      intervention_count: 0,
      logit_lens_count: 0,
      model_logits_count: 0,
      bytes: 1,
      manifest_sha256: SHA,
    },
  });
  const row = (position) =>
    Buffer.from(
      Float32Array.from({ length: n }, (_, k) => (k <= position ? 1 / (position + 1) : 0)).buffer,
    ).toString('base64');
  controller.respond('GET', '/api/jobs/trace-1/trace/tensor', {
    json: {
      layer: 0,
      role: 'kq_soft_max',
      rows: positions.map((position) => ({ position, shape: [1, n], data_base64: row(position) })),
    },
  });
  await controller.open(page, 'trace?job=trace-1');
  const map = page.getByRole('application', {
    name: /^Attention probabilities of layer 0, head 0/,
  });
  await expect(map).toBeVisible();
  expect(await page.evaluate(() => document.querySelectorAll('*').length)).toBeLessThan(5000);
  await map.focus();
  await page.keyboard.press('ArrowDown');
  await expect(page.getByText('Query 1, Key 0: 0.5', { exact: true })).toBeVisible();
  await shot(page, 'attention');
  const drawn = await map.locator('canvas').evaluate((canvas) => {
    const at = (x, y) => [...canvas.getContext('2d').getImageData(x, y, 1, 1).data];
    return at(1, 1).join() !== at(canvas.width - 2, 1).join();
  });
  expect(drawn).toBe(true);
  await page.getByText('Values as a table').click();
  await expect(page.getByText('Columns 1–64 of 512')).toBeVisible();
  await page.getByRole('button', { name: 'Next columns' }).click();
  await expect(page.getByRole('columnheader', { name: 'Key 64' })).toBeVisible();
  expect(await page.evaluate(() => document.querySelectorAll('*').length)).toBeLessThan(10_000);
  await scan(page, 'section[aria-labelledby="tr-sel-h"]');
  await noOverflow(page);
});
