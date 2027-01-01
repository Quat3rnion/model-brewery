import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { detail, job, scenario } from './mock/scenarios.mjs';

const SHA = 'a'.repeat(64);
const wcag = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const summary = ({ result, events, prompt_text, ...rest }) => rest;
const f32 = (...values) => Buffer.from(new Float32Array(values).buffer).toString('base64');

function traces(controller, rows) {
  const data = scenario('live-shaped');
  data.jobs = rows;
  data.hosts[0].capabilities.trace = true;
  controller.respond('GET', '/api/state', () => ({
    json: {
      hosts: data.hosts,
      models: data.models,
      prompts: [],
      capabilities: data.capabilities,
      eligibility: data.eligibility,
      event_cursor: 1,
      jobs: data.jobs.map(summary),
    },
  }));
  controller.respond('GET', '/api/settings', {
    json: { hosts: [], trace: { default_byte_cap: 2 << 20, max_byte_cap: 16 << 20 } },
  });
  for (const row of rows) serve(row);
  function serve(row) {
    controller.respond('GET', `/api/jobs/${row.id}`, { json: row });
    controller.respond('GET', `/api/jobs/${row.id}/trace`, ({ search }) => ({
      json: {
        prompt: Number(new URLSearchParams(search).get('prompt')),
        model_id: 'gguf-a',
        model_sha256: SHA,
        lanternfish_commit: 'c'.repeat(40),
        spec: { layers: [0, 1], roles: ['l_out'], positions: [0, 1], top_k: 0 },
        tokens: [
          { position: 0, token_id: 7 },
          { position: 1, token_id: 8 },
        ],
        tensor_count: 4,
        missing_count: 0,
        intervention_count: 0,
        logit_lens_count: 0,
        model_logits_count: 0,
        bytes: 64,
        manifest_sha256: SHA,
      },
    }));
    controller.respond('GET', `/api/jobs/${row.id}/trace/tensor`, {
      json: {
        rows: [0, 1].map((position) => ({ position, shape: [2], data_base64: f32(1, position) })),
      },
    });
  }
  return {
    add: (row) => {
      data.jobs = [...data.jobs, row];
      serve(row);
    },
  };
}
const trace = (id, at, fields = {}, prompts = [{}]) =>
  detail(
    job(id, 'trace', { state: 'succeeded', input_ids: ['gguf-a'], created_at: at, ...fields }),
    { kind: 'trace', prompts },
  );

test('an open trace names its model and prompt, and a newer run does not replace it', async ({
  page,
  controller,
}) => {
  const store = traces(controller, [
    trace('trace-old', 1),
    trace('trace-new', 2, { prompt_text: 'The capital of France is' }),
  ]);
  await controller.open(page, 'trace');
  const main = page.getByRole('main');
  const panel = main.getByRole('region', { name: /^Trace trace-ne/ });
  await expect(panel.getByRole('region', { name: 'Prompt text' })).toHaveText(
    'The capital of France is',
  );
  await expect(panel.getByRole('definition').first()).toContainText('Fixture GGUF');
  await expect(page).toHaveURL(/#\/trace\?job=trace-new$/);
  await expect(panel.getByRole('grid')).toBeVisible();
  store.add(trace('trace-agent', 3));
  await expect(main.getByRole('link', { name: 'trace-ag' })).toBeVisible();
  await expect(panel).toBeVisible();
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  const { violations } = await new AxeBuilder({ page }).include('main').withTags(wcag).analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
  ).toBeLessThanOrEqual(0);
});

test('prompt numbers are the same in the form, the result and an activation patch', async ({
  page,
  controller,
}) => {
  traces(controller, [
    trace('trace-two', 1, { options: { prompts: ['First text', 'Second text'] } }, [{}, {}]),
  ]);
  controller.respond('POST', '/api/jobs', { status: 201, json: job('trace-next', 'trace') });
  await controller.open(page, 'trace');
  const main = page.getByRole('main');
  await main
    .getByRole('combobox', { name: 'Prompt', exact: true })
    .selectOption({ label: 'Prompt 2' });
  await expect(main.getByRole('region', { name: 'Text of prompt 2' })).toHaveText('Second text');

  await main.getByRole('combobox', { name: 'Model', exact: true }).click();
  await page
    .getByRole('option', { name: /^Fixture GGUF\b/ })
    .first()
    .click();
  await main.getByLabel('Prompt 1', { exact: true }).fill('Hello');
  await main.getByText('Advanced options', { exact: true }).click();
  await main.getByRole('button', { name: 'Add activation patch' }).click();
  const source = main
    .getByRole('group', { name: 'Activation patch 1' })
    .getByLabel('Source prompt');
  await expect(source).toHaveValue('1');
  await source.fill('0');
  await expect(
    main.getByText('Patch 1: the source prompt must be 1 to 4.', { exact: false }),
  ).toBeVisible();
  await source.fill('2');
  await main.getByRole('button', { name: 'Queue trace' }).click();
  await expect
    .poll(
      () =>
        controller.requests('POST', '/api/jobs')[0]?.body.options.activation_patches[0]
          .source_prompt,
    )
    .toBe(1);
});

test('the operator removes the weights of one SAE version', async ({ page, controller }) => {
  traces(controller, []);
  const sae = (version, over = {}) => ({
    schema_version: 1,
    id: 'sae-1',
    version,
    name: 'Fixture SAE',
    model_id: 'gguf-a',
    model_sha256: SHA,
    layer: 3,
    role: 'l_out',
    d_in: 8,
    d_sae: 32,
    created_at_ms: 1_790_000_000_000 + version,
    weights_sha256: SHA,
    weights_bytes: 4096,
    ...over,
  });
  controller.respond('GET', '/api/saes', { json: [sae(2)] });
  controller.respond('GET', '/api/saes/sae-1/versions/1', {
    json: sae(1, { removed_at_ms: 1_790_000_100_000 }),
  });
  controller.respond('DELETE', '/api/saes/sae-1/versions/2', {
    json: sae(2, { removed_at_ms: 1_790_000_200_000 }),
  });
  await controller.open(page, 'trace');
  const panel = page.getByRole('region', { name: 'Saved SAEs' });
  expect(controller.requests('GET', '/api/saes')).toEqual([]);
  await panel.getByText('Versions and weights').click();
  const rows = panel.getByRole('table', { name: 'SAE versions' }).getByRole('row');
  await expect(rows.filter({ hasText: 'v1' })).toContainText('Removed on');
  const trigger = panel.getByRole('button', { name: 'Remove weights of Fixture SAE v2' });
  await trigger.press('Enter');
  await expect(panel.getByRole('button', { name: 'Keep weights' })).toBeFocused();
  const { violations } = await new AxeBuilder({ page }).include('main').withTags(wcag).analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
  await panel.getByRole('button', { name: 'Remove weights', exact: true }).press('Enter');
  await expect(
    rows.filter({ hasText: 'v2' }).getByText('Removed on', { exact: false }),
  ).toBeFocused();
  await expect(trigger).toHaveCount(0);
  expect(controller.requests('DELETE')).toHaveLength(1);
});
