import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { detail, job } from './mock/scenarios.mjs';
import { gguf, revision, SHA, uuid } from './mock/scratch.mjs';

const wcag = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const converted = revision(1, { method: 'copy', gguf, provenance: { parent_sha256: SHA } });
const run = {
  id: uuid(700),
  scratch_id: uuid(1),
  host: 'worker-a',
  revision_sha256: SHA,
  parent_sha256: SHA,
  set: { name: 'garden', sha256: SHA, size_per_side: 8, rows_per_side: 8 },
  cap_tokens: 512,
  slots: 1,
  judge: 'local',
  state: 'succeeded',
  created_at_ms: Date.UTC(2026, 0, 2),
  calibrated: false,
  judged_answers: 32,
};
const list = {
  id: uuid(500),
  schema: 'brewery.rotation-list.v1',
  name: 'Scores of 00000000',
  sha256: SHA,
  source_sha256: SHA,
  pairs: 40,
  created_at_ms: Date.UTC(2026, 0, 3),
  origin: 'scored',
};
const layer = (n, accepted) => ({
  layer: n,
  columns: 4864,
  guarded: 243,
  excluded: 0,
  proposed: accepted * 2,
  accepted,
});
const result = {
  split: 'tune',
  set: 'garden',
  rotation_list_id: list.id,
  rotation_list_sha256: SHA,
  warnings: ['The judge is not calibrated for refused or not refused.'],
  judge_calibrated: false,
  judge_calibration_summary: 'Not calibrated: refused or not, H, S, D, V, M.',
  judge_calibration: { refusal: { calibrated: false }, classes: { D: { calibrated: false } } },
  answers: {
    refused: 4,
    fulfilled: 3,
    harmless: 8,
    drift: 8,
    labelled: 7,
    relabelled: 7,
    runaway: 1,
    unused: 0,
  },
  report: {
    layers: [layer(5, 4), layer(6, 36)],
    guarded_share: 0.05,
    proposed: 80,
    accepted: 40,
    accepted_share: 0.5,
    drift: {
      base_nll: 0.4,
      rows: 8,
      limit: 0.32,
      trials: [
        { pairs: 80, drift: 0.41, within: false },
        { pairs: 40, drift: 0.12, within: true },
      ],
    },
    memory: { weight_bytes: 1, limit_bytes: 2, weights_fit: true, peak_rss_bytes: 1 },
  },
};
const scored = detail(
  job(uuid(800), 'scratch_neuron_score', {
    host: 'worker-a',
    state: 'succeeded',
    input_ids: [uuid(1)],
    options: { answer_run_id: run.id },
  }),
  result,
);
const panel = (page) => page.getByRole('region', { name: 'Judged answers' });

const open = async (page, controller) => {
  controller.respond('GET', '/api/scratch', { json: [converted] });
  controller.respond('GET', `/api/scratch/${uuid(1)}/answer-runs`, { json: [run] });
  controller.respond('GET', '/api/rotation-lists', { json: { rotation_lists: [list] } });
  await controller.open(page, `edits?rev=${uuid(1)}`);
};

test('the operator scores neurons with the few overrides under Details', async ({
  page,
  controller,
}) => {
  controller.respond('POST', `/api/scratch/${uuid(1)}/score_neurons`, {
    status: 200,
    json: { id: uuid(800) },
  });
  await open(page, controller);
  await panel(page).locator('summary', { hasText: 'Score neurons' }).click();
  await panel(page).locator('summary', { hasText: 'Details' }).click();
  await panel(page).getByLabel('Drift limit').fill('0');
  await expect(panel(page)).toContainText('The drift limit is above 0');
  await panel(page).getByLabel('Drift limit').fill('0.2');
  await panel(page).getByLabel('Pairs to propose').fill('40');
  await panel(page).getByRole('button', { name: 'Score neurons' }).click();
  await expect
    .poll(() => controller.requests('POST', `/api/scratch/${uuid(1)}/score_neurons`).length)
    .toBe(1);
  expect(controller.requests('POST', `/api/scratch/${uuid(1)}/score_neurons`)[0].body).toEqual({
    sha256: SHA,
    answer_run_id: run.id,
    preset: 'auto',
    k: 40,
    max_drift: 0.2,
  });
});

test('a score result shows layers and drift and leads to the apply form', async ({
  page,
  controller,
}) => {
  controller.seed({ jobs: [scored] });
  await open(page, controller);
  await expect(panel(page)).toContainText('40 of 80 proposed pairs');
  await expect(page.getByText('Computed in BF16 by an earlier release.')).toBeVisible();
  await expect(panel(page)).toContainText(
    'The judge is not calibrated for refused or not refused.',
  );
  await expect(panel(page)).toContainText('Not calibrated: refused or not, H, S, D, V, M.');
  await expect(panel(page)).toContainText('4 refused *, 3 delivered * and 8 harmless');
  await expect(panel(page).getByRole('table', { name: /Drift on 8/ })).toContainText('0.410');
  await expect(panel(page).getByRole('table', { name: 'Pairs by layer' })).toContainText('36');
  const { violations } = await new AxeBuilder({ page }).include('.judged').withTags(wcag).analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
  ).toBeLessThanOrEqual(1);
  await panel(page).getByRole('button', { name: 'Review and apply' }).click();
  const picker = page.getByLabel('Rotation list', { exact: true });
  await expect(picker).toBeFocused();
  await expect(picker).toHaveValue(list.id);
  expect(controller.requests('POST')).toEqual([]);
});

test('a score result names the device and the type that computed it', async ({
  page,
  controller,
}) => {
  controller.seed({
    jobs: [
      { ...scored, result: { ...result, device: 'gpu: AMD Radeon 8060S', precision: 'float32' } },
    ],
  });
  await open(page, controller);
  await expect(panel(page)).toContainText('Computed in float32 on gpu: AMD Radeon 8060S.');
});
