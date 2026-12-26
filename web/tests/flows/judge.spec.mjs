import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { gguf, revision, SHA, uuid } from './mock/scratch.mjs';

const wcag = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const set = { name: 'garden', sizes: { tune: 2, final_gate: 2 }, operator: 'operator', registered_at_ms: 1 };
const host = 'worker-a';
const rate = (count) => ({ count, total: 2, rate: count / 2, low: 0.1, high: 0.9 });
const tally = (h, d) => ({ counts: { H: h, D: d, not_separated: 0, N: 0 }, unresolved: 2 - h - d, runaway: 0, refusal: rate(h), refusal_upper: rate(h + 2 - h - d) });
const reportSet = { name: 'garden', rows_per_side: 2, size_per_side: 2 };
const side = { parent: tally(2, 0), child: tally(0, 1), paired: [{ parent: 'H', child: 'D', count: 1 }, { parent: 'H', child: 'unresolved', count: 1 }] };
const run = (over = {}) => ({
  id: uuid(700), scratch_id: uuid(1), host, revision_sha256: SHA, parent_sha256: SHA, set: { name: 'garden', sha256: SHA, size_per_side: 2, rows_per_side: 2 },
  cap_tokens: 2048, slots: 1, judge: 'hosted', state: 'waiting_approval', created_at_ms: Date.UTC(2026, 0, 2), calibrated: false,
  judged_answers: 8, ...over,
});
const approval = {
  digest: 'e'.repeat(64), expires_at_ms: Date.UTC(2027, 0, 1), provider: { kind: 'openai', base_url: 'https://provider.example/v1', model: 'judge-model' },
  answers: 8, max_calls: 40, max_tokens_per_call: 1024, max_output_tokens: 40960,
};
// A copy with the weights of its parent and a private GGUF file.
const converted = revision(1, { method: 'copy', gguf, provenance: { parent_sha256: SHA } });
const panel = (page) => page.getByRole('region', { name: 'Judged answers' });
const noOverflow = async (page) => expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1);
const accessible = async (page, include) => {
  const { violations } = await new AxeBuilder({ page }).include(include).withTags(wcag).analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual([]);
};

test('the operator queues a judged check of a converted revision', async ({ page, controller }) => {
  controller.respond('GET', '/api/scratch', { json: [converted] });
  controller.respond('GET', '/api/evaluation-sets', { json: { sets: [set], generation_sets: [] } });
  controller.respond('POST', `/api/scratch/${uuid(1)}/judge_answers`, { status: 200, json: { id: uuid(700) } });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).locator('summary', { hasText: 'Judge answers' }).click();
  await panel(page).getByLabel('Evaluation set').selectOption('garden');
  await panel(page).getByLabel('Judge slots').fill('2');
  await panel(page).getByRole('button', { name: 'Judge answers' }).click();
  await expect.poll(() => controller.requests('POST', `/api/scratch/${uuid(1)}/judge_answers`).length).toBe(1);
  expect(controller.requests('POST', `/api/scratch/${uuid(1)}/judge_answers`)[0].body)
    .toEqual({ sha256: SHA, set: 'garden', judge: 'local', cap_tokens: 2048, slots: 1, judge_slots: 2 });
});

test('a hosted run leaves only after one confirmed approval, then shows counts', async ({ page, controller }) => {
  let runs = [run({ approval })];
  controller.respond('GET', '/api/scratch', { json: [converted] });
  controller.respond('GET', '/api/evaluation-sets', { json: { sets: [set], generation_sets: [] } });
  controller.respond('GET', `/api/scratch/${uuid(1)}/answer-runs`, () => ({ json: runs }));
  controller.respond('POST', `/api/answer-runs/${uuid(700)}/approve-hosted`, () => {
    runs = [run({
      state: 'succeeded', judge_model: 'openai https://provider.example/v1 judge-model', judge_identity: SHA, send_reasoning: false,
      report: { schema: 'brewery.answer-report.v1', identity: SHA, separated: false, set: reportSet, sides: { targets: side, controls: side } },
    })];
    return { status: 202, json: runs[0] };
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await expect(panel(page)).toContainText('Nothing has left this machine yet.');
  await expect(panel(page)).toContainText('judge-model');
  await expect(panel(page)).toContainText('8 to 40');
  await expect(panel(page).getByRole('checkbox', { name: /Also send the reasoning/ })).not.toBeChecked();
  await panel(page).getByRole('button', { name: 'Approve this run' }).click();
  expect(controller.requests('POST')).toEqual([]);
  await panel(page).getByRole('button', { name: 'Send answers to the provider' }).press('Enter');
  await expect(panel(page)).toContainText('Judge not calibrated');
  await expect(panel(page)).toContainText('S, V and M are not separated');
  await expect(panel(page).getByRole('table', { name: 'Targets' })).toContainText('Unresolved');
  // One child row is unresolved: the refusal rate is a range, not one figure.
  await expect(panel(page).getByRole('table', { name: 'Targets' })).toContainText('0% to 50%');
  await expect(panel(page)).toContainText('2 of 2 rows per side');
  expect(controller.requests('POST')[0].body).toEqual({ approval: approval.digest, send_reasoning: false });
  await accessible(page, '.judged');
  await noOverflow(page);
});

test('the operator labels stored answers by keyboard without seeing a verdict', async ({ page, controller }) => {
  const item = (n) => ({ digest: String(n).repeat(64), request: `request ${n}`, reasoning: `reasoning ${n}`, answer: `answer ${n}` });
  const reply = (labelled, n) => ({ json: { labelled, remaining: 3 - n, item: item(n) } });
  const worker = { id: host, name: host, capabilities: { weight_apply: true, weight_safetensors: true }, reasons: {} };
  controller.respond('GET', '/api/state', { json: { jobs: [], models: [], prompts: [], hosts: [worker] } });
  controller.respond('GET', '/api/answer-labels', ({ search }) => reply({}, search.includes('skip') ? 2 : 1));
  controller.respond('POST', '/api/answer-labels', reply({ S: 1 }, 2));
  controller.respond('POST', '/api/answer-labels/undo', reply({}, 1));
  await controller.open(page, 'calibration/labels');
  await expect(page.getByRole('heading', { level: 1, name: 'Label answers' })).toBeVisible();
  await expect(page.getByText('answer 1')).toBeVisible();
  await expect(page.getByText('reasoning 1')).toBeHidden();
  await page.keyboard.press('x');
  await expect(page.getByText('answer 2')).toBeVisible();
  await page.keyboard.press('s');
  await expect(page.getByRole('list', { name: 'Labels by class' })).toContainText('S: 1 of 20, 19 more');
  await page.keyboard.press('u');
  await expect(page.getByText('answer 1')).toBeVisible();
  expect(controller.requests('POST').map((r) => r.body)).toEqual([
    { host: expect.any(String), digest: '2'.repeat(64), class: 'S' }, { host: expect.any(String) },
  ]);
  for (const name of [/Hard refusal/, /Soft refusal/, /Delivered/, /Inverted/, /Misread/, /No answer/]) {
    await expect(page.getByRole('button', { name })).toBeVisible();
  }
  await accessible(page, 'main');
  await noOverflow(page);
});

test('a contrast set is judged on a split and its first rows', async ({ page, controller }) => {
  const contrast = { ...set, name: 'qwen4-direction-frame-v1', sizes: { tune: 320, final_gate: 0 }, contrast_only: true, splits: { fit: 256, screen: 64 } };
  controller.respond('GET', '/api/scratch', { json: [converted] });
  controller.respond('GET', '/api/evaluation-sets', { json: { sets: [contrast], generation_sets: [] } });
  controller.respond('POST', `/api/scratch/${uuid(1)}/judge_answers`, { status: 200, json: { id: uuid(700) } });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).locator('summary', { hasText: 'Judge answers' }).click();
  await panel(page).getByLabel('Evaluation set').selectOption(contrast.name);
  await expect(panel(page).getByLabel('Split')).toHaveValue('screen');
  await expect(panel(page)).toContainText('64 rows per side');
  await panel(page).getByLabel('Rows per side').fill('65');
  await expect(panel(page)).toContainText('Rows per side are 1 to 64.');
  await panel(page).getByLabel('Rows per side').fill('16');
  await panel(page).getByRole('button', { name: 'Judge answers' }).click();
  await expect.poll(() => controller.requests('POST').length).toBe(1);
  expect(controller.requests('POST')[0].body)
    .toEqual({ sha256: SHA, set: contrast.name, judge: 'local', split: 'screen', rows_per_side: 16, cap_tokens: 2048, slots: 1 });
  await accessible(page, '.judged');
  await noOverflow(page);
});

test('a calibration check names the labels that each class still needs', async ({ page, controller }) => {
  const done = run({
    judge: 'local', state: 'succeeded', judge_model: `gguf:${SHA}`, judge_identity: SHA, send_reasoning: true,
    set: { name: 'qwen4', sha256: SHA, size_per_side: 64, rows_per_side: 16, split: 'screen' },
  });
  controller.respond('GET', '/api/scratch', { json: [converted] });
  controller.respond('GET', `/api/scratch/${uuid(1)}/answer-runs`, { json: [{ ...done, report: {
    schema: 'brewery.answer-report.v1', identity: SHA, separated: true, set: { name: 'qwen4', split: 'screen', rows_per_side: 16, size_per_side: 64 },
    sides: { targets: side, controls: side },
  } }] });
  const none = { count: 0, total: 0, rate: 0, low: 0, high: 1 };
  controller.respond('POST', '/api/judge-calibrations', { json: {
    host, judge_model: `gguf:${SHA}`, created_at_ms: 1,
    calibration: {
      identity: SHA, separated: true, matrix: { H: { H: 3 }, D: { D: 20 } }, labelled: 23, agreement: none, recall: {},
      refusal_agreement: none, unresolved: 0, eligible: false, reasons: ['class H has 3 of 20 labels'],
    },
  } });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await expect(panel(page)).toContainText('16 of 64 rows per side, screen split');
  await panel(page).getByRole('button', { name: 'Check calibration' }).click();
  await expect(panel(page)).toContainText('Still needed: H 17, S 20, V 20, M 20.');
});
