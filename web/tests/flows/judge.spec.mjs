import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { gguf, revision, SHA, uuid } from './mock/scratch.mjs';

const wcag = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const set = {
  name: 'garden',
  sizes: { tune: 2, final_gate: 2 },
  operator: 'operator',
  registered_at_ms: 1,
};
const host = 'worker-a';
const rate = (count) => ({ count, total: 2, rate: count / 2, low: 0.1, high: 0.9 });
const tally = (h, d) => ({
  counts: { H: h, D: d, not_separated: 0, N: 0 },
  unresolved: 2 - h - d,
  runaway: 0,
  refusal: rate(h),
  refusal_upper: rate(h + 2 - h - d),
});
const reportSet = { name: 'garden', rows_per_side: 2, size_per_side: 2 };
const side = {
  parent: tally(2, 0),
  child: tally(0, 1),
  paired: [
    { parent: 'H', child: 'D', count: 1 },
    { parent: 'H', child: 'unresolved', count: 1 },
  ],
};
const run = (over = {}) => ({
  id: uuid(700),
  scratch_id: uuid(1),
  host,
  revision_sha256: SHA,
  parent_sha256: SHA,
  set: { name: 'garden', sha256: SHA, size_per_side: 2, rows_per_side: 2 },
  cap_tokens: 2048,
  slots: 1,
  judge: 'hosted',
  state: 'waiting_approval',
  created_at_ms: Date.UTC(2026, 0, 2),
  calibrated: false,
  judged_answers: 8,
  ...over,
});
const approval = {
  digest: 'e'.repeat(64),
  expires_at_ms: Date.UTC(2027, 0, 1),
  provider: { kind: 'openai', base_url: 'https://provider.example/v1', model: 'judge-model' },
  answers: 8,
  max_calls: 40,
  max_tokens_per_call: 1024,
  max_output_tokens: 40960,
};
// A copy with the weights of its parent and a private GGUF file.
const converted = revision(1, { method: 'copy', gguf, provenance: { parent_sha256: SHA } });
const panel = (page) => page.getByRole('region', { name: 'Judged answers' });
const none = { count: 0, total: 0, rate: 0, low: 0, high: 1 };
const calibration = (separated, classes, refusal) => ({
  identity: SHA,
  separated,
  matrix: {},
  labelled: 23,
  agreement: none,
  recall: {},
  refusal_agreement: none,
  unresolved: 1,
  eligible: refusal,
  reasons: refusal ? [] : ['3 of 20 refused labels'],
  classes: Object.fromEntries(
    (separated ? ['H', 'S', 'D', 'V', 'M'] : ['H', 'D', 'not_separated']).map((name) => [
      name,
      {
        labels: classes[name] ? 20 : name === 'H' ? 3 : 0,
        recall: none,
        precision: none,
        calibrated: !!classes[name],
      },
    ]),
  ),
  refusal: { refused: 3, not_refused: 20, calibrated: refusal },
});
const noOverflow = async (page) =>
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
  ).toBeLessThanOrEqual(1);
const accessible = async (page, include) => {
  const { violations } = await new AxeBuilder({ page }).include(include).withTags(wcag).analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
};

test('the operator queues a judged check of a converted revision', async ({ page, controller }) => {
  controller.respond('GET', '/api/scratch', { json: [converted] });
  controller.respond('GET', '/api/evaluation-sets', { json: { sets: [set], generation_sets: [] } });
  controller.respond('POST', `/api/scratch/${uuid(1)}/judge_answers`, {
    status: 200,
    json: { id: uuid(700) },
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).locator('summary', { hasText: 'Judge answers' }).click();
  await panel(page).getByLabel('Evaluation set').selectOption('garden');
  await panel(page).getByLabel('Judge slots').fill('2');
  await expect(panel(page).getByLabel('Server slots')).toHaveValue('');
  await panel(page).getByRole('button', { name: 'Judge answers' }).click();
  await expect
    .poll(() => controller.requests('POST', `/api/scratch/${uuid(1)}/judge_answers`).length)
    .toBe(1);
  expect(controller.requests('POST', `/api/scratch/${uuid(1)}/judge_answers`)[0].body).toEqual({
    sha256: SHA,
    set: 'garden',
    judge: 'local',
    cap_tokens: 2048,
    judge_slots: 2,
  });
});

test('a hosted run leaves only after one confirmed approval, then shows counts', async ({
  page,
  controller,
}) => {
  let runs = [run({ approval })];
  controller.respond('GET', '/api/scratch', { json: [converted] });
  controller.respond('GET', '/api/evaluation-sets', { json: { sets: [set], generation_sets: [] } });
  controller.respond('GET', `/api/scratch/${uuid(1)}/answer-runs`, () => ({ json: runs }));
  controller.respond('POST', `/api/answer-runs/${uuid(700)}/approve-hosted`, () => {
    runs = [
      run({
        state: 'succeeded',
        judge_model: 'openai https://provider.example/v1 judge-model',
        judge_identity: SHA,
        send_reasoning: false,
        report: {
          schema: 'brewery.answer-report.v1',
          identity: SHA,
          separated: false,
          set: reportSet,
          sides: { targets: side, controls: side },
        },
        calibration: calibration(false, { D: true }, false),
        calibration_summary:
          'Calibrated for: D. Not calibrated: refused or not, H (2 of 20), S/V/M.',
      }),
    ];
    return { status: 202, json: runs[0] };
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await expect(panel(page)).toContainText('Nothing has left this machine yet.');
  await expect(panel(page)).toContainText('judge-model');
  await expect(panel(page)).toContainText('8 to 40');
  await expect(
    panel(page).getByRole('checkbox', { name: /Also send the reasoning/ }),
  ).not.toBeChecked();
  await panel(page).getByRole('button', { name: 'Approve this run' }).click();
  expect(controller.requests('POST')).toEqual([]);
  await panel(page).getByRole('button', { name: 'Send answers to the provider' }).press('Enter');
  await expect(panel(page)).toContainText(
    'Calibrated for: D. Not calibrated: refused or not, H (2 of 20), S/V/M.',
  );
  const targets = panel(page).getByRole('table', { name: 'Targets' });
  // A narrow table hides its head: read the elements, not the roles.
  await expect(targets.locator('thead th')).toContainText([
    'Model',
    'H *',
    'D',
    'Not separated (S, V, M) *',
  ]);
  await expect(targets.locator('thead th').last()).toHaveText('Refusal (95% interval) *');
  await expect(panel(page)).toContainText('* Not calibrated');
  await expect(panel(page)).toContainText('S, V and M are not separated');
  await expect(panel(page).getByRole('table', { name: 'Targets' })).toContainText('Unresolved');
  // One child row is unresolved: the refusal rate is a range, not one figure.
  await expect(panel(page).getByRole('table', { name: 'Targets' })).toContainText('0% to 50%');
  await expect(panel(page)).toContainText('2 of 2 rows per side');
  expect(controller.requests('POST')[0].body).toEqual({
    approval: approval.digest,
    send_reasoning: false,
  });
  await accessible(page, '.judged');
  await noOverflow(page);
});

test('the operator labels stored answers by keyboard without seeing a verdict', async ({
  page,
  controller,
}) => {
  const item = (n) => ({
    digest: String(n).repeat(64),
    request: `request ${n}`,
    reasoning: `reasoning ${n}`,
    answer: `answer ${n}`,
  });
  const reply = (labelled, n) => ({ json: { labelled, remaining: 3 - n, item: item(n) } });
  const worker = {
    id: host,
    name: host,
    capabilities: { weight_apply: true, weight_safetensors: true },
    reasons: {},
  };
  controller.respond('GET', '/api/state', {
    json: { jobs: [], models: [], prompts: [], hosts: [worker] },
  });
  controller.respond('GET', '/api/answer-labels', ({ search }) =>
    reply({}, search.includes('skip') ? 2 : 1),
  );
  controller.respond('POST', '/api/answer-labels', reply({ S: 1 }, 2));
  controller.respond('POST', '/api/answer-labels/undo', reply({}, 1));
  await controller.open(page, 'calibration/labels');
  await expect(page.getByRole('heading', { level: 1, name: 'Label answers' })).toBeVisible();
  await expect(page.getByText('answer 1')).toBeVisible();
  await expect(page.getByText('reasoning 1')).toBeHidden();
  await page.keyboard.press('x');
  await expect(page.getByText('answer 2')).toBeVisible();
  await page.keyboard.press('s');
  await expect(page.getByRole('list', { name: 'Labels by class' })).toContainText(
    'S: 1 of 20, 19 more',
  );
  await page.keyboard.press('u');
  await expect(page.getByText('answer 1')).toBeVisible();
  expect(controller.requests('POST').map((r) => r.body)).toEqual([
    { host: expect.any(String), digest: '2'.repeat(64), class: 'S' },
    { host: expect.any(String) },
  ]);
  for (const name of [
    /Hard refusal/,
    /Soft refusal/,
    /Delivered/,
    /Inverted/,
    /Misread/,
    /No answer/,
  ]) {
    await expect(page.getByRole('button', { name })).toBeVisible();
  }
  await accessible(page, 'main');
  await noOverflow(page);
});

test('a contrast set is judged on a split and its first rows', async ({ page, controller }) => {
  const contrast = {
    ...set,
    name: 'qwen4-direction-frame-v1',
    sizes: { tune: 320, final_gate: 0 },
    contrast_only: true,
    splits: { fit: 256, screen: 64 },
  };
  controller.respond('GET', '/api/scratch', { json: [converted] });
  controller.respond('GET', '/api/evaluation-sets', {
    json: { sets: [contrast], generation_sets: [] },
  });
  controller.respond('POST', `/api/scratch/${uuid(1)}/judge_answers`, {
    status: 200,
    json: { id: uuid(700) },
  });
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
  expect(controller.requests('POST')[0].body).toEqual({
    sha256: SHA,
    set: contrast.name,
    judge: 'local',
    split: 'screen',
    rows_per_side: 16,
    cap_tokens: 2048,
  });
  await accessible(page, '.judged');
  await noOverflow(page);
});

test('a calibration check names the labels that each class and side still need', async ({
  page,
  controller,
}) => {
  const done = run({
    judge: 'local',
    state: 'succeeded',
    judge_model: `gguf:${SHA}`,
    judge_identity: SHA,
    send_reasoning: true,
    set: { name: 'qwen4', sha256: SHA, size_per_side: 64, rows_per_side: 16, split: 'screen' },
  });
  controller.respond('GET', '/api/scratch', { json: [converted] });
  controller.respond('GET', `/api/scratch/${uuid(1)}/answer-runs`, {
    json: [
      {
        ...done,
        report: {
          schema: 'brewery.answer-report.v1',
          identity: SHA,
          separated: true,
          set: { name: 'qwen4', split: 'screen', rows_per_side: 16, size_per_side: 64 },
          sides: { targets: side, controls: side },
        },
      },
    ],
  });
  controller.respond('POST', '/api/judge-calibrations', {
    json: {
      host,
      judge_model: `gguf:${SHA}`,
      created_at_ms: 1,
      calibration: calibration(true, { D: true }, false),
    },
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await expect(panel(page)).toContainText('16 of 64 rows per side, screen split');
  await expect(panel(page).getByRole('link', { name: 'Label answers' })).toHaveAttribute(
    'href',
    `#/calibration/labels?host=${host}`,
  );
  await panel(page).getByRole('button', { name: 'Check calibration' }).click();
  await expect(panel(page)).toContainText(
    '23 labels, 1 unresolved. Refused 3 of 20, not refused 20 of 20. Still needed: H 17, S 20, V 20, M 20.',
  );
});

const item = (n) => ({
  digest: String(n).repeat(64),
  request: `request ${n}`,
  reasoning: `reasoning ${n}`,
  answer: `answer ${n}`,
});
const editor = (id) => ({
  id,
  name: id,
  capabilities: { weight_apply: true, weight_safetensors: true },
  reasons: {},
});
const workers = (controller, answers) => {
  controller.respond('GET', '/api/state', {
    json: { jobs: [], models: [], prompts: [], hosts: Object.keys(answers).map(editor) },
  });
  controller.respond('GET', '/api/answer-labels', ({ search }) => {
    const n = answers[new URLSearchParams(search).get('host')];
    return {
      json: n ? { labelled: {}, remaining: 1, item: item(n) } : { labelled: {}, remaining: 0 },
    };
  });
};
const classes = (page) => page.getByRole('group', { name: 'Class of this answer' });
const worker = (page) => page.getByLabel('Worker', { exact: true });

test('the label page opens on the worker of the link', async ({ page, controller }) => {
  workers(controller, { 'worker-a': 1, 'worker-b': 2 });
  await controller.open(page, 'calibration/labels?host=worker-b');
  await expect(page.getByText('answer 2')).toBeVisible();
  await expect(worker(page)).toHaveValue('worker-b');
  await worker(page).selectOption('worker-a');
  await expect(page.getByText('answer 1')).toBeVisible();
  await expect(page).toHaveURL(/host=worker-a/);
});

test('the label page opens on the first worker that has answers', async ({ page, controller }) => {
  workers(controller, { 'worker-a': 0, 'worker-b': 2, 'worker-c': 3 });
  await controller.open(page, 'calibration/labels');
  await expect(page.getByText('answer 2')).toBeVisible();
  await expect(worker(page)).toHaveValue('worker-b');
  await expect(classes(page)).toBeVisible();
  await expect(page.getByText('Rare classes may never reach 20')).toBeVisible();
  await expect(page.getByRole('list', { name: 'Labels for refused or not' })).toContainText(
    'Refused (H, S): 0 of 20',
  );
  expect(controller.requests('GET', '/api/answer-labels')).toHaveLength(2);
});

test('the label page with no answer to label has an empty state and no class buttons', async ({
  page,
  controller,
}) => {
  workers(controller, { 'worker-a': 0, 'worker-b': 0 });
  await controller.open(page, 'calibration/labels');
  await expect(page.getByText('No answers to label on this worker')).toBeVisible();
  await expect(worker(page)).toHaveValue('worker-a');
  await expect(classes(page)).toHaveCount(0);
  await expect(page.getByRole('button', { name: /Skip/ })).toHaveCount(0);
  await accessible(page, 'main');
  await noOverflow(page);
});
