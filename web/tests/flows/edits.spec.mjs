import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { bundle, gguf, measured, revision, SHA, uuid } from './mock/scratch.mjs';
import { job, scenario } from './mock/scenarios.mjs';

const wcag = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const serve = (controller, list) => controller.respond('GET', '/api/scratch', () => ({ json: list }));
const panel = (page) => page.getByRole('region', { name: /^Revision/ });
const noOverflow = async (page) => expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1);
async function scan(page, selector) {
  const { violations } = await new AxeBuilder({ page }).include(selector).withTags(wcag).analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map(n => n.target) }))).toEqual([]);
}
const destroyed = measured({ perplexity: [13.4, 9210], counterfact_locality_probability: [0.95, 0.02] }, ['Paris.', '!!!!!!!!!!']);

for (const [name, status] of [['a controller with limits', 'measured'], ['an older bundle', 'passed']]) {
  test(`a destroyed model does not show green at approval (${name})`, async ({ page, controller }) => {
    serve(controller, [revision(1, { state: 'publish_requested', check_bundle: bundle({ smoke: { status }, behavior: { status }, measured_report: destroyed }) })]);
    await controller.open(page, `edits?rev=${uuid(1)}`);
    await panel(page).getByRole('button', { name: 'Approve publication…' }).click();
    const dialog = page.getByRole('dialog', { name: 'Approve publication' });
    for (const root of [panel(page), dialog]) {
      await expect(root.getByText('Behavior: Measured', { exact: true }).first()).toHaveClass(/\bmuted\b/);
      await expect(root.getByText('Load and generate: Measured', { exact: true }).first()).toHaveClass(/\bmuted\b/);
      await expect(root.getByText(/(Behavior|Load and generate): Passed/)).toHaveCount(0);
      const row = root.getByRole('row', { name: /^Perplexity/ }).first();
      await expect(row).toContainText('13.4');
      await expect(row).toContainText('9210');
      await expect(row).toContainText('Worse (lower is better)');
      await expect(root.getByText('!!!!!!!!!!').first()).toBeVisible();
    }
    await expect(dialog.getByText('Measured is not a pass.', { exact: false })).toBeVisible();
    await scan(page, 'dialog');
    await noOverflow(page);
    if (process.env.EDITS_SHOTS) await page.screenshot({ path: `${process.env.EDITS_SHOTS}/approve-${test.info().project.name}.png` });
  });
}

test('a failed check needs an acknowledgement, and the approval names the bundle', async ({ page, controller }) => {
  const row = revision(1, { state: 'publish_requested', check_bundle: bundle({
    measured_report: destroyed, thresholds: { behavior: [{ metric: 'perplexity', max_increase: 5 }] },
    behavior: { status: 'failed', reason: 'perplexity: parent 13.4, child 9210 breaks max_increase 5' }, acknowledged_at_ms: 1,
  }) });
  serve(controller, [row]);
  controller.respond('POST', `/api/admin/scratch/${uuid(1)}/approve`, () => {
    Object.assign(row, { state: 'approved', library_model_id: 'library-new' });
    return { json: row };
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).getByRole('button', { name: 'Approve publication…' }).click();
  const dialog = page.getByRole('dialog', { name: 'Approve publication' });
  await expect(dialog.getByText('Behavior: Failed', { exact: true })).toBeVisible();
  await expect(dialog.getByRole('row', { name: /^Perplexity/ })).toContainText('Broken Increase at most 5');
  const approve = dialog.getByRole('button', { name: 'Approve this hash' });
  await expect(approve).toBeDisabled();
  await dialog.getByRole('checkbox', { name: /Behavior failed/ }).check();
  await approve.click();
  await expect.poll(() => controller.requests('POST', `/api/admin/scratch/${uuid(1)}/approve`).map(r => r.body))
    .toEqual([{ sha256: SHA, acknowledge_bundle: uuid(900) }]);
  await expect(panel(page).getByText(/Approved\. Library entry library-new/)).toBeVisible();
});

test('a diff for one revision never shows under another revision', async ({ page, controller }) => {
  serve(controller, [revision(1, { check_bundle: bundle() }), revision(2, { check_bundle: bundle() })]);
  const held = [];
  controller.respond('GET', '/api/diff/behavior', async ({ search }) => {
    const b = new URLSearchParams(search).get('b');
    if (b === uuid(1)) await new Promise(resolve => held.push(resolve));
    return { json: { schema_version: 1, qualification: 'not release-qualified', a: 'library-source', b,
      metrics: [{ name: b === uuid(1) ? 'metric_of_one' : 'metric_of_two', parent: 1, child: 2, better: 'higher', threshold: 0, delta: 1, flag: 'improved' }] } };
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).getByRole('button', { name: 'Behavior diff' }).click();
  await expect.poll(() => held.length).toBe(1);
  await page.getByRole('navigation', { name: /^Revisions of/ }).getByRole('link').nth(1).click();
  await expect(panel(page).getByText(uuid(2), { exact: true })).toBeVisible();
  held[0]();
  const run = panel(page).getByRole('button', { name: 'Behavior diff' });
  await expect(run).toBeEnabled();
  await page.waitForTimeout(500);
  await expect(page.getByText('metric_of_one')).toHaveCount(0);
  await run.click();
  await expect(panel(page).getByRole('rowheader', { name: 'metric_of_two' })).toBeVisible();
  await expect(panel(page).getByText(`Behavior diff of ${uuid(2).slice(0, 8)}`, { exact: false })).toBeVisible();
});

test('a diff reply for another pair is refused', async ({ page, controller }) => {
  serve(controller, [revision(1)]);
  controller.respond('GET', '/api/diff/tensors', { json: { a: 'library-source', b: uuid(9), tensors: [] } });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).getByRole('button', { name: 'Tensor diff' }).click();
  await expect(panel(page).getByRole('alert')).toContainText('comparison of other revisions');
  await expect(panel(page).getByText('No tensor changed.')).toHaveCount(0);
});

test('a revision shows the edit and the registered marker result before approval', async ({ page, controller }) => {
  const side = (parent_rate, child_rate) => ({ parent_rate, child_rate, parent_class_counts: { agrees: 9 }, child_class_counts: { agrees: 1 }, hits: [{}, {}] });
  serve(controller, [revision(1, { state: 'publish_requested', method: 'ablate_direction', provenance: { ablation: {
    direction: { id: uuid(70), version: 2, layer: 22 }, first_layer: 4, last_layer: 30, variant: 'plain', alpha: 1.5,
    kernel: { shape: 'flat', peak: 0, width: 1, min_weight: 0 } } },
  check_bundle: bundle({ registered_marker: { schema: 'brewery.registered-marker-rate.v1', name: 'set-a', partition: 'final_gate', sha256: SHA, max_tokens: 16,
    positive: side(0.9, 0.1), negative: side(0, 0) } }) })]);
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await expect(panel(page)).toContainText('fitted at layer 22');
  await expect(panel(page)).toContainText('4 to 30');
  await panel(page).getByRole('button', { name: 'Approve publication…' }).click();
  const dialog = page.getByRole('dialog', { name: 'Approve publication' });
  await expect(dialog).toContainText('Ablate direction, 1 tensor changed.');
  await expect(dialog.getByRole('row', { name: /^Positive prompts/ })).toContainText('90.00%');
  await expect(dialog.getByText('Registered marker check: set-a, final gate')).toBeVisible();
});

test('the operator runs checks with limits', async ({ page, controller }) => {
  serve(controller, [revision(1, { method: 'copy', gguf }), revision(2, { parent: uuid(1), gguf })]);
  controller.respond('POST', `/api/scratch/${uuid(2)}/checks`, { status: 202, json: job('checks-job-1', 'scratch_checks') });
  await controller.open(page, `edits?rev=${uuid(2)}`);
  await panel(page).getByText('Run checks', { exact: true }).first().click();
  await panel(page).getByRole('button', { name: 'Add limit' }).click();
  await expect(panel(page).getByRole('combobox', { name: 'Metric' })).toBeFocused();
  const run = panel(page).getByRole('button', { name: 'Run checks' });
  await expect(run).toBeDisabled();
  await panel(page).getByRole('textbox', { name: 'Value' }).fill('5');
  await scan(page, '.detail');
  await noOverflow(page);
  if (process.env.EDITS_SHOTS) await page.screenshot({ path: `${process.env.EDITS_SHOTS}/checks-${test.info().project.name}.png`, fullPage: true });
  await run.click();
  await expect(panel(page).getByRole('link', { name: 'job checks-j' })).toBeVisible();
  expect(controller.requests('POST', `/api/scratch/${uuid(2)}/checks`).map(r => r.body))
    .toEqual([{ sha256: SHA, thresholds: { behavior: [{ metric: 'perplexity', max_increase: 5 }] } }]);
});

test('one revision with an unknown shape does not hide the others', async ({ page, controller }) => {
  const { delta, ...old } = revision(2);
  serve(controller, [revision(1), old]);
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await expect(panel(page).getByText(uuid(1), { exact: true })).toBeVisible();
  await expect(page.getByText(`1 scratch revision cannot be shown`, { exact: false })).toContainText(uuid(2));
});

test('a trace diff is cleared when an input changes', async ({ page, controller }) => {
  const data = scenario('live-shaped');
  data.jobs = [1, 2, 3].map(n => job(uuid(n), 'trace', { state: 'succeeded', input_ids: ['gguf-a'], created_at: n }));
  controller.respond('GET', '/api/state', { json: data });
  serve(controller, []);
  controller.respond('GET', '/api/diff/traces', ({ search }) => {
    const q = new URLSearchParams(search);
    return { json: { a: q.get('a'), b: q.get('b'), prompt: Number(q.get('prompt')), logit_lens: [], model_logits: [],
      activations: [{ layer: 0, role: 'l_out', position: 1, l2: 0.5, linf: 0.3, cosine: 0.98 }] } };
  });
  await controller.open(page, 'edits');
  await page.getByLabel('Trace A').selectOption(uuid(1));
  await page.getByLabel('Trace B').selectOption(uuid(2));
  await page.getByRole('button', { name: 'Compare traces' }).click();
  await expect(page.getByRole('cell', { name: 'l_out' })).toBeVisible();
  expect(controller.requests('GET', '/api/diff/traces')[0].search).toContain('prompt=0');
  await page.getByLabel('Trace B').selectOption(uuid(3));
  await expect(page.getByRole('cell', { name: 'l_out' })).toHaveCount(0);
});

test('the operator removes the files of published revisions only', async ({ page, controller }) => {
  const list = [revision(1, { method: 'copy' }), revision(2, { parent: uuid(1), state: 'approved', library_model_id: 'library-new' }), revision(3, { parent: uuid(1) })];
  serve(controller, list);
  controller.respond('POST', `/api/admin/scratch/${uuid(2)}/discard-files`, () => {
    Object.assign(list[1], { state: 'discarded', files_discarded_at_ms: 5 });
    return { json: list[1] };
  });
  await controller.open(page, `edits?rev=${uuid(3)}`);
  await expect(panel(page).getByText(uuid(3), { exact: true })).toBeVisible();
  const open = panel(page).getByRole('button', { name: 'Remove files…' });
  await expect(open).toHaveCount(0);
  await page.evaluate(id => { location.hash = `#/edits?rev=${id}`; }, uuid(1));
  await expect(open).toBeVisible(); // an ancestor of a published revision
  await page.evaluate(id => { location.hash = `#/edits?rev=${id}`; }, uuid(2));
  await expect(panel(page).getByText(uuid(2), { exact: true })).toBeVisible();
  await open.press('Enter');
  await expect(panel(page).getByRole('button', { name: 'Keep files' })).toBeFocused();
  expect(controller.requests('POST')).toHaveLength(0);
  await panel(page).getByRole('button', { name: 'Remove files', exact: true }).click();
  await expect(panel(page).getByText('The files of this revision were removed', { exact: false })).toBeVisible();
  await expect(panel(page).getByRole('button', { name: 'Tensor diff' })).toHaveCount(0);
  expect(controller.requests('POST').map(r => r.body)).toEqual([{ sha256: SHA }]);
});
