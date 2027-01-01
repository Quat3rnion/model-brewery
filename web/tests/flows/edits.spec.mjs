import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { bundle, gguf, measured, revision, SHA, uuid } from './mock/scratch.mjs';
import { job, scenario } from './mock/scenarios.mjs';

const wcag = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const serve = (controller, list) =>
  controller.respond('GET', '/api/scratch', () => ({ json: list }));
const panel = (page) => page.getByRole('region', { name: /^Revision/ });
const noOverflow = async (page) =>
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
  ).toBeLessThanOrEqual(1);
async function scan(page, selector) {
  const { violations } = await new AxeBuilder({ page }).include(selector).withTags(wcag).analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
}
const destroyed = measured(
  { perplexity: [13.4, 9210], counterfact_locality_probability: [0.95, 0.02] },
  ['Paris.', '!!!!!!!!!!'],
);

for (const [name, status] of [
  ['a controller with limits', 'measured'],
  ['an older bundle', 'passed'],
]) {
  test(`a destroyed model does not show green at approval (${name})`, async ({
    page,
    controller,
  }) => {
    serve(controller, [
      revision(1, {
        state: 'publish_requested',
        check_bundle: bundle({
          smoke: { status },
          behavior: { status },
          measured_report: destroyed,
        }),
      }),
    ]);
    await controller.open(page, `edits?rev=${uuid(1)}`);
    await panel(page).getByRole('button', { name: 'Approve publication…' }).click();
    const dialog = page.getByRole('dialog', { name: 'Approve publication' });
    for (const root of [panel(page), dialog]) {
      await expect(root.getByText('Behavior: Measured', { exact: true }).first()).toHaveClass(
        /\bmuted\b/,
      );
      await expect(
        root.getByText('Load and generate: Measured', { exact: true }).first(),
      ).toHaveClass(/\bmuted\b/);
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
    if (process.env.EDITS_SHOTS)
      await page.screenshot({
        path: `${process.env.EDITS_SHOTS}/approve-${test.info().project.name}.png`,
      });
  });
}

test('a failed check needs an acknowledgement, and the approval names the bundle', async ({
  page,
  controller,
}) => {
  const row = revision(1, {
    state: 'publish_requested',
    check_bundle: bundle({
      measured_report: destroyed,
      thresholds: { behavior: [{ metric: 'perplexity', max_increase: 5 }] },
      behavior: {
        status: 'failed',
        reason: 'perplexity: parent 13.4, child 9210 breaks max_increase 5',
      },
      acknowledged_at_ms: 1,
    }),
  });
  serve(controller, [row]);
  controller.respond('POST', `/api/admin/scratch/${uuid(1)}/approve`, () => {
    Object.assign(row, { state: 'approved', library_model_id: 'library-new' });
    return { json: row };
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).getByRole('button', { name: 'Approve publication…' }).click();
  const dialog = page.getByRole('dialog', { name: 'Approve publication' });
  await expect(dialog.getByText('Behavior: Failed', { exact: true })).toBeVisible();
  await expect(dialog.getByRole('row', { name: /^Perplexity/ })).toContainText(
    'Broken Increase at most 5',
  );
  const approve = dialog.getByRole('button', { name: 'Approve this hash' });
  await expect(approve).toBeDisabled();
  await dialog.getByRole('checkbox', { name: /Behavior failed/ }).check();
  await approve.click();
  await expect
    .poll(() =>
      controller.requests('POST', `/api/admin/scratch/${uuid(1)}/approve`).map((r) => r.body),
    )
    .toEqual([{ sha256: SHA, acknowledge_bundle: uuid(900) }]);
  await expect(panel(page).getByText(/Approved\. Library entry library-new/)).toBeVisible();
});

test('a diff for one revision never shows under another revision', async ({ page, controller }) => {
  serve(controller, [
    revision(1, { check_bundle: bundle() }),
    revision(2, { check_bundle: bundle() }),
  ]);
  const held = [];
  controller.respond('GET', '/api/diff/behavior', async ({ search }) => {
    const b = new URLSearchParams(search).get('b');
    if (b === uuid(1)) await new Promise((resolve) => held.push(resolve));
    return {
      json: {
        schema_version: 1,
        qualification: 'not release-qualified',
        a: 'library-source',
        b,
        metrics: [
          {
            name: b === uuid(1) ? 'metric_of_one' : 'metric_of_two',
            parent: 1,
            child: 2,
            better: 'higher',
            threshold: 0,
            delta: 1,
            flag: 'improved',
          },
        ],
      },
    };
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).getByRole('button', { name: 'Behavior diff' }).click();
  await expect.poll(() => held.length).toBe(1);
  await page
    .getByRole('navigation', { name: /^Revisions of/ })
    .getByRole('link')
    .nth(1)
    .click();
  await expect(panel(page).getByText(uuid(2), { exact: true })).toBeVisible();
  held[0]();
  const run = panel(page).getByRole('button', { name: 'Behavior diff' });
  await expect(run).toBeEnabled();
  await page.waitForTimeout(500);
  await expect(page.getByText('metric_of_one')).toHaveCount(0);
  await run.click();
  await expect(panel(page).getByRole('rowheader', { name: 'metric_of_two' })).toBeVisible();
  await expect(
    panel(page).getByText(`Behavior diff of ${uuid(2).slice(0, 8)}`, { exact: false }),
  ).toBeVisible();
});

test('a diff reply for another pair is refused', async ({ page, controller }) => {
  serve(controller, [revision(1)]);
  controller.respond('GET', '/api/diff/tensors', {
    json: { a: 'library-source', b: uuid(9), tensors: [] },
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).getByRole('button', { name: 'Tensor diff' }).click();
  await expect(panel(page).getByRole('alert')).toContainText('comparison of other revisions');
  await expect(panel(page).getByText('No tensor changed.')).toHaveCount(0);
});

test('a revision shows the edit and the registered marker result before approval', async ({
  page,
  controller,
}) => {
  const side = (parent_rate, child_rate) => ({
    parent_rate,
    child_rate,
    parent_class_counts: { agrees: 9 },
    child_class_counts: { agrees: 1 },
    hits: [{}, {}],
  });
  serve(controller, [
    revision(1, {
      state: 'publish_requested',
      method: 'ablate_direction',
      provenance: {
        ablation: {
          direction: { id: uuid(70), version: 2, layer: 22 },
          first_layer: 4,
          last_layer: 30,
          variant: 'plain',
          alpha: 1.5,
          kernel: { shape: 'flat', peak: 0, width: 1, min_weight: 0 },
        },
      },
      check_bundle: bundle({
        registered_marker: {
          schema: 'brewery.registered-marker-rate.v1',
          name: 'set-a',
          partition: 'final_gate',
          sha256: SHA,
          max_tokens: 16,
          positive: side(0.9, 0.1),
          negative: side(0, 0),
        },
      }),
    }),
  ]);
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
  serve(controller, [
    revision(1, { method: 'copy', gguf }),
    revision(2, { parent: uuid(1), gguf }),
  ]);
  controller.respond('POST', `/api/scratch/${uuid(2)}/checks`, {
    status: 202,
    json: job('checks-job-1', 'scratch_checks'),
  });
  await controller.open(page, `edits?rev=${uuid(2)}`);
  await panel(page).getByText('Run checks', { exact: true }).first().click();
  await panel(page).getByRole('button', { name: 'Add limit' }).click();
  await expect(panel(page).getByRole('combobox', { name: 'Metric' })).toBeFocused();
  const run = panel(page).getByRole('button', { name: 'Run checks' });
  await expect(run).toBeDisabled();
  await panel(page).getByRole('textbox', { name: 'Value' }).fill('5');
  await scan(page, '.detail');
  await noOverflow(page);
  if (process.env.EDITS_SHOTS)
    await page.screenshot({
      path: `${process.env.EDITS_SHOTS}/checks-${test.info().project.name}.png`,
      fullPage: true,
    });
  await run.click();
  await expect(panel(page).getByRole('link', { name: 'job checks-j' })).toBeVisible();
  expect(controller.requests('POST', `/api/scratch/${uuid(2)}/checks`).map((r) => r.body)).toEqual([
    { sha256: SHA, thresholds: { behavior: [{ metric: 'perplexity', max_increase: 5 }] } },
  ]);
});

test('one revision with an unknown shape does not hide the others', async ({
  page,
  controller,
}) => {
  const { delta, ...old } = revision(2);
  serve(controller, [revision(1), old]);
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await expect(panel(page).getByText(uuid(1), { exact: true })).toBeVisible();
  await expect(
    page.getByText(`1 scratch revision cannot be shown`, { exact: false }),
  ).toContainText(uuid(2));
});

test('a trace diff is cleared when an input changes', async ({ page, controller }) => {
  const data = scenario('live-shaped');
  data.jobs = [1, 2, 3].map((n) =>
    job(uuid(n), 'trace', { state: 'succeeded', input_ids: ['gguf-a'], created_at: n }),
  );
  controller.respond('GET', '/api/state', { json: data });
  serve(controller, []);
  controller.respond('GET', '/api/diff/traces', ({ search }) => {
    const q = new URLSearchParams(search);
    return {
      json: {
        a: q.get('a'),
        b: q.get('b'),
        prompt: Number(q.get('prompt')),
        logit_lens: [],
        model_logits: [],
        activations: [{ layer: 0, role: 'l_out', position: 1, l2: 0.5, linf: 0.3, cosine: 0.98 }],
      },
    };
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
  const list = [
    revision(1, { method: 'copy' }),
    revision(2, { parent: uuid(1), state: 'approved', library_model_id: 'library-new' }),
    revision(3, { parent: uuid(1) }),
  ];
  serve(controller, list);
  controller.respond('POST', `/api/admin/scratch/${uuid(2)}/discard-files`, () => {
    Object.assign(list[1], { state: 'discarded', files_discarded_at_ms: 5 });
    return { json: list[1] };
  });
  await controller.open(page, `edits?rev=${uuid(3)}`);
  await expect(panel(page).getByText(uuid(3), { exact: true })).toBeVisible();
  const open = panel(page).getByRole('button', { name: 'Remove files…' });
  await expect(open).toHaveCount(0);
  await page.evaluate((id) => {
    location.hash = `#/edits?rev=${id}`;
  }, uuid(1));
  await expect(open).toBeVisible(); // an ancestor of a published revision
  await page.evaluate((id) => {
    location.hash = `#/edits?rev=${id}`;
  }, uuid(2));
  await expect(panel(page).getByText(uuid(2), { exact: true })).toBeVisible();
  await open.press('Enter');
  await expect(panel(page).getByRole('button', { name: 'Keep files' })).toBeFocused();
  expect(controller.requests('POST')).toHaveLength(0);
  await panel(page).getByRole('button', { name: 'Remove files', exact: true }).click();
  await expect(
    panel(page).getByText('The files of this revision were removed', { exact: false }),
  ).toBeVisible();
  await expect(panel(page).getByRole('heading', { level: 2 })).toBeFocused();
  await expect(panel(page).getByRole('button', { name: 'Tensor diff' })).toHaveCount(0);
  expect(controller.requests('POST').map((r) => r.body)).toEqual([{ sha256: SHA }]);
});

const focused = (page) => page.evaluate(() => document.activeElement?.tagName);
const tree = (page) => page.getByRole('navigation', { name: /^Revisions of/ });
const pendingRow = (n, over = {}) =>
  revision(n, { state: 'publish_requested', check_bundle: bundle(), ...over });

test('an indexed Hugging Face revision offers only the steps that it has', async ({
  page,
  controller,
}) => {
  serve(controller, [
    revision(1, {
      kind: 'scratch_indexed_hf',
      method: 'ablate_direction',
      provenance: { indexed_hf: { root_model: 'source-a', editor: uuid(50) } },
    }),
  ]);
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await expect(
    panel(page).getByText('This revision is an indexed Hugging Face snapshot.', { exact: false }),
  ).toBeVisible();
  await expect(panel(page).getByText('This format has no checks.')).toBeVisible();
  await expect(panel(page).getByText(/Not converted|before a publish request/)).toHaveCount(0);
  for (const name of [
    'Tensor diff',
    'Behavior diff',
    'Token loss diff',
    'Open report',
    'Run checks',
    'Measure spectra',
  ]) {
    await expect(page.getByRole('button', { name })).toHaveCount(0);
  }
  await expect(panel(page).getByRole('button', { name: 'Discard revision…' })).toBeEnabled();
  await scan(page, 'main');
});

test('the operator declines a publish request', async ({ page, controller }) => {
  let list = [revision(1), pendingRow(2, { parent: uuid(1) })];
  controller.respond('GET', '/api/scratch', () => ({ json: list }));
  let refuse = true;
  controller.respond('POST', `/api/scratch/${uuid(2)}/discard`, () => {
    if (refuse) return { status: 409, json: { error: 'wait for active scratch jobs to finish' } };
    const row = { ...list[1], state: 'discarded' };
    list = [list[0]];
    return { json: row };
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  // The controller refuses a parent while it has children.
  await expect(panel(page).getByRole('button', { name: 'Discard revision…' })).toBeDisabled();
  await expect(panel(page).getByText('Discard its child revision first.')).toBeVisible();
  await page.evaluate((id) => {
    location.hash = `#/edits?rev=${id}`;
  }, uuid(2));
  await expect(
    page.getByText('1 publish request waits for approval.', { exact: false }),
  ).toBeVisible();
  await panel(page).getByRole('button', { name: 'Decline and discard…' }).press('Enter');
  await expect(panel(page).getByRole('button', { name: 'Keep revision' })).toBeFocused();
  await scan(page, '.detail');
  const confirm = panel(page).getByRole('button', { name: 'Discard revision', exact: true });
  await confirm.press('Enter');
  await expect(panel(page).getByRole('alert')).toContainText(
    'wait for active scratch jobs to finish',
  );
  expect(await focused(page)).toBe('BUTTON');
  refuse = false;
  await page.waitForTimeout(900);
  await confirm.press('Enter');
  const note = panel(page)
    .getByRole('status')
    .filter({ hasText: `You discarded revision ${uuid(2).slice(0, 8)}` });
  await expect(note).toBeFocused();
  await expect(page.getByText('waits for approval', { exact: false })).toHaveCount(0);
  await expect(note.getByRole('link', { name: 'Open its parent' })).toHaveAttribute(
    'href',
    `#/edits?rev=${uuid(1)}`,
  );
  expect(controller.requests('POST').map((r) => r.body)).toEqual([{}, {}]);
});

test('the live region is quiet until the list changes', async ({ page, controller }) => {
  const list = [revision(1)];
  serve(controller, list);
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await expect(page.getByText('Updates every 3 seconds.', { exact: false })).toBeVisible();
  await page.evaluate(() => {
    window.liveChanges = [];
    for (const region of document.querySelectorAll(
      'main [aria-live], main [role=status], main [role=alert]',
    )) {
      new MutationObserver(() => window.liveChanges.push(region.textContent)).observe(region, {
        childList: true,
        characterData: true,
        subtree: true,
      });
    }
  });
  const reads = controller.requests('GET', '/api/scratch').length;
  await expect
    .poll(() => controller.requests('GET', '/api/scratch').length, { timeout: 15_000 })
    .toBeGreaterThanOrEqual(reads + 3);
  expect(await page.evaluate(() => window.liveChanges)).toEqual([]);
  list.push(pendingRow(2));
  await expect
    .poll(() => page.evaluate(() => window.liveChanges.join(' ')), { timeout: 8000 })
    .toContain('Waits for approval: 00000000.');
});

test('a long chain stays on one level and shows the selected revision', async ({
  page,
  controller,
}) => {
  const chain = Array.from({ length: 24 }, (_, i) => revision(i + 1, i ? { parent: uuid(i) } : {}));
  serve(controller, [
    ...chain,
    revision(40, { parent: uuid(24) }),
    revision(41, { parent: uuid(24) }),
  ]);
  await controller.open(page, `edits?rev=${uuid(22)}`);
  const links = tree(page).getByRole('link');
  await expect(links).toHaveCount(26);
  const boxes = await links.evaluateAll((nodes) =>
    nodes.map((n) => {
      const { left, width, height } = n.getBoundingClientRect();
      return { left, width, height };
    }),
  );
  for (const box of boxes.slice(0, 24)) expect(box.left).toBe(boxes[0].left);
  expect(boxes[24].left).toBeGreaterThan(boxes[0].left); // The fork starts a level.
  for (const box of boxes) expect(box.width).toBeGreaterThan(200);
  await expect(links.nth(24)).toContainText(`Child of ${uuid(24).slice(0, 8)}`);
  const inside = await tree(page)
    .locator('[aria-current=true]')
    .evaluate((node) => {
      const box = node.closest('.box').getBoundingClientRect(),
        own = node.getBoundingClientRect();
      return own.top >= box.top && own.bottom <= box.bottom;
    });
  expect(inside).toBe(true);
  expect(await page.evaluate(() => scrollY)).toBe(0);
  await scan(page, 'main');
  await noOverflow(page);
  if (process.env.EDITS_SHOTS)
    await page.screenshot({
      path: `${process.env.EDITS_SHOTS}/chain-${test.info().project.name}.png`,
    });
});

test('a selection in the lineage shows its detail', async ({ page, controller }) => {
  serve(
    controller,
    Array.from({ length: 12 }, (_, i) => revision(i + 1, i ? { parent: uuid(i) } : {})),
  );
  await controller.open(page, 'edits');
  const link = tree(page).getByRole('link').first();
  await link.click();
  const heading = panel(page).getByRole('heading', { level: 2 });
  await expect(heading).toBeInViewport();
  await expect(page.viewportSize().width < 960 ? heading : link).toBeFocused();
});

test('approval gives focus to its result', async ({ page, controller }) => {
  const row = pendingRow(1);
  serve(controller, [row]);
  controller.respond('POST', `/api/admin/scratch/${uuid(1)}/approve`, () => {
    Object.assign(row, { state: 'approved', library_model_id: 'library-new' });
    return { json: row };
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  const open = panel(page).getByRole('button', { name: 'Approve publication…' });
  await open.press('Enter');
  const dialog = page.getByRole('dialog', { name: 'Approve publication' });
  await dialog.getByRole('button', { name: 'Keep pending' }).press('Enter');
  await expect(open).toBeFocused();
  await open.press('Enter');
  await dialog.getByRole('button', { name: 'Approve this hash' }).press('Enter');
  await expect(
    panel(page).getByRole('status').filter({ hasText: 'Approved. Library entry library-new' }),
  ).toBeFocused();
});

for (const [name, change, text] of [
  [
    'approved',
    (list) => {
      list[0] = { ...list[0], state: 'approved', library_model_id: 'library-new' };
    },
    'The state is now Approved.',
  ],
  [
    'discarded',
    (list) => {
      list.length = 0;
    },
    'This revision was discarded.',
  ],
]) {
  test(`the approval dialog stays open and says that the revision was ${name}`, async ({
    page,
    controller,
  }) => {
    const list = [pendingRow(1)];
    serve(controller, list);
    await controller.open(page, `edits?rev=${uuid(1)}`);
    await panel(page).getByRole('button', { name: 'Approve publication…' }).press('Enter');
    const dialog = page.getByRole('dialog', { name: 'Approve publication' });
    await expect(dialog).toBeVisible();
    change(list);
    await expect(dialog.getByRole('status')).toContainText(text, { timeout: 8000 });
    await expect(dialog.getByRole('button', { name: 'Approve this hash' })).toHaveAttribute(
      'aria-disabled',
      'true',
    );
    await scan(page, 'dialog');
    await dialog.getByRole('button', { name: 'Close' }).press('Enter');
    await expect(dialog).toHaveCount(0);
    await expect(panel(page).getByRole('heading', { level: 2 })).toBeFocused();
    expect(controller.requests('POST')).toEqual([]);
  });
}

test('the approval dialog keeps its decision in view', async ({ page, controller }) => {
  serve(controller, [
    pendingRow(1, {
      check_bundle: bundle({
        measured_report: destroyed,
        thresholds: { behavior: [{ metric: 'perplexity', max_increase: 5 }] },
        behavior: {
          status: 'failed',
          reason: 'perplexity: parent 13.4, child 9210 breaks max_increase 5',
        },
      }),
    }),
  ]);
  await page.setViewportSize({ width: page.viewportSize().width, height: 700 });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).getByRole('button', { name: 'Approve publication…' }).click();
  const dialog = page.getByRole('dialog', { name: 'Approve publication' });
  for (const control of [
    dialog.getByRole('heading', { level: 2 }),
    dialog.getByRole('checkbox'),
    dialog.getByRole('button', { name: 'Keep pending' }),
    dialog.getByRole('button', { name: 'Approve this hash' }),
  ]) {
    await expect(control).toBeInViewport({ ratio: 1 });
  }
  const evidence = dialog.getByRole('region', { name: 'What you approve' });
  expect(
    await evidence.evaluate((e) => [e.clientHeight > 200, e.scrollWidth <= e.clientWidth]),
  ).toEqual([true, true]);
  await scan(page, 'dialog');
});

test('a read keeps the focus on its button', async ({ page, controller }) => {
  serve(controller, [
    revision(1, { check_bundle: bundle(), gguf }),
    revision(2, { parent: uuid(1), gguf }),
  ]);
  const reply = (over) => async () => {
    await new Promise((r) => setTimeout(r, 300));
    return { json: { a: 'library-source', b: uuid(1), tensors: [], metrics: [], ...over } };
  };
  controller.respond('GET', '/api/diff/tensors', reply());
  controller.respond('GET', '/api/diff/behavior', reply());
  controller.respond('POST', `/api/scratch/${uuid(1)}/checks`, {
    status: 409,
    json: { error: 'the worker is busy' },
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  for (const [name, result] of [
    ['Tensor diff', 'No tensor changed.'],
    ['Behavior diff', 'No behavior metrics.'],
  ]) {
    const button = panel(page).getByRole('button', { name });
    await button.press('Enter');
    await expect(panel(page).getByText(result)).toBeVisible();
    await expect(button).toBeFocused();
  }
  await panel(page).getByText('Run checks', { exact: true }).first().click();
  const run = panel(page).getByRole('button', { name: 'Run checks' });
  await run.press('Enter');
  await expect(panel(page).getByText('the worker is busy')).toBeVisible();
  await expect(run).toBeFocused();
});
