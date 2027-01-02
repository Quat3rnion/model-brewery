import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { revision, SHA, uuid } from './mock/scratch.mjs';

const wcag = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const list = {
  id: uuid(500),
  schema: 'brewery.rotation-list.v1',
  name: 'fixture list',
  source: 'org/model@abc',
  sha256: 'c'.repeat(64),
  source_sha256: 'd'.repeat(64),
  pairs: 2,
  created_at_ms: Date.UTC(2026, 0, 1),
};
const file = {
  name: 'rogue_edits.json',
  mimeType: 'application/json',
  buffer: Buffer.from('[["r", 0, [1, 2], 90.0]]\n'),
};
const panel = (page) => page.getByRole('region', { name: /^Revision/ });
const lists = (page) => page.getByRole('region', { name: 'Rotation lists' });

const openImport = (page) => lists(page).getByText('Import a list file', { exact: true }).click();
const importButton = (page) => lists(page).getByRole('button', { name: 'Import list' });
async function fill(page) {
  await lists(page).getByLabel('List file').setInputFiles(file);
  await lists(page).getByLabel('Name').fill('fixture list');
  await lists(page)
    .getByLabel(/^Source/)
    .fill('org/model@abc');
}

test('the operator imports a rotation list file', async ({ page, controller }) => {
  let stored = [];
  controller.respond('GET', '/api/scratch', { json: [] });
  controller.respond('GET', '/api/rotation-lists', () => ({ json: { rotation_lists: stored } }));
  controller.respond('POST', '/api/rotation-lists', () => {
    stored = [list];
    return { status: 201, json: list };
  });
  await controller.open(page, 'edits');
  await openImport(page);
  await expect(importButton(page)).toBeDisabled();
  await expect(lists(page).getByText('Select a list file.', { exact: false })).toBeVisible();
  await fill(page);
  await importButton(page).click();
  await expect(lists(page).getByRole('row', { name: /fixture list/ })).toContainText(
    'org/model@abc',
  );
  await expect(lists(page).getByRole('status')).toContainText('Imported fixture list: 2 pairs.');
  await expect(lists(page).getByLabel('Name')).toHaveValue('');
  await expect(lists(page).getByLabel('Operator token')).toHaveCount(0);
  const [sent] = controller.requests('POST', '/api/rotation-lists');
  expect(sent.search).toBe('?name=fixture+list&source=org%2Fmodel%40abc');
  expect(sent.headers.authorization).toBeUndefined();
  expect(sent.body).toEqual([['r', 0, [1, 2], 90]]);
  const { violations } = await new AxeBuilder({ page })
    .include('.rotation')
    .withTags(wcag)
    .analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
  ).toBeLessThanOrEqual(1);
});

test('a refused list file shows the reason and keeps the form', async ({ page, controller }) => {
  controller.respond('GET', '/api/scratch', { json: [] });
  controller.respond('POST', '/api/rotation-lists', {
    status: 400,
    json: {
      error: 'edit 0: only kind "r" (rotation) is supported, found "n"',
      code: 'invalid_request',
    },
  });
  await controller.open(page, 'edits');
  await openImport(page);
  await fill(page);
  await importButton(page).click();
  await expect(lists(page).getByRole('alert')).toContainText('only kind "r"');
  await expect(lists(page).getByLabel('Name')).toHaveValue('fixture list');
  await expect(lists(page).getByRole('row', { name: /fixture list/ })).toHaveCount(0);
});

test('an unused list is deleted after a confirmation; a used one says why not', async ({
  page,
  controller,
}) => {
  let stored = [list, { ...list, id: uuid(501), name: 'used list' }];
  controller.respond('GET', '/api/scratch', { json: [] });
  controller.respond('GET', '/api/rotation-lists', () => ({ json: { rotation_lists: stored } }));
  controller.respond('DELETE', `/api/rotation-lists/${uuid(501)}`, {
    status: 409,
    json: {
      error: 'a scratch revision or an active job uses this rotation list',
      code: 'conflict',
    },
  });
  controller.respond('DELETE', `/api/rotation-lists/${list.id}`, () => {
    stored = stored.slice(1);
    return { status: 204 };
  });
  await controller.open(page, 'edits');
  await lists(page).getByRole('button', { name: 'Delete used list' }).click();
  const confirm = lists(page).getByRole('group', { name: 'Confirm deletion of used list' });
  await expect(confirm.getByRole('button', { name: 'Keep list' })).toBeFocused();
  expect(controller.requests('DELETE')).toEqual([]);
  await confirm.getByRole('button', { name: 'Delete list' }).click();
  await expect(confirm.getByRole('alert')).toContainText('uses this rotation list');
  // A key press: Confirm ignores a quick second click where the first one was.
  await confirm.getByRole('button', { name: 'Keep list' }).press('Enter');
  await expect(confirm).toHaveCount(0);
  await lists(page).getByRole('button', { name: 'Delete fixture list' }).click();
  await lists(page).getByRole('button', { name: 'Delete list', exact: true }).click();
  await expect(lists(page).getByRole('row', { name: /fixture list/ })).toHaveCount(0);
  await expect(lists(page).getByRole('row', { name: /used list/ })).toBeVisible();
  const { violations } = await new AxeBuilder({ page })
    .include('.rotation')
    .withTags(wcag)
    .analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
  ).toBeLessThanOrEqual(1);
});

test('the operator applies a list to a revision and reads its provenance', async ({
  page,
  controller,
}) => {
  const rows = [revision(1)];
  const rotation = {
    list_id: list.id,
    list_sha256: list.sha256,
    source_sha256: list.source_sha256,
    name: list.name,
    source: list.source,
    layout: 'dense_mlp',
    pairs: 2,
  };
  const child = revision(2, {
    parent: uuid(1),
    method: 'rotate_neurons',
    provenance: { rotation },
  });
  controller.respond('GET', '/api/scratch', () => ({ json: rows }));
  controller.respond('GET', '/api/rotation-lists', { json: { rotation_lists: [list] } });
  controller.respond('POST', `/api/scratch/${uuid(1)}/rotate_neurons`, () => {
    rows.push(child);
    return { status: 201, json: child };
  });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).locator('summary', { hasText: 'Rotate neurons' }).click();
  const run = panel(page).getByRole('button', { name: 'Rotate neurons' });
  await expect(run).toBeDisabled();
  await panel(page).getByLabel('Rotation list').selectOption(list.id);
  await expect(panel(page).getByText('can weaken safeguards', { exact: false })).toBeVisible();
  await run.click();
  await panel(page)
    .getByRole('link', { name: `revision ${uuid(2).slice(0, 8)}` })
    .click();
  expect(
    controller.requests('POST', `/api/scratch/${uuid(1)}/rotate_neurons`).map((r) => r.body),
  ).toEqual([{ sha256: SHA, rotation_list_id: list.id, rotation_list_sha256: list.sha256 }]);
  await expect(panel(page)).toContainText('Rotate neurons');
  for (const text of [
    'fixture list',
    list.sha256,
    list.source_sha256,
    'org/model@abc',
    'Dense MLP',
  ]) {
    await expect(panel(page).getByText(text).first()).toBeVisible();
  }
});

test('a parent that cannot be rotated says why', async ({ page, controller }) => {
  controller.respond('GET', '/api/scratch', {
    json: [revision(1, { kind: 'scratch_hgn', method: 'ablate_direction' })],
  });
  controller.respond('GET', '/api/rotation-lists', { json: { rotation_lists: [list] } });
  await controller.open(page, `edits?rev=${uuid(1)}`);
  await panel(page).locator('summary', { hasText: 'Rotate neurons' }).click();
  await panel(page).getByLabel('Rotation list').selectOption(list.id);
  await expect(panel(page).getByRole('button', { name: 'Rotate neurons' })).toBeDisabled();
  await expect(
    panel(page).getByText('HGN weights cannot be rotated.', { exact: false }),
  ).toBeVisible();
  expect(controller.requests('POST')).toEqual([]);
});
