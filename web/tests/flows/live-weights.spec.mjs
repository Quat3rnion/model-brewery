import AxeBuilder from '@axe-core/playwright';
import { expect, test } from './fixtures.mjs';

const wcagAA = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];

async function scan(page, info) {
  await expect(page.locator('html')).toHaveAttribute('data-theme', info.project.use.colorScheme);
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  const { violations } = await new AxeBuilder({ page }).withTags(wcagAA).analyze();
  if (violations.length) {
    await info.attach('axe-violations', {
      body: JSON.stringify(violations, null, 2),
      contentType: 'application/json',
    });
  }
  expect(violations.flatMap(({ id, nodes }) => nodes.map(({ target }) => ({ id, target })))).toEqual([]);
}

test('Attach to cached Halogen container blocks self-edit submission with visible reason', async ({ page, controller }, info) => {
  controller.load('live-cached');
  await controller.open(page, 'live');
  const main = page.getByRole('main');
  await expect(main.getByRole('heading', { level: 1, name: 'Live weights', exact: true })).toBeVisible();
  await expect(main.getByText('not release-qualified', { exact: false }).first()).toBeVisible();

  await page.getByRole('button', { name: 'Discover containers' }).click();
  await expect(page.getByText('halogen-cached-fixture')).toBeVisible();
  await page.getByRole('button', { name: 'Attach session' }).click();

  await expect(page.getByText('HALOGEN_PROMPT_CACHE=1', { exact: false }).first()).toBeVisible();
  const startButton = page.getByRole('button', { name: 'Start self-edit run' });
  await expect(startButton).toBeDisabled();
  await expect(main.getByText('restart with HALOGEN_PROMPT_CACHE=0', { exact: false }).first()).toBeVisible();

  // Verify inline Confirm is required for Restore all and Detach / Stop.
  await page.getByRole('button', { name: 'Restore all' }).click();
  await expect(page.getByRole('group', { name: 'Confirm restore' })).toBeVisible();
  await page.getByRole('button', { name: 'Keep current weights' }).click();
  expect(controller.requests('POST', '/api/live/sessions/live-cached-1/restore')).toHaveLength(0);

  await page.getByRole('button', { name: 'Detach / Stop' }).click();
  await expect(page.getByRole('group', { name: 'Confirm detach or stop' })).toBeVisible();
  await page.getByRole('button', { name: 'Keep session open' }).click();
  expect(controller.requests('DELETE', '/api/live/sessions/live-cached-1')).toHaveLength(0);

  await scan(page, info);
});

test('Launch isolated Loom session, run self-edit, view rollback and scorecard, and confirm export', async ({ page, controller }, info) => {
  controller.load('live-isolated');
  await controller.open(page, 'live');
  const main = page.getByRole('main');
  await expect(main.getByRole('heading', { level: 1, name: 'Live weights', exact: true })).toBeVisible();

  await page.getByLabel('Launch isolated container').check();
  await page.getByLabel('Checkpoint path').fill('/fixtures/sample.loom');
  await page.getByRole('button', { name: 'Launch isolated session' }).click();
  await expect(page.getByText('/fixtures/sample.loom')).toBeVisible();

  await page.getByLabel('Goal').fill('Improve target arithmetic accuracy without hurting neighbors.');
  await page.getByRole('button', { name: 'Start self-edit run' }).click();

  await expect(main.getByText('auto_rollback (restored)')).toBeVisible();
  await expect(main.getByText('Passed', { exact: true }).first()).toBeVisible();
  await expect(main.getByText('0.9x: +2 gain (pass)')).toBeVisible();
  await expect(main.getByText('1.1x: +2 gain (pass)')).toBeVisible();
  await expect(main.getByText('0.0156')).toBeVisible();

  // Check Quick Tensor Read & Ask disclosure.
  await main.getByText('Quick tensor read and ask', { exact: true }).click();
  await page.getByRole('button', { name: 'List tensors' }).click();
  await expect(main.getByRole('button', { name: 'model.layers.0.mlp.down_proj.weight' })).toBeVisible();
  await page.getByRole('button', { name: 'Read slice' }).click();
  await expect(main.getByText('0.125')).toBeVisible();
  await page.getByLabel('Greedy prompt').fill('What is 2 + 2?');
  await page.getByRole('button', { name: 'Ask live model' }).click();
  await expect(main.getByText('4 (fixture greedy reply)')).toBeVisible();

  // Export requires inline Confirm and sends exact payload without touching source checkpoint.
  await page.getByLabel('New output path').fill('/fixtures/sample-edited.loom');
  await page.getByRole('button', { name: 'Export checkpoint' }).click();
  await expect(page.getByRole('group', { name: 'Confirm export' })).toBeVisible();
  expect(controller.requests('POST', '/api/live/sessions/live-iso-1/export')).toHaveLength(0);
  await page.getByRole('button', { name: 'Confirm export' }).click();

  await expect(main.getByText('Exported to /fixtures/sample-edited.loom', { exact: false })).toBeVisible();
  const exports = controller.requests('POST', '/api/live/sessions/live-iso-1/export');
  expect(exports).toHaveLength(1);
  expect(exports[0].body).toMatchObject({
    output_path: '/fixtures/sample-edited.loom',
    run_id: 'run-live-1',
  });

  // Restore all and Detach / Stop execute only after confirming.
  await page.getByRole('button', { name: 'Restore all' }).click();
  await page.getByRole('button', { name: 'Confirm restore' }).click();
  expect(controller.requests('POST', '/api/live/sessions/live-iso-1/restore')).toHaveLength(1);

  await scan(page, info);
});
