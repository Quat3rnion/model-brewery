import { test, expect } from './fixtures.mjs';
import { adminState } from './mock/settings.mjs';

test('a saved denial for an uninstalled job can be kept or removed', async ({
  page,
  controller,
}) => {
  const state = adminState();
  const host = state.hosts[0];
  host.disabled_jobs = ['generate'];
  controller.respond('GET', '/api/admin/state', { json: state });
  controller.respond('POST', '/api/admin/actions', ({ body }) => {
    host.paused = body.paused;
    host.disabled_jobs = body.disabled_jobs;
    host.revision++;
    return { json: state };
  });

  await controller.open(page, 'settings/infrastructure?host=worker-a&section=policy');
  const generation = page.getByRole('checkbox', { name: 'Generation' });
  const review = page.getByRole('button', { name: 'Review admission changes' });
  const confirm = page.getByRole('button', { name: 'Confirm admission policy' });
  await expect(generation).toBeChecked();
  await expect(page.getByText('Not installed', { exact: true })).toBeVisible();

  await page.getByRole('checkbox', { name: 'Pause new work' }).check();
  await review.click();
  await confirm.click();
  await expect(page.getByText('revision 2', { exact: false })).toBeVisible();
  await expect(generation).toBeChecked();

  await generation.uncheck();
  await review.click();
  await confirm.click();
  await expect(generation).toHaveCount(0);
  expect(
    controller.requests('POST', '/api/admin/actions').map(({ body }) => body.disabled_jobs),
  ).toEqual([['generate'], []]);
});
