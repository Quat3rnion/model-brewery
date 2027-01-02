import { test, expect } from './fixtures.mjs';

const cancels = (controller) => controller.requests('POST', '/api/jobs/running-job/cancel');
const inside = (outer, x, y) =>
  x >= outer.x && x <= outer.x + outer.width && y >= outer.y && y <= outer.y + outer.height;

// The same control sits at the left edge, at the right edge and in the shell banner.
const places = [
  ['Jobs', 'queue', (page) => page.getByRole('main')],
  ['Job detail', 'jobs/running-job', (page) => page.getByRole('main')],
  ['Running jobs banner', 'library', (page) => page.getByRole('region', { name: 'Running jobs' })],
];
for (const [name, route, scope] of places) {
  test(`${name}: a double click on Cancel does not confirm`, async ({ page, controller }) => {
    controller.load('active-jobs');
    await controller.open(page, route);
    const trigger = scope(page).getByRole('button', { name: 'Cancel job running-job' });
    const box = await trigger.boundingBox();
    // Also try the edges of the trigger. The new buttons are wider than the old one.
    for (const x of [box.x + 3, box.x + box.width / 2, box.x + box.width - 3]) {
      await trigger.scrollIntoViewIfNeeded();
      const now = await trigger.boundingBox();
      const point = [now.x + (x - box.x), now.y + now.height / 2];
      await page.mouse.dblclick(...point);
      const group = scope(page).getByRole('group', { name: 'Confirm cancellation' });
      await expect(group).toBeVisible();
      expect(
        inside(await group.getByRole('button', { name: 'Confirm cancel' }).boundingBox(), ...point),
      ).toBe(false);
      await expect(group.getByRole('button', { name: 'Keep job' })).toBeFocused();
      await page.keyboard.press('Escape');
      await expect(trigger).toBeFocused();
    }
    expect(cancels(controller)).toHaveLength(0);
  });
}

test('The safe choice returns focus, and confirmation sends one request', async ({
  page,
  controller,
}) => {
  controller.load('active-jobs');
  await controller.open(page, 'queue');
  const main = page.getByRole('main');
  const trigger = main.getByRole('button', { name: 'Cancel job running-job' });
  await trigger.press('Enter');
  const keep = main.getByRole('button', { name: 'Keep job' });
  await expect(keep).toBeFocused();
  await expect(keep).toHaveAccessibleDescription('The job stops. Its partial output is not used.');
  await keep.press('Enter');
  await expect(trigger).toBeFocused();
  await trigger.press('Enter');
  await page.keyboard.press('Tab');
  await expect(main.getByRole('button', { name: 'Confirm cancel' })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(
    main
      .getByRole('listitem')
      .filter({ hasText: 'running-job' })
      .getByText('Waiting for the job to stop.'),
  ).toBeFocused();
  expect(cancels(controller)).toHaveLength(1);
});

test('A refused action keeps the choice open with its error', async ({ page, controller }) => {
  controller.load('active-jobs');
  controller.respond('POST', '/api/jobs/running-job/cancel', {
    status: 409,
    json: { error: 'The job already ended.' },
  });
  await controller.open(page, 'queue');
  const main = page.getByRole('main');
  await main.getByRole('button', { name: 'Cancel job running-job' }).click();
  await main.getByRole('button', { name: 'Confirm cancel' }).click();
  await expect(main.getByRole('alert')).toHaveText('The job already ended.');
  await expect(main.getByRole('button', { name: 'Confirm cancel' })).toBeFocused();
});

test('Focus goes to the page heading when the job ends under an open choice', async ({
  page,
  controller,
}) => {
  controller.load('active-jobs');
  await controller.open(page, 'jobs/running-job');
  const state = await (await page.request.get(`${controller.origin}/api/state`)).json();
  const main = page.getByRole('main');
  await main.getByRole('button', { name: 'Cancel job running-job' }).press('Enter');
  await expect(main.getByRole('button', { name: 'Keep job' })).toBeFocused();
  state.jobs.find((job) => job.id === 'running-job').state = 'failed';
  controller.respond('GET', '/api/state', { json: state });
  await expect(main.getByRole('group', { name: 'Confirm cancellation' })).toHaveCount(0);
  await expect(main.getByRole('heading', { level: 1 })).toBeFocused();
});

test('The dangerous choice stays away from the pointer in a narrow row at the end of the page', async ({
  page,
  controller,
}) => {
  await controller.open(page, 'library');
  await page.getByRole('button', { name: /^Fixture prompt/ }).click();
  const trigger = page.getByRole('button', { name: 'Delete prompt' });
  const group = page.getByRole('group', { name: 'Confirm prompt deletion' });
  for (const part of [0.05, 0.5, 0.95]) {
    await trigger.scrollIntoViewIfNeeded();
    const box = await trigger.boundingBox();
    const point = [box.x + box.width * part, box.y + box.height / 2];
    await page.mouse.dblclick(...point);
    await expect(group.getByRole('button', { name: 'Keep prompt' })).toBeFocused();
    expect(
      inside(await group.getByRole('button', { name: 'Delete prompt' }).boundingBox(), ...point),
    ).toBe(false);
    await page.keyboard.press('Escape');
    await expect(trigger).toBeFocused();
  }
  expect(controller.requests('DELETE', '/api/prompts/prompt-a')).toHaveLength(0);
});
