import { test, expect } from './fixtures.mjs';
import { detail, job, scenario } from './mock/scenarios.mjs';

const SECTIONS = [
  'Library',
  'Jobs',
  'Transfers',
  'Compare',
  'Trace',
  'Edits',
  'Abliteration',
  'Agent',
  'Findings',
  'Convert',
  'Flows',
  'Evaluate',
  'Benchmarks',
  'Calibration',
  'Settings',
];
const nav = (page) => page.getByRole('navigation', { name: 'Sections' });
const poll = (page) => page.evaluate(() => window.dispatchEvent(new Event('online')));

function history(controller, count = 60) {
  const data = scenario('live-shaped');
  const time = Date.UTC(2026, 0, 2);
  data.jobs = [
    ...Array.from({ length: count }, (_, i) =>
      detail(
        job(`old-${i}`, i % 2 ? 'verify' : 'transfer', {
          input_ids: ['gguf-a'],
          state: i === 10 ? 'failed' : 'succeeded',
          error: i === 10 ? 'Checksum mismatch' : undefined,
          created_at: time + i,
          finished_at: time + i,
        }),
      ),
    ),
    detail(
      job('q-first', 'verify', {
        input_ids: ['bundle-a'],
        progress: 'Waiting for the compute slot',
        created_at: time + 100,
      }),
    ),
    detail(
      job('now', 'inspect', { input_ids: ['source-a'], state: 'running', created_at: time + 90 }),
    ),
    detail(
      job('q-second', 'compare', {
        input_ids: ['gguf-a', 'gguf-b'],
        host: 'worker-b',
        progress: 'Waiting for the compute slot',
        created_at: time + 101,
      }),
    ),
  ];
  controller.respond('GET', '/api/state', () => ({ json: data }));
  for (const row of data.jobs) controller.respond('GET', `/api/jobs/${row.id}`, { json: row });
  return data;
}

test('Each section is in the window at each width, and the current one is marked', async ({
  page,
  controller,
}, info) => {
  const widths =
    info.project.use.viewport.width === 390
      ? [320, 390, 640]
      : [761, 860, 1024, 1121, 1280, 1366, 1440, 1561, 1920];
  await controller.open(page, 'settings');
  for (const width of widths) {
    await page.setViewportSize({ width, height: 900 });
    for (const name of SECTIONS) {
      await expect(
        nav(page).getByRole('link', { name: new RegExp(`^${name}`) }),
        `${name} at ${width}`,
      ).toBeInViewport({ ratio: 1 });
    }
    await expect(nav(page).locator('[aria-current="page"]')).toHaveText('Settings');
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
      `overflow at ${width}`,
    ).toBeLessThanOrEqual(width);
  }
});

test('The sections stay in view on a scrolled page from 1121 px', async ({
  page,
  controller,
}, info) => {
  test.skip(info.project.use.viewport.width === 390, 'The header scrolls away on a phone.');
  history(controller);
  await controller.open(page, 'queue');
  await expect(page.locator('#queue-job-old-0')).toBeAttached();
  await page.evaluate(() => window.scrollTo(0, 2000));
  await expect(nav(page).getByRole('link', { name: /^Jobs/ })).toBeInViewport({ ratio: 1 });
  await expect(nav(page).getByRole('link', { name: 'Settings' })).toBeInViewport({ ratio: 1 });
});

test('A lost connection stays visible on a scrolled page, with the time of the last state', async ({
  page,
  controller,
}) => {
  history(controller);
  await controller.open(page, 'queue');
  await expect(page.locator('#queue-job-old-0')).toBeAttached();
  await page.evaluate(() => window.scrollTo(0, 2000));
  controller.respond('GET', '/api/state', { status: 502, json: { error: 'No answer' } });
  await poll(page);
  const alert = page.getByRole('alert').filter({ hasText: 'The controller disconnected.' });
  await expect(alert).toBeInViewport({ ratio: 1 });
  await expect(alert).toContainText(/state from \d+:\d\d/);
  await expect(page.getByRole('banner').getByText(/^Last update \d+:\d\d/)).toBeAttached();
});

test('A proxy error page is not printed as source', async ({ page, controller }) => {
  await page.route('**/api/state', (route) =>
    route.fulfill({
      status: 502,
      contentType: 'text/html',
      body: '<!doctype html><title>Bad gateway</title>',
    }),
  );
  await controller.open(page, 'library');
  await expect(
    page.getByText('The gateway answered with HTTP 502.', { exact: false }),
  ).toBeVisible();
  await expect(page.getByText('doctype', { exact: false })).toHaveCount(0);
});

test('Jobs lists running work, then the queue in start order, without a bar for a waiting job', async ({
  page,
  controller,
}) => {
  history(controller);
  await controller.open(page, 'queue');
  const rows = page.getByRole('main').getByRole('listitem');
  await expect(rows.nth(0)).toContainText('now');
  await expect(rows.nth(1)).toContainText('q-first');
  await expect(rows.nth(1)).toContainText('Next in the queue');
  await expect(rows.nth(2)).toContainText('2nd in the queue');
  await expect(rows.nth(3)).toContainText('old-59');
  await expect(rows.nth(1).getByRole('progressbar')).toHaveCount(0);
  // Motion is reduced here. Unknown progress must not stop at a part of the track.
  const bar = rows.nth(0).getByRole('progressbar');
  expect(
    await bar.evaluate(
      (el) => el.firstElementChild.getBoundingClientRect().width / el.getBoundingClientRect().width,
    ),
  ).toBeCloseTo(1);
  await controller.open(page, 'jobs/q-second');
  await expect(page.getByText('2nd in the queue.', { exact: false })).toBeVisible();
});

test('Jobs filters by failure, host and text, and an empty result offers all jobs', async ({
  page,
  controller,
}) => {
  history(controller);
  await controller.open(page, 'queue');
  const main = page.getByRole('main');
  await main.getByRole('button', { name: /^Failed 1$/ }).click();
  await expect(main.getByRole('listitem')).toHaveCount(1);
  await expect(main.getByText('Checksum mismatch')).toBeVisible();
  await main.getByRole('button', { name: /^All/ }).click();
  await main.getByRole('combobox', { name: 'Host' }).selectOption('worker-b');
  await expect(main.getByRole('listitem')).toHaveCount(1);
  await main.getByRole('searchbox', { name: /Filter jobs/ }).fill('checksum');
  await expect(main.getByText('No job matches these filters.')).toBeVisible();
  await main.getByRole('button', { name: 'Show all jobs' }).press('Enter');
  await expect(main.getByRole('listitem')).toHaveCount(63);
  await expect(main.getByRole('heading', { level: 1 })).toBeFocused();
});

test('Back returns to the filters, the scroll position and the job that was open', async ({
  page,
  controller,
}) => {
  const data = history(controller);
  await controller.open(page, 'queue');
  await page.getByRole('combobox', { name: 'Job kind' }).selectOption('verify');
  const link = page.locator('#queue-job-old-15');
  await link.scrollIntoViewIfNeeded();
  // The click itself can scroll, so read the positions when it lands.
  await link.evaluate((el) =>
    el.addEventListener(
      'click',
      () => {
        window.leftAt = { y: window.scrollY, top: el.getBoundingClientRect().top };
      },
      { capture: true, once: true },
    ),
  );
  await link.click();
  const before = await page.evaluate(() => window.leftAt);
  expect(before.y).toBeGreaterThan(200);
  await expect(page.getByRole('heading', { level: 1 })).toBeFocused();
  expect(await page.evaluate(() => window.scrollY)).toBe(0);
  await expect(page).toHaveTitle(/Bundle verify old-15/);
  await expect(page.getByRole('link', { name: /All jobs/ })).toHaveAttribute(
    'href',
    '#/queue?kind=verify',
  );
  // A job that arrives in the meantime moves the rows. The link stays in its place.
  data.jobs.push(
    detail(
      job('new-one', 'verify', {
        state: 'succeeded',
        input_ids: ['gguf-a'],
        created_at: Date.now(),
        updated_at: Date.now(),
        finished_at: Date.now(),
      }),
    ),
  );
  const read = page.waitForResponse(/\/api\/state$/);
  await poll(page);
  await (await read).finished();
  await page.waitForTimeout(100);
  await page.goBack();
  await expect(page.locator('#queue-job-new-one')).toBeVisible();
  await expect(link).toBeFocused();
  await expect(page.getByRole('combobox', { name: 'Job kind' })).toHaveValue('verify');
  expect(
    Math.abs((await link.evaluate((el) => el.getBoundingClientRect().top)) - before.top),
  ).toBeLessThan(12);
});

test('From one job to another, focus moves to the new heading', async ({ page, controller }) => {
  history(controller);
  await controller.open(page, 'jobs/old-1');
  await expect(page.getByRole('heading', { level: 1, name: 'Bundle verify' })).toBeVisible();
  await page
    .getByRole('region', { name: 'Running jobs' })
    .getByRole('link', { name: 'now' })
    .press('Enter');
  await expect(page.getByRole('heading', { level: 1, name: 'Converter inspect' })).toBeFocused();
});

test('The end of a job is announced on each view, once', async ({ page, controller }) => {
  const data = history(controller, 2);
  await controller.open(page, 'calibration');
  const status = page.getByRole('status').filter({ hasText: 'Converter inspect now: Failed.' });
  await expect(page.getByRole('region', { name: 'Running jobs' })).toBeVisible();
  await expect(status).toHaveCount(0);
  data.jobs = data.jobs.map((row) =>
    row.id === 'now' ? { ...row, state: 'failed', error: 'x' } : row,
  );
  await poll(page);
  await expect(status).toHaveCount(1);
});

test('A submission shows how its job ended', async ({ page, controller }) => {
  await controller.open(page, 'transfers');
  await page.getByRole('combobox', { name: 'Destination host' }).click();
  await page.getByRole('option', { name: /^Worker B/ }).click();
  await page.getByRole('checkbox', { name: /^Fixture GGUF/ }).check();
  await page.getByRole('button', { name: 'Preview', exact: true }).click();
  const status = page.getByRole('region', { name: 'Copy to a host' }).getByText(/^Queued as job/);
  await expect(status).toContainText('It runs when the queue reaches it.');
  const state = await (await page.request.get(`${controller.origin}/api/state`)).json();
  Object.assign(
    state.jobs.find((row) => row.id.startsWith('job-mock-')),
    { state: 'failed', error: 'The host is full.' },
  );
  controller.respond('GET', '/api/state', { json: state });
  await poll(page);
  await expect(status).toContainText('Failed');
  await expect(status).not.toContainText('It runs when the queue reaches it.');
  await expect(
    page.getByRole('region', { name: 'Copy to a host' }).getByText('The host is full.'),
  ).toBeVisible();
});

test('A failed job names the private log and shows no empty result', async ({
  page,
  controller,
}) => {
  const data = history(controller, 1);
  const error = `Native engine failed; inspect the private worker log (exit status: 2; engine-stderr.log) ${'x'.repeat(90)}`;
  data.jobs.push(detail(job('broken', 'convert', { state: 'failed', error })));
  controller.respond('GET', '/api/jobs/broken', { json: data.jobs.at(-1) });
  await page.setViewportSize({ width: 320, height: 800 });
  await controller.open(page, 'jobs/broken');
  await expect(page.getByText('On host worker-a, read this file.', { exact: false })).toContainText(
    '/jobs/broken/engine-stderr.log',
  );
  await expect(page.getByRole('region', { name: 'Result' })).toHaveCount(0);
  await expect(page.getByRole('region', { name: 'Request' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
});

test('On a phone, more than two running jobs start as one line', async ({
  page,
  controller,
}, info) => {
  test.skip(
    info.project.use.viewport.width !== 390,
    'The banner has a line per job on a wide window.',
  );
  const data = history(controller, 1);
  for (let i = 0; i < 3; i++)
    data.jobs.push(detail(job(`run-${i}`, 'convert', { state: 'running' })));
  await controller.open(page, 'library');
  const banner = page.getByRole('region', { name: 'Running jobs' });
  await expect(banner).toContainText('4 running, 2 queued');
  await expect(banner.getByText('run-1')).toBeHidden();
  await banner.getByRole('button', { name: 'Job details' }).click();
  await expect(banner.getByText('run-1')).toBeVisible();
});
