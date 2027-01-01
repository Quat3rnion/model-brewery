import { test, expect } from './fixtures.mjs';
import AxeBuilder from '@axe-core/playwright';
import { detail, job, scenario } from './mock/scenarios.mjs';

test('Library explains missing portable support and sends no fallback converter job', async ({
  page,
  controller,
}) => {
  await controller.open(page);
  await page.getByRole('button', { name: 'Inspect weights of Fixture checkpoint' }).press('Enter');
  await expect(page.getByRole('region', { name: 'Inspect weights' })).toContainText(
    'portable_inspect',
  );
  expect(controller.requests('POST', '/api/jobs')).toHaveLength(0);
});

test('STRATA is an explicit, same-host Balanced conversion, never the default', async ({
  page,
  controller,
}) => {
  const data = scenario('live-shaped');
  data.hosts[0].capabilities.strata_writer = true;
  controller.respond('GET', '/api/state', { json: data });
  controller.respond('POST', '/api/conversions/eligibility', {
    json: { eligible: true, reasons: [] },
  });
  await controller.open(page, 'convert');
  await expect(page.getByRole('radio', { name: 'Managed HGN' })).toBeChecked();
  await expect(page.getByRole('link', { name: 'Try GGUF' })).toBeVisible();
  await page.getByRole('radio', { name: 'STRATA' }).check();
  await page.getByRole('combobox', { name: 'BF16 HF source' }).click();
  await page.getByRole('option', { name: /Fixture checkpoint/ }).click();
  const start = page.getByRole('button', { name: 'Start STRATA conversion' });
  await expect(start).toBeEnabled();
  if (process.env.PORTABLE_SHOTS)
    await page.screenshot({
      path: `${process.env.PORTABLE_SHOTS}/strata-${page.viewportSize().width}.png`,
    });
  expect(controller.requests('POST', '/api/conversions')).toHaveLength(0);
  await start.press('Enter');
  const body = {
    host: 'worker-a',
    input_ids: ['source-a'],
    format: 'strata',
    options: { tier: 'balanced' },
  };
  await expect
    .poll(() => controller.requests('POST', '/api/conversions').map((r) => r.body))
    .toEqual([body]);
  expect(controller.requests('POST', '/api/conversions/eligibility').at(-1).body).toEqual(body);
});

test('Library reads pages and slices on the source host without editor or converter access', async ({
  page,
  controller,
}) => {
  const data = scenario('live-shaped');
  data.hosts[0].capabilities = { portable_inspect: true };
  data.jobs = [];
  data.models.push({
    id: 'portable',
    name: 'Sample',
    kind: 'weights',
    host: 'worker-a',
    path: '/fixtures/sample.npy',
  });
  controller.respond('GET', '/api/state', { json: data });
  const errors = [];
  // The fixture runs Vite middleware without a hot reload socket.
  page.on('pageerror', (error) => {
    if (error.message !== 'WebSocket closed without opened.') errors.push(error.message);
  });
  page.on('console', (msg) => {
    if (
      msg.type() === 'error' &&
      !msg.location().url.includes('/@vite/client') &&
      !msg.text().startsWith("WebSocket connection to 'ws://127.0.0.1:24678/")
    )
      errors.push(msg.text());
  });
  const tensor = 'model.' + 'long_name_'.repeat(12);
  controller.respond('POST', '/api/jobs', ({ body }) => {
    const id = `read-${data.jobs.length}`;
    const entry = job(id, body.kind, { ...body, state: 'succeeded' });
    data.jobs.push(entry);
    const { offset = 0, count } = body.options;
    const report = {
      format: 'NumPy',
      total: 65,
      offset,
      next_offset: offset ? null : 64,
      tensors: [
        {
          name: offset || count ? tensor : 'first',
          dtype: 'F32',
          shape: [4],
          bytes: 16,
          values: count ? [1.5, -2] : undefined,
        },
      ],
    };
    controller.respond('GET', `/api/jobs/${id}`, { json: detail(entry, { report }) });
    return { json: entry };
  });
  await controller.open(page);
  await page.getByRole('button', { name: 'Remove Sample from library' }).scrollIntoViewIfNeeded();
  const shot = async (name) => {
    if (process.env.PORTABLE_SHOTS)
      await page.screenshot({
        path: `${process.env.PORTABLE_SHOTS}/${name}-${page.viewportSize().width}.png`,
      });
  };
  await shot('entries');
  await expect(page.locator('#reg-kind option[value=weights]')).toHaveCount(1);
  const open = page.getByRole('button', { name: 'Inspect weights of Sample' });
  await open.press('Enter');
  await page.getByRole('button', { name: 'Next page' }).press('Enter');
  await page.getByRole('button', { name: `Select ${tensor}` }).press('Enter');
  await page.getByLabel('Start index').fill('1');
  const count = page.getByLabel('Value count');
  await count.fill('1025');
  const read = page.getByRole('button', { name: 'Read values' });
  await expect(read).toBeDisabled();
  await count.fill('2');
  await count.press('Tab');
  await expect(read).toBeFocused();
  await read.press('Enter');
  await expect(page.getByText('1.5, -2', { exact: true })).toBeVisible();
  await shot('slice');
  const { violations } = await new AxeBuilder({ page })
    .include('section[aria-labelledby="inspection-h"]')
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa'])
    .analyze();
  expect(violations.map((v) => v.id)).toEqual([]);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  expect(controller.requests('POST', '/api/jobs').map((r) => r.body)).toEqual(
    [
      { offset: 0, limit: 64 },
      { offset: 64, limit: 64 },
      { tensor, start: 1, count: 2 },
    ].map((options) => ({
      kind: 'portable_inspect',
      host: 'worker-a',
      input_ids: ['portable'],
      options,
    })),
  );
  await page.getByRole('button', { name: 'Close inspection' }).press('Enter');
  await expect(open).toBeFocused();
  expect(errors).toEqual([]);
});
