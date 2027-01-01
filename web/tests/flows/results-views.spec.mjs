import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { detail, job, scenario } from './mock/scenarios.mjs';
import { hy4Conversion } from './mock/jobs.mjs';

const sha = 'c'.repeat(64);
const setJob = (controller, row) => controller.respond('GET', `/api/jobs/${row.id}`, { json: row });
const done = (id, kind, result, fields = {}) =>
  detail(job(id, kind, { state: 'succeeded', ...fields }), result);
const noViolations = async (page) => {
  const { violations } = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'])
    .analyze();
  expect(
    violations.flatMap(({ id, nodes }) => nodes.map(({ target }) => ({ id, target }))),
  ).toEqual([]);
};
const noOverflow = async (page) =>
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
    page.viewportSize().width,
  );

test('Registering a conversion output moves focus to its Library link', async ({
  page,
  controller,
}) => {
  setJob(controller, {
    ...hy4Conversion,
    result: {
      ...hy4Conversion.result,
      artifact: { ...hy4Conversion.result.artifact, path: '/fixtures/new.gguf' },
    },
  });
  await controller.open(page, `jobs/${hy4Conversion.id}`);
  await expect(page.getByText('a'.repeat(64), { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Register in Library' }).press('Enter');
  await expect(page.getByRole('link', { name: 'View in Library' })).toBeFocused();
});

test('A transfer result is readable at each width, and adding the copy keeps focus', async ({
  page,
  controller,
}) => {
  const path = `/arena/cache/${'nested-directory/'.repeat(6)}model.gguf`;
  setJob(
    controller,
    done(
      'tx',
      'transfer',
      {
        bytes: 2048,
        missing_bytes: 0,
        available_bytes: 4096,
        inputs: [
          {
            source_host: 'worker-a',
            host: 'worker-b',
            path,
            kind: 'gguf',
            bytes: 2048,
            bundle_sha256: sha,
            cached: false,
          },
        ],
      },
      { host: 'worker-b' },
    ),
  );
  await controller.open(page, 'jobs/tx');
  const cell = page.getByRole('cell').filter({ hasText: path });
  await expect(cell).toBeVisible();
  expect((await cell.boundingBox()).width).toBeGreaterThan(180);
  await expect(page.getByText(sha, { exact: true })).toBeVisible();
  const add = page.getByRole('button', { name: 'Add copy to library' });
  await add.scrollIntoViewIfNeeded();
  if (page.viewportSize().width === 390) await expect(add).toBeInViewport({ ratio: 1 });
  await noOverflow(page);
  await noViolations(page);
  await add.press('Enter');
  await expect(page.getByRole('link', { name: 'View in Library' })).toBeFocused();
});

test('A circuit report keeps the layer in view and its scroll areas take focus', async ({
  page,
  controller,
}) => {
  const positions = Array.from({ length: 40 }, (_, i) => i);
  setJob(
    controller,
    done('circuit-1', 'circuit', {
      schema_version: 1,
      kind: 'circuit',
      clean_metric: 10,
      corrupt_metric: 0,
      target_id: 4,
      contrast_id: 7,
      clean_tokens: positions,
      corrupt_tokens: positions,
      sites: positions.map((position) => ({
        layer: 3,
        position,
        role: 'attn_out',
        attribution: position % 2 ? -position : position,
        patched_delta: 1,
      })),
    }),
  );
  await controller.open(page, 'jobs/circuit-1');
  await expect(page.getByText('token 4 logit minus token 7 logit', { exact: false })).toBeVisible();
  const area = page.getByRole('region', { name: 'Attribution, scrollable' });
  await area.focus();
  await expect(area).toBeFocused();
  await area.evaluate((el) => {
    el.scrollLeft = 2000;
  });
  const [box, head] = [
    await area.boundingBox(),
    await area.getByRole('rowheader').first().boundingBox(),
  ];
  expect(Math.abs(head.x - box.x)).toBeLessThan(3);
  await noOverflow(page);
  await noViolations(page);
});

test('A long comparison shows its tokens in pages, and raw JSON only when it is open', async ({
  page,
  controller,
}) => {
  const tokens = Array.from({ length: 250 }, (_, i) => ({
    i,
    id: i,
    text: `t${i}`,
    phase: 'prefill',
  }));
  setJob(
    controller,
    done('long', 'compare', {
      kind: 'compare',
      alignment: { status: 'aligned' },
      traces: [{ tokens }, { tokens }],
    }),
  );
  await controller.open(page, 'jobs/long');
  const area = page.getByRole('region', { name: 'Tokens of model A' });
  await expect(area.getByRole('row')).toHaveCount(101);
  const more = page
    .getByRole('region', { name: 'Model A', exact: true })
    .getByRole('button', { name: /more tokens/ });
  await more.press('Enter');
  await expect(area.getByRole('row')).toHaveCount(201);
  await more.press('Enter');
  await expect(area.getByRole('row')).toHaveCount(251);
  await expect(area).toBeFocused();
  const raw = page.locator('details').filter({ hasText: 'Raw result JSON' });
  await expect(raw.locator('pre')).toHaveCount(0);
  await raw.getByText('Raw result JSON').click();
  await expect(raw.locator('pre')).toContainText('"t249"');
  await noViolations(page);
});

test('Evaluate and Benchmarks say what is missing beside each disabled button', async ({
  page,
  controller,
}) => {
  await controller.open(page, 'evaluate');
  for (const [name, reason] of [
    ['Queue full GSM8K evaluation', 'Select an available bundle.'],
    ['Queue generation', 'Select an available bundle. Select a saved prompt.'],
    ['Queue reference results', 'Select available reference results or predictions.'],
  ])
    await expect(page.getByRole('button', { name })).toHaveAccessibleDescription(
      `Needed: ${reason}`,
    );
  await controller.open(page, 'benchmarks');
  await expect(
    page.getByRole('button', { name: 'Queue benchmark run' }),
  ).toHaveAccessibleDescription(/Needed: Select a host/);
});

test('Text that matches no option stays with a message, and Tab takes the only match', async ({
  page,
  controller,
}) => {
  await controller.open(page, 'compare');
  const host = page.getByRole('combobox', { name: 'Run on' });
  await host.fill('no such host');
  await host.press('Tab');
  await expect(host).toHaveValue('no such host');
  await expect(host).toHaveAttribute('aria-invalid', 'true');
  await expect(host).toHaveAccessibleDescription(/No single option matches.*Host of model A/);
  await noViolations(page);
  await host.fill('worker a');
  await host.press('Tab');
  await expect(host).toHaveValue('Worker A');
  await expect(host).not.toHaveAttribute('aria-invalid', 'true');
});

test('Compare keeps its models, options and reports across sections', async ({
  page,
  controller,
}) => {
  await controller.open(page, 'compare');
  await page.getByRole('combobox', { name: 'Model A' }).click();
  await page.getByRole('option', { name: /^Fixture GGUF\b(?! copy)/ }).click();
  await page.getByRole('spinbutton', { name: 'Decode tokens' }).fill('32');
  await page
    .getByLabel('Report files (JSON)')
    .setInputFiles({ name: 'bad.json', mimeType: 'application/json', buffer: Buffer.from('{bad') });
  await expect(page.getByRole('button', { name: 'Close bad.json' })).toBeVisible();
  const nav = page.getByRole('navigation', { name: 'Sections' });
  await nav.getByRole('link', { name: 'Library', exact: true }).click();
  await nav.getByRole('link', { name: 'Compare', exact: true }).click();
  await expect(page.getByRole('combobox', { name: 'Model A' })).toHaveValue('Fixture GGUF');
  await expect(page.getByRole('spinbutton', { name: 'Decode tokens' })).toHaveValue('32');
  await expect(page.getByRole('button', { name: 'Close bad.json' })).toBeVisible();
});

test('Twelve hosts with one reason give one line, and other hosts are in a disclosure', async ({
  page,
  controller,
}) => {
  const data = scenario('capabilities-off');
  data.hosts = Array.from({ length: 12 }, (_, i) => ({
    ...data.hosts[0],
    id: `h${i}`,
    name: `Host ${i}`,
  }));
  const at = (i) => `in Settings > Hosts > Host ${i} > Admission and resource limits.`;
  data.eligibility.global.evaluate = {
    eligible: false,
    reasons: data.hosts.map((h, i) => ({
      text: `${i < 10 ? 'Configure the runtime' : 'Dedicated worker does not support this operation. Enable it'} ${at(i)}`,
      fix_anchor: `#/settings/infrastructure?host=${h.id}`,
    })),
  };
  controller.respond('GET', '/api/state', { json: data });
  await controller.open(page, 'evaluate');
  const panel = page.getByRole('region', { name: 'GSM8K evaluation', exact: true });
  await expect(panel.getByText(/Configure the runtime in Settings > Hosts > the host/)).toHaveCount(
    1,
  );
  await expect(panel.getByRole('link', { name: /^Host 3: Configure the runtime/ })).toHaveAttribute(
    'href',
    '#/settings/infrastructure?host=h3',
  );
  const other = panel.getByRole('link', { name: /^Host 11:/ });
  await expect(other).toBeHidden();
  await panel.getByText('Hosts that cannot do this work (2)').click();
  await expect(other).toBeVisible();
  await noOverflow(page);
  await noViolations(page);
});
