// PLAYWRIGHT_MODULE and CHROMIUM_BIN can point to an external Playwright installation and Chromium.
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const server = await createServer({
  root: fileURLToPath(new URL('../', import.meta.url)),
  configFile: false,
  plugins: [svelte()],
  server: { host: '127.0.0.1', port: 0 },
});
let browser;
try {
  await server.listen();
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_BIN });
  const page = await browser.newPage();
  const errors = [],
    actions = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.setDefaultTimeout(4000);
  const host = {
    id: 'frame',
    name: 'Frame',
    revision: 4,
    paused: false,
    draining: false,
    installed_jobs: ['plan'],
    allowed_jobs: ['plan'],
    disabled_jobs: [],
    model_directories: { available: true, configured: [], granted: [] },
    weight_editor: { available: true, enabled: false, capabilities: {} },
  };
  const state = { workers: [], hosts: [host] };
  await page.route('**/api/**', async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === '/api/admin/ssh-hosts')
      return route.fulfill({ json: { available: true, hosts: [] } });
    if (path === '/api/admin/actions') {
      const action = route.request().postDataJSON();
      actions.push(action);
      if (action.action === 'setup_weight_editor') {
        return route.fulfill({ status: 422, json: { error: 'Editor probe failed on frame.' } });
      }
      host.weight_editor.enabled = action.enabled;
      host.revision++;
      return route.fulfill({ json: state });
    }
    return route.fulfill({
      json: path === '/api/admin/state' ? state : { hosts: [], models: [], jobs: [], prompts: [] },
    });
  });
  await page.goto(`${server.resolvedUrls.local[0]}#/settings/infrastructure?host=frame`);
  const panel = page.getByRole('region', { name: 'Weight editing', exact: true });
  for (const width of [390, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    await panel.waitFor();
    if (process.env.SHOT_PREFIX)
      await panel.screenshot({ path: `${process.env.SHOT_PREFIX}-${width}.png` });
    assert.ok(await panel.evaluate((el) => el.scrollWidth <= el.clientWidth));
  }
  for (const [name, next, enabled, revision] of [
    ['Enable', 'Disable', true, 4],
    ['Disable', 'Enable', false, 5],
  ]) {
    await panel.getByRole('button', { name: `${name} weight editing`, exact: true }).press('Enter');
    await panel.getByRole('button', { name: `${next} weight editing`, exact: true }).waitFor();
    assert.deepEqual(actions.shift(), {
      action: 'set_weight_editor',
      worker: 'frame',
      revision,
      enabled,
    });
  }
  assert.deepEqual(actions, []);
  host.weight_editor = { available: false, enabled: false, capabilities: {} };
  await page.reload();
  await panel
    .getByText('The controller did not report how to set up weight editing on this host.')
    .waitFor();
  assert.equal(await panel.getByRole('textbox').count(), 0);
  assert.equal(await panel.getByRole('button', { name: 'Set up and enable editor' }).count(), 0);
  await page
    .getByRole('region', { name: 'Model source directories' })
    .getByLabel('Add a directory')
    .waitFor();
  assert.equal(await page.getByLabel('Add a directory').count(), 1);

  const credentials = [
    { id: 'fallback', label: 'Fallback account' },
    { id: 'operator-ssh', label: 'Verified SSH login · Frame' },
  ];
  host.weight_editor = {
    available: false,
    enabled: false,
    capabilities: {},
    setup: { status: 'needs_setup', model_directory: null, credentials, reason: null },
  };
  await page.reload();
  for (const width of [390, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    await panel.waitFor();
    if (process.env.SHOT_PREFIX)
      await panel.screenshot({ path: `${process.env.SHOT_PREFIX}-setup-${width}.png` });
    assert.ok(await panel.evaluate((el) => el.scrollWidth <= el.clientWidth));
  }
  await panel
    .getByLabel('SSH login for editor setup')
    .selectOption({ label: 'Verified SSH login · Frame' });
  await panel.getByText('needs setup', { exact: true }).waitFor();
  const directory = panel.getByLabel('Editor model directory');
  await directory.fill('/models/HF');
  await panel.getByText(/install.*verify.*before enabling/i).waitFor();
  assert.deepEqual(actions, []);
  await panel.getByRole('button', { name: 'Set up and enable editor' }).press('Enter');
  await page.getByRole('alert').filter({ hasText: 'Editor probe failed on frame.' }).waitFor();
  assert.deepEqual(actions, [
    {
      action: 'setup_weight_editor',
      worker: 'frame',
      revision: 6,
      model_directory: '/models/HF',
      credential: 'operator-ssh',
    },
  ]);
  assert.equal(await panel.getByRole('button', { name: 'Disable weight editing' }).count(), 0);
  const reason = 'No provision credential is configured for this SSH worker.';
  host.weight_editor.setup = {
    status: 'needs_setup',
    model_directory: null,
    credentials: [],
    reason,
  };
  await page.reload();
  await panel.getByText(reason, { exact: true }).waitFor();
  assert.equal(await directory.count(), 0);
  assert.equal(await panel.getByRole('button', { name: 'Set up and enable editor' }).count(), 0);
  await panel.getByText(/Add SSH host.*Edit definition.*Test connection/).waitFor();
  await panel.getByText(/address and SSH port.*different host ID/i).waitFor();
  await panel.getByRole('button', { name: 'Go to SSH hosts' }).press('Enter');
  assert.equal(await page.evaluate(() => document.activeElement?.id), 'ssh-hosts-heading');
  await page.getByRole('button', { name: 'Add SSH host' }).press('Enter');
  await page.getByRole('group', { name: 'New SSH host' }).waitFor();
  // Exercise keyboard activation after the policy renders but before the
  // initial navigation's animation frames have run.
  await page.clock.install({ time: new Date('2026-01-01T12:00:00Z') });
  await page.clock.pauseAt(new Date('2026-01-01T12:01:00Z'));
  for (const width of [390, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    await page.reload();
    await panel.getByRole('button', { name: 'Go to SSH hosts' }).press('Enter');
    assert.equal(await page.evaluate(() => document.activeElement?.id), 'ssh-hosts-heading');
    await page.clock.runFor(32); // mount frame, then section-focus frame
    assert.equal(await page.evaluate(() => document.activeElement?.id), 'ssh-hosts-heading');
    await page.keyboard.press('Tab');
    assert.equal(
      await page.evaluate(() => document.activeElement?.textContent),
      'Refresh SSH hosts',
    );
  }
  await page.clock.resume();
  const runtimeReason = 'The controller is missing the remote editor runtime package.';
  host.weight_editor.setup = {
    status: 'needs_setup',
    model_directory: '/models/HF',
    credentials,
    reason: runtimeReason,
    blocker: 'runtime',
  };
  await page.reload();
  await panel.getByText(runtimeReason, { exact: true }).waitFor();
  assert.equal(await directory.count(), 0);
  assert.equal(await panel.getByRole('button', { name: 'Set up and enable editor' }).count(), 0);
  assert.equal(await panel.getByRole('button', { name: 'Go to SSH hosts' }).count(), 0);
  host.weight_editor = {
    available: true,
    enabled: false,
    capabilities: {},
    setup: { status: 'verified', model_directory: '/models/HF', credentials, reason: null },
  };
  await page.reload();
  await panel.getByText('verified', { exact: true }).waitFor();
  await panel.getByText('/models/HF', { exact: true }).waitFor();
  assert.ok(
    await panel.getByRole('button', { name: 'Enable weight editing', exact: true }).isEnabled(),
  );
  assert.deepEqual(errors, []);
} finally {
  await browser?.close();
  await server.close();
}
