import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { endPreparation, proof, TOOL_SHA } from './mock/worker-settings.mjs';
import { detail, job } from './mock/scenarios.mjs';

const GiB = 1024 ** 3;
const link = (host, section, model) =>
  `settings/infrastructure?host=${host}&section=${section}${model ? `&model=${model}` : ''}`;
const heading = (page, name) => page.getByRole('heading', { name, exact: true });
const row = (page, name) => page.getByRole('group', { name, exact: true });
const save = (page) => page.getByRole('button', { name: 'Save and check' });
const actions = (controller) =>
  controller.requests('POST', '/api/admin/actions').map(({ body }) => body);
const workerLane = (data, host, id = 'editor') => data.workers[host].lanes.find((l) => l.id === id);

test.beforeEach(({ controller }) => {
  controller.load('fleet');
});

test('a link opens weight reading, selects the model and focuses the action', async ({
  page,
  controller,
}) => {
  await controller.open(page, link('frame', 'weight-reading', 'big-hf'));
  await expect(page.getByLabel('Defined host')).toHaveValue('frame');
  await expect(page.getByRole('radio', { name: 'Remote weight editor' })).toBeChecked();
  await expect(page.getByLabel('Model to prepare')).toHaveValue('big-hf');
  await expect(page.getByRole('button', { name: 'Prepare for weight reading' })).toBeFocused();
  await expect(page.getByRole('button', { name: 'Prepare for weight reading' })).toBeInViewport();
  await expect(
    page.getByText('The record states the bytes that this worker read at that time.', {
      exact: false,
    }),
  ).toBeVisible();
});

test('Settings lists each group of worker settings and opens it', async ({ page, controller }) => {
  await controller.open(page, 'settings?host=frame');
  const manage = page.getByRole('region', { name: 'Manage Frame' });
  for (const [name, target] of [
    ['Weight reading and editing', 'Weight reading and editing'],
    ['Worker status and update', 'Worker status and update'],
    ['Resources', 'Resources'],
    ['Job limits', 'Job limits'],
    ['Tools and runtimes', 'Tools and runtimes'],
    ['Model directories', 'Model directories'],
    ['Admission and resource limits', 'Admission and resource limits'],
  ]) {
    await manage.getByRole('link', { name, exact: true }).click();
    await expect(heading(page, target)).toBeFocused();
  }
});

test('the lane selector shows only when a host has more than one lane', async ({
  page,
  controller,
}) => {
  await controller.open(page, link('frame', 'resources'));
  await expect(page.getByRole('radiogroup', { name: 'Part of this worker' })).toBeVisible();
  await page.getByLabel('Defined host').selectOption('local-new');
  await expect(heading(page, 'Resources')).toBeVisible();
  await expect(page.getByRole('radiogroup', { name: 'Part of this worker' })).toHaveCount(0);
});

for (const [host, badge, text] of [
  ['frame', 'Verified', /^Revision 3, checked/],
  ['frame-old', 'Worker too old', 'The worker uses protocol 2.'],
  ['local-failed', 'Check failed', 'The worker did not answer in time.'],
  ['local-stale', 'Check is out of date', 'The worker program changed after this check.'],
  ['local-new', 'Not checked', 'No check yet'],
])
  test(`lane state: ${badge}`, async ({ page, controller }) => {
    await controller.open(page, link(host, 'worker-status'));
    const status = page.getByRole('region', { name: 'Worker status and update' });
    await expect(status.getByText(badge, { exact: true })).toBeVisible();
    await expect(status.getByText(text)).toBeVisible();
  });

test('a check in progress shows until the worker answers', async ({ page, controller }) => {
  controller.silent((data) => {
    workerLane(data, 'frame').status = 'checking';
  });
  await controller.open(page, link('frame', 'weight-reading'));
  const status = page.getByRole('region', { name: 'Worker status and update' });
  await expect(status.getByText('Checking', { exact: true })).toBeVisible();
  controller.silent((data) => {
    workerLane(data, 'frame').status = 'verified';
  });
  await expect(status.getByText('Verified', { exact: true })).toBeVisible();
});

test('a draft in human units is saved in bytes and seconds, then verified', async ({
  page,
  controller,
}) => {
  await controller.open(page, link('frame', 'weight-reading'));
  await row(page, 'Packed-code editing').getByRole('checkbox').check();
  const ram = row(page, 'Free RAM to keep');
  await ram.getByRole('textbox').fill('1.5');
  const stall = row(page, 'Longest stall');
  await stall.getByRole('textbox').fill('2');
  await stall.getByRole('combobox', { name: 'Unit' }).selectOption('hours');
  await expect(ram.getByText('Unsaved', { exact: true })).toBeVisible();
  await expect(page.getByText('3 unsaved changes')).toBeVisible();
  await expect(ram).toContainText('8 GiB, the worker’s default');
  await save(page).click();
  await expect(page.getByRole('status').filter({ hasText: 'Saved and verified.' })).toBeVisible();
  expect(actions(controller)).toEqual([
    {
      action: 'set_worker_settings',
      worker: 'frame',
      lane: 'editor',
      revision: 3,
      overrides: {
        formats: { packed: true },
        min_free_ram_bytes: 1.5 * GiB,
        engine_stall_secs: 7200,
      },
    },
  ]);
  await expect(ram).toContainText(/Worker uses\s*1\.5 GiB/);
  await expect(stall).toContainText('2 hours');
  await expect(save(page)).toHaveCount(0);
  // The button is gone. Focus must not fall to the page.
  await expect(page.locator('body')).not.toBeFocused();
});

test('a unit change alone changes nothing', async ({ page, controller }) => {
  await controller.open(page, link('local-stale', 'resources'));
  const ram = row(page, 'Free RAM to keep');
  await expect(ram.getByRole('textbox')).toHaveValue('32');
  await ram.getByRole('combobox', { name: 'Unit' }).selectOption('MiB');
  await expect(ram.getByRole('textbox')).toHaveValue('32768');
  await expect(save(page)).toHaveCount(0);
});

test('a value outside the range of the worker shows an error and is not sent', async ({
  page,
  controller,
}) => {
  await controller.open(page, link('frame', 'resources'));
  const threads = row(page, 'CPU threads').getByRole('textbox');
  await threads.fill('17');
  await threads.blur();
  await expect(threads).toHaveAttribute('aria-invalid', 'true');
  await expect(threads).toHaveAccessibleDescription(/Enter a whole number from 1 to 16\./);
  await save(page).click();
  await expect(threads).toBeFocused();
  expect(actions(controller)).toEqual([]);
});

test('a value that the controller refuses shows at its field', async ({ page, controller }) => {
  await controller.open(page, link('frame', 'resources'));
  controller.respond('POST', '/api/admin/actions', {
    status: 422,
    json: {
      error: 'cpu_threads: this machine has 8 threads',
      code: 'invalid_setting',
      field: 'cpu_threads',
    },
  });
  const threads = row(page, 'CPU threads').getByRole('textbox');
  await threads.fill('9');
  await save(page).click();
  await expect(threads).toHaveAccessibleDescription(/this machine has 8 threads/);
  await expect(threads).toBeFocused();
  await threads.fill('8');
  await expect(threads).not.toHaveAccessibleDescription(/this machine has 8 threads/);
});

test('Use the worker’s default removes the override', async ({ page, controller }) => {
  await controller.open(page, link('local-stale', 'resources'));
  const ram = row(page, 'Free RAM to keep');
  await ram.getByRole('button', { name: 'Use the worker’s default' }).click();
  await expect(ram.getByRole('textbox')).toHaveValue('');
  await expect(ram.getByRole('textbox')).toBeFocused();
  await expect(ram.getByText('Saved: 32 GiB')).toBeVisible();
  await save(page).click();
  await expect(ram).toContainText('8 GiB, the worker’s default');
  expect(actions(controller)[0].overrides).toEqual({});
});

test('a draft survives a revision conflict and is saved on the new revision', async ({
  page,
  controller,
}) => {
  await controller.open(page, link('frame', 'resources'));
  await row(page, 'CPU threads').getByRole('textbox').fill('8');
  controller.silent((data) => {
    Object.assign(workerLane(data, 'frame'), { revision: 4, requested: { concurrency: 2 } });
  });
  await save(page).click();
  await expect(
    page.getByRole('alert').filter({ hasText: 'Another change was saved first.' }),
  ).toBeVisible();
  await expect(row(page, 'CPU threads').getByRole('textbox')).toHaveValue('8');
  await expect(row(page, 'Jobs at the same time').getByRole('textbox')).toHaveValue('2');
  await save(page).click();
  await expect(page.getByRole('status').filter({ hasText: 'Saved and verified.' })).toBeVisible();
  expect(actions(controller).at(-1)).toMatchObject({
    revision: 4,
    overrides: { concurrency: 2, cpu_threads: 8 },
  });
});

test('a draft survives a change of host and of page', async ({ page, controller }) => {
  page.on('dialog', (dialog) => dialog.accept());
  await controller.open(page, link('frame', 'resources'));
  await row(page, 'CPU threads').getByRole('textbox').fill('8');
  await page.getByLabel('Defined host').selectOption('local-new');
  await expect(row(page, 'CPU threads').getByRole('textbox')).toHaveValue('');
  await page.getByRole('link', { name: 'Unsaved settings of Frame' }).click();
  await expect(page.getByLabel('Defined host')).toHaveValue('frame');
  await expect(row(page, 'CPU threads').getByRole('textbox')).toHaveValue('8');
  await page.getByRole('link', { name: 'Library', exact: true }).click();
  await expect(heading(page, 'Library')).toBeVisible();
  await page.goBack();
  await expect(page.getByRole('radio', { name: 'Remote weight editor' })).toBeChecked();
  await expect(row(page, 'CPU threads').getByRole('textbox')).toHaveValue('8');
  await page.getByRole('button', { name: 'Discard changes to this worker' }).click();
  await expect(row(page, 'CPU threads').getByRole('textbox')).toHaveValue('');
  expect(actions(controller)).toEqual([]);
});

test('a wrong tool path shows its error and saves nothing', async ({ page, controller }) => {
  await controller.open(page, link('frame', 'tools'));
  await page.getByText('GGUF and llama.cpp', { exact: true }).click();
  const tool = row(page, 'GGUF quantizer');
  await tool.getByRole('textbox').fill('/opt/missing/quantize');
  await row(page, 'CPU threads').getByRole('textbox').fill('8');
  await save(page).click();
  await expect(tool.getByText('The file does not exist.')).toBeVisible();
  await expect(tool.getByRole('textbox')).toBeFocused();
  await expect(tool.getByRole('textbox')).toHaveAttribute('aria-invalid', 'true');
  await expect(row(page, 'CPU threads').getByRole('textbox')).toHaveValue('8');
  expect(actions(controller).map((a) => a.action)).toEqual(['probe_worker_settings']);

  await tool.getByRole('textbox').fill('/opt/new/quantize');
  await expect(tool.getByText('The file does not exist.')).toHaveCount(0);
  await tool.getByRole('button', { name: 'Check' }).click();
  await expect(tool.getByText('This path works.')).toBeVisible();
  await expect(tool.getByText(TOOL_SHA)).toBeVisible();
  await save(page).click();
  await expect(page.getByRole('status').filter({ hasText: 'Saved and verified.' })).toBeVisible();
  expect(actions(controller).at(-1)).toMatchObject({
    action: 'set_worker_settings',
    overrides: {
      cpu_threads: 8,
      tools: { gguf_quantizer: { path: '/opt/new/quantize', sha256: TOOL_SHA } },
    },
  });
});

test('a save waits for a check that ends after its reply', async ({ page, controller }) => {
  controller.silent((data) => {
    data.slowChecks = true;
  });
  await controller.open(page, link('frame', 'tools'));
  await page.getByText('GGUF and llama.cpp', { exact: true }).click();
  await row(page, 'GGUF quantizer').getByRole('textbox').fill('/opt/new/quantize');
  await save(page).click();
  await expect(page.getByRole('button', { name: 'Saving…' })).toBeVisible();
  await expect(page.getByRole('status').filter({ hasText: 'Saved and verified.' })).toBeVisible();
  expect(actions(controller).at(-1).overrides).toEqual({
    tools: { gguf_quantizer: { path: '/opt/new/quantize', sha256: TOOL_SHA } },
  });
});

for (const [place, region, section] of [
  ['status', 'Worker status and update', 'worker-status'],
  ['weight settings', 'Weight reading and editing', 'weight-reading'],
]) {
  test(`an update that fails after its reply gives the cause at the button: ${place}`, async ({
    page,
    controller,
  }) => {
    await controller.open(page, link('frame-old', section));
    controller.respond('POST', '/api/admin/actions', async () => {
      controller.silent((data) => {
        Object.assign(workerLane(data, 'frame-old'), {
          status: 'checking',
          reason: 'The worker update is running.',
        });
      });
      return { json: await (await fetch(`${controller.origin}/api/admin/state`)).json() };
    });
    const at = page.getByRole('region', { name: region });
    await at.getByRole('button', { name: 'Update worker' }).click();
    await expect(page.getByText('The worker update is running.')).toBeVisible();
    const reason = 'The last update failed: the package needs 300 MB of free space.';
    controller.silent((data) => {
      const lane = workerLane(data, 'frame-old');
      Object.assign(lane, {
        status: 'unsupported',
        reason: undefined,
        update: { ...lane.update, reason },
      });
    });
    await expect(at.getByRole('alert')).toHaveText(reason);
    await expect(at.getByRole('button', { name: 'Update worker' })).toBeEnabled();
  });
}

test('an update that fails in its reply gives the cause one time', async ({ page, controller }) => {
  await controller.open(page, link('frame-old', 'worker-status'));
  controller.respond('POST', '/api/admin/actions', () => {
    controller.silent((data) => {
      workerLane(data, 'frame-old').update.reason =
        'The last update failed: The host does not answer.';
    });
    return {
      status: 503,
      json: { error: 'The host does not answer.', code: 'worker_unavailable' },
    };
  });
  const status = page.getByRole('region', { name: 'Worker status and update' });
  await status.getByRole('button', { name: 'Update worker' }).click();
  await expect(status.getByRole('alert')).toHaveText(
    'The last update failed: The host does not answer.',
  );
  await expect(status.getByText('The host does not answer.')).toHaveCount(1);
});

test('a dropped folder names the models that the worker loses, before and after the save', async ({
  page,
  controller,
}) => {
  await controller.open(page, link('frame', 'directories'));
  const dirs = page.getByRole('region', { name: 'Model directories' });
  await dirs.getByLabel('Add a directory').fill('/arboretum');
  await dirs.getByRole('button', { name: 'Add', exact: true }).click();
  await expect(dirs.getByRole('group', { name: 'Models outside these folders' })).toHaveCount(0);
  await dirs.getByRole('button', { name: 'Remove /models' }).click();
  const warning = dirs.getByRole('group', { name: 'Models outside these folders' });
  await expect(warning).toContainText('After you save, the worker cannot read 2 registered models');
  await expect(warning.getByRole('listitem')).toHaveText(['Small adapter', 'Frame GGUF']);
  // The way back is in the warning, and focus stays in the section.
  await warning.getByRole('button', { name: 'Add /models' }).click();
  await expect(warning).toHaveCount(0);
  await expect(heading(page, 'Model directories')).toBeFocused();
  await dirs.getByRole('button', { name: 'Remove /models' }).click();
  await save(page).click();
  await expect(page.getByRole('status').filter({ hasText: 'Saved and verified.' })).toBeVisible();
  await expect(warning).toContainText('The worker cannot read 2 registered models');
  await warning.getByRole('button', { name: 'Add /models' }).click();
  await save(page).click();
  await expect(warning).toHaveCount(0);
  await expect
    .poll(() => actions(controller).at(-1))
    .toMatchObject({
      action: 'set_worker_settings',
      overrides: { directories: ['/arboretum', '/models'] },
    });
});

test('a reset is a way back from a saved list that leaves out a model', async ({
  page,
  controller,
}) => {
  controller.silent((data) => {
    workerLane(data, 'frame').requested = { directories: ['/models'] };
  });
  await controller.open(page, link('frame', 'directories'));
  const dirs = page.getByRole('region', { name: 'Model directories' });
  const warning = dirs.getByRole('group', { name: 'Models outside these folders' });
  await expect(warning.getByRole('listitem')).toHaveText(['Qwen4-35B-A3B c06f0c19']);
  await expect(
    warning.getByRole('button', { name: 'Add /arboretum/qwen4-35b-a3b/snapshot' }),
  ).toBeVisible();
  await dirs.getByRole('button', { name: 'Use the worker’s default' }).click();
  await expect(warning).toHaveCount(0);
  await save(page).click();
  await expect(page.getByRole('status').filter({ hasText: 'Saved and verified.' })).toBeVisible();
  expect(actions(controller).at(-1).overrides).toEqual({});
});

test('a tool that is not configured has an empty field and can be added', async ({
  page,
  controller,
}) => {
  await controller.open(page, link('frame', 'tools'));
  const family = page
    .locator('#worker-settings details')
    .filter({ has: page.locator('summary', { hasText: /^GPU/ }) });
  await expect(family.locator('summary')).toContainText('1 path, 0 configured');
  await family.locator('summary').click();
  const tool = row(page, 'GPU queue');
  await expect(tool.getByText('Not configured', { exact: true })).toBeVisible();
  await expect(tool.getByRole('textbox')).toHaveValue('');
  await tool.getByRole('textbox').fill('/opt/queue');
  await save(page).click();
  await expect(tool.getByText('Works', { exact: true })).toBeVisible();
  await expect(family.locator('summary')).toContainText('1 path, 1 configured');
  expect(actions(controller).at(-1).overrides).toEqual({
    tools: { exl3_gpu_queue: { path: '/opt/queue', sha256: TOOL_SHA } },
  });
});

test('the GPU libraries are saved as one path on each line', async ({ page, controller }) => {
  await controller.open(page, link('frame', 'resources'));
  await row(page, 'GPU libraries')
    .getByRole('textbox')
    .fill('/opt/rocm/lib\n/usr/share/libdrm/amdgpu.ids\n');
  await save(page).click();
  await expect
    .poll(() => actions(controller).at(-1)?.overrides)
    .toEqual({ gpu_libraries: ['/opt/rocm/lib', '/usr/share/libdrm/amdgpu.ids'] });
});

test('a worker that this page cannot update says why', async ({ page, controller }) => {
  controller.silent((data) => {
    workerLane(data, 'frame').update = {
      available: false,
      can_update: false,
      reason: 'This worker was not installed by this controller. Update it on the host.',
      rollback_available: false,
    };
    delete workerLane(data, 'local-new').update;
  });
  await controller.open(page, link('frame', 'worker-status'));
  const status = page.getByRole('region', { name: 'Worker status and update' });
  await expect(
    status.getByText('This worker was not installed by this controller.', { exact: false }),
  ).toBeVisible();
  await expect(status.getByText('No newer build is available.')).toHaveCount(0);
  await page.getByLabel('Defined host').selectOption('local-new');
  await expect(status.getByText('It updates with the controller.', { exact: false })).toBeVisible();
});

test('a folder of a remote editor can be added and removed', async ({ page, controller }) => {
  await controller.open(page, link('frame', 'directories'));
  await expect(heading(page, 'Model directories')).toBeFocused();
  const dirs = page.getByRole('region', { name: 'Model directories' });
  await dirs.getByLabel('Add a directory').fill('/arboretum');
  await dirs.getByRole('button', { name: 'Add' }).click();
  await dirs.getByRole('button', { name: 'Remove /models' }).click();
  await save(page).click();
  await expect(page.getByRole('status').filter({ hasText: 'Saved and verified.' })).toBeVisible();
  expect(actions(controller).at(-1).overrides).toEqual({ directories: ['/arboretum'] });
});

test('prepare: progress, cancel, prepare again, ready', async ({ page, controller }) => {
  await controller.open(page, link('frame', 'weight-reading', 'big-hf'));
  const weights = page.getByRole('region', { name: 'Prepare a model for weight reading' });
  await expect(weights.getByText('Not prepared', { exact: true })).toBeVisible();
  await weights.getByRole('button', { name: 'Prepare for weight reading' }).click();
  await expect(weights.getByRole('progressbar')).toBeVisible();
  await expect(weights).toContainText('28.0 GiB of 112 GiB');
  expect(controller.requests('POST', '/api/admin/weight-prepare')[0].body).toEqual({
    worker: 'frame',
    lane: 'editor',
    model_id: 'big-hf',
  });
  await weights.getByRole('button', { name: /^Cancel job/ }).click();
  await weights.getByRole('button', { name: 'Confirm cancel' }).click();
  controller.change((data) => {
    data.jobs.at(-1).state = 'cancelled';
  });
  await expect(weights.getByText('Not prepared', { exact: true })).toBeVisible();
  await weights.getByRole('button', { name: 'Prepare for weight reading' }).click();
  await expect(weights.getByText('Preparing', { exact: true })).toBeVisible();
  controller.change((data) => endPreparation(data, 'big-hf', 'The disk is full.'));
  await expect(weights.getByText('The disk is full.')).toBeVisible();
  await weights.getByRole('button', { name: 'Prepare for weight reading' }).click();
  await expect(weights.getByText('Preparing', { exact: true })).toBeVisible();
  controller.change((data) => endPreparation(data, 'big-hf'));
  await expect(weights.getByText('Ready', { exact: true })).toBeVisible();
  await expect(weights).toContainText('112 GiB in 33 files');
});

test('a changed source asks for a new preparation', async ({ page, controller }) => {
  controller.silent((data) => {
    workerLane(data, 'frame').proofs = [proof('big-hf', 'changed')];
  });
  await controller.open(page, link('frame', 'weight-reading', 'big-hf'));
  await expect(page.getByText('Files changed', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Prepare again' })).toBeFocused();
});

test('an old worker says so at the settings, and one click updates it', async ({
  page,
  controller,
}) => {
  await controller.open(page, link('frame-old', 'weight-reading', 'old-hf'));
  const weights = page.getByRole('region', { name: 'Weight reading and editing' });
  await expect(weights.getByText('This worker is too old for this setting.')).toBeVisible();
  await expect(row(page, 'SafeTensors and Hugging Face').getByRole('checkbox')).toBeDisabled();
  await weights.getByRole('button', { name: 'Update worker' }).click();
  await expect(row(page, 'SafeTensors and Hugging Face').getByRole('checkbox')).toBeEnabled();
  await expect(page.getByRole('button', { name: 'Prepare for weight reading' })).toBeEnabled();
  expect(actions(controller)).toEqual([
    { action: 'update_worker', worker: 'frame-old', lane: 'editor', revision: 3 },
  ]);
  const status = page.getByRole('region', { name: 'Worker status and update' });
  await expect(status).toContainText('0.9.4+3f21c07');
  await status.getByRole('button', { name: 'Roll back' }).click();
  await expect(status).toContainText('0.8.0+1c0ffee');
});

test('a failed update shows its reason beside the button', async ({ page, controller }) => {
  await controller.open(page, link('frame-old', 'worker-status'));
  controller.respond('POST', '/api/admin/actions', {
    status: 503,
    json: { error: 'The host does not answer.', code: 'worker_unavailable' },
  });
  const status = page.getByRole('region', { name: 'Worker status and update' });
  await status.getByRole('button', { name: 'Update worker' }).click();
  await expect(status.getByRole('alert')).toContainText('The host does not answer.');
  await expect(status.getByRole('button', { name: 'Update worker' })).toBeFocused();
});

test('Check now verifies the saved settings', async ({ page, controller }) => {
  await controller.open(page, link('local-new', 'worker-status'));
  const status = page.getByRole('region', { name: 'Worker status and update' });
  await status.getByRole('button', { name: 'Check now' }).click();
  await expect(status.getByText('Verified', { exact: true })).toBeVisible();
  expect(actions(controller)).toEqual([
    { action: 'probe_worker_settings', worker: 'local-new', lane: 'editor', revision: 3 },
  ]);
});

test('a switch of an unchecked worker does not claim a state', async ({ page, controller }) => {
  await controller.open(page, link('local-new', 'weight-reading'));
  const visual = row(page, 'Visual reading');
  await expect(visual.getByRole('checkbox')).toBeChecked({ indeterminate: true });
  await expect(visual).toContainText('Not checked yet');
  await visual.getByRole('checkbox').check();
  await save(page).click();
  await expect(visual).toContainText(/Worker uses\s*On/);
  expect(actions(controller)[0].overrides).toEqual({ formats: { visual: true } });
});

test('search finds a setting by name and hides the rest', async ({ page, controller }) => {
  await controller.open(page, link('frame', 'worker-status'));
  const search = page.getByRole('searchbox', { name: 'Find a setting' });
  await search.fill('quantizer');
  await expect(row(page, 'GGUF quantizer')).toBeVisible();
  await expect(row(page, 'CPU threads')).toBeHidden();
  await expect(page.getByText('2 settings found')).toBeVisible();
  await search.fill('nothing like this');
  await expect(page.getByText('No setting of this worker has this name.')).toBeVisible();
  await search.fill('');
  await expect(row(page, 'CPU threads')).toBeVisible();
});

test('fixed settings are in one collapsed list with their reasons', async ({
  page,
  controller,
}) => {
  await controller.open(page, link('frame', 'worker-status'));
  const fixed = page.getByText('Settings that this page cannot change (3)');
  await expect(page.getByText('Mandated runtime pin.')).toBeHidden();
  await fixed.click();
  await expect(page.getByText('Mandated runtime pin.')).toBeVisible();
});

test('a saved setting that the worker does not use any more can be cleared', async ({
  page,
  controller,
}) => {
  controller.silent((data) => {
    const lane = data.workers['local-stale'].lanes[0];
    lane.fields.find((f) => f.name === 'min_free_ram_bytes').editable = false;
  });
  await controller.open(page, link('local-stale', 'resources'));
  await expect(row(page, 'Free RAM to keep')).toHaveCount(0);
  await page
    .getByRole('group', { name: 'Saved settings that this worker does not use' })
    .getByRole('button', { name: 'Clear these settings' })
    .click();
  await save(page).click();
  await expect(page.getByRole('button', { name: 'Clear these settings' })).toHaveCount(0);
  expect(actions(controller)[0].overrides).toEqual({});
});

const failure =
  (error_code, error = 'The source needs a record.') =>
  (data) => {
    data.jobs.push(
      detail(
        job('failed-read', 'weight_inspect', {
          host: 'frame',
          input_ids: ['big-hf'],
          state: 'failed',
          error,
          ...(error_code ? { error_code } : {}),
          options: { mode: 'inventory', offset: 0, limit: 128 },
        }),
      ),
    );
  };
for (const [code, label, error] of [
  ['weight_prepare_required', 'Prepare for weight reading'],
  ['weight_source_changed', 'Prepare again'],
  ['weight_proof_invalid', 'Prepare again'],
  ['setting_unavailable', 'Weight reading settings'],
  [
    null,
    'Weight reading settings',
    'Worker could not prepare the inputs; check source access, target storage and worker configuration',
  ],
])
  test(`a failed read links to weight reading: ${code ?? 'old message'}`, async ({
    page,
    controller,
  }) => {
    controller.silent(failure(code, error));
    await controller.open(page, 'jobs/failed-read');
    await page.getByRole('main').getByRole('link', { name: label, exact: true }).click();
    await expect(page).toHaveURL(
      /#\/settings\/infrastructure\?host=frame&section=weight-reading&model=big-hf$/,
    );
    await expect(page.getByRole('button', { name: 'Prepare for weight reading' })).toBeFocused();
  });

test('Weights offers the preparation and the settings of a large source', async ({
  page,
  controller,
}) => {
  controller.silent(failure('weight_prepare_required'));
  await controller.open(page, 'weights?source=big-hf');
  const source = page.getByRole('region', { name: 'Source' });
  await expect(source.getByRole('link', { name: 'Weight reading settings' })).toHaveAttribute(
    'href',
    '#/settings/infrastructure?host=frame&section=weight-reading&model=big-hf',
  );
  await source.getByRole('button', { name: 'Prepare for weight reading' }).click();
  await expect(source.getByRole('progressbar')).toBeVisible();
  controller.change((data) => endPreparation(data, 'big-hf'));
  await expect(source.getByText('Ready', { exact: true })).toBeVisible();
  await expect(source.getByRole('button', { name: 'Go to the tensor list' })).toBeVisible();
});

test('Weights does not ask for a record of a small source or a GGUF', async ({
  page,
  controller,
}) => {
  for (const id of ['small-st', 'gguf-frame']) {
    await controller.open(page, `weights?source=${id}`);
    await expect(page.getByRole('button', { name: 'Read tensor list' })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Prepare for weight reading' })).toHaveCount(0);
  }
});

for (const [name, route] of [
  ['two lanes', link('frame', 'weight-reading', 'big-hf')],
  ['an old worker', link('frame-old', 'worker-status')],
  ['a failed check', link('local-failed', 'resources')],
]) {
  test(`worker settings with ${name}: WCAG A/AA and no sideways scroll`, async ({
    page,
    controller,
  }) => {
    await controller.open(page, route);
    await expect(heading(page, 'Resources')).toBeVisible();
    for (const summary of await page.locator('#worker-settings details > summary').all())
      await summary.click();
    if (name !== 'an old worker') {
      await row(page, 'CPU threads').getByRole('textbox').fill('99');
      await row(page, 'CPU threads').getByRole('textbox').blur();
    }
    await page.evaluate(() => document.fonts.ready.then(() => undefined));
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
    ).toBeLessThanOrEqual(0);
    const { violations } = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'])
      .analyze();
    expect(
      violations.flatMap(({ id, nodes }) => nodes.map(({ target }) => ({ id, target }))),
    ).toEqual([]);
  });
}

test('the save bar does not cover the focused field', async ({ page, controller }) => {
  await controller.open(page, link('frame', 'resources'));
  await row(page, 'CPU threads').getByRole('textbox').fill('8');
  const bar = page.getByRole('region', { name: 'Unsaved worker settings' });
  for (let i = 0; i < 25; i++) {
    await page.keyboard.press('Tab');
    const covered = await page.evaluate(() => {
      const el = document.activeElement,
        bar = document.querySelector('#worker-settings .save-bar');
      if (!el || el === document.body || bar.contains(el)) return false;
      const a = el.getBoundingClientRect(),
        b = bar.getBoundingClientRect();
      return a.bottom > b.top + 1 && a.top < b.bottom - 1 ? el.outerHTML.slice(0, 120) : false;
    });
    expect(covered).toBe(false);
  }
  await expect(bar).toBeVisible();
});
