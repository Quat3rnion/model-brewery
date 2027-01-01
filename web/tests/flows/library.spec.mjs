import { test, expect } from './fixtures.mjs';
import { libraryWeights } from './mock/library-weights.mjs';
import { job, scenario } from './mock/scenarios.mjs';

const convert = (id, preset) =>
  job(id, 'convert', { state: 'succeeded', input_ids: ['source-a'], options: { preset } });
const output = (id, jobId, fields = {}) => ({
  id,
  name: `Converted GGUF (${jobId})`,
  host: 'worker-a',
  kind: 'gguf',
  path: `/fixtures/${jobId}/converted.gguf`,
  job_id: jobId,
  ...fields,
});

function manyOutputs(controller) {
  const data = scenario('live-shaped');
  data.jobs.push(convert('c-1', 'IQ2_M'), convert('c-2', 'Q8_0'));
  data.models.unshift(...Array.from({ length: 30 }, (_, i) => output(`filler-${i}`, `gone-${i}`)));
  data.models.push(
    output('out-1', 'c-1'),
    output('out-2', 'c-2'),
    output('big', 'gone-big', { bytes: 30 * 1024 ** 3 }),
  );
  controller.respond('GET', '/api/state', { json: data });
  return data;
}

test('Converted outputs show their preset in the Library, its filter and a model picker', async ({
  page,
  controller,
}) => {
  manyOutputs(controller);
  await controller.open(page, 'library');
  const table = page.getByRole('table', { name: /Library entries/ });
  await page.getByRole('searchbox', { name: 'Filter entries' }).fill('iq2_m');
  await expect(table.getByText('Converted GGUF (c-1) · IQ2_M', { exact: true })).toBeVisible();
  await expect(table.getByText(/c-2/)).toHaveCount(0);
  await controller.open(page, 'compare');
  const picker = page.getByRole('combobox', { name: 'Model A' });
  await picker.fill('q8_0');
  await expect(page.getByRole('option')).toHaveText([/^Converted GGUF \(c-2\) · Q8_0/]);
});

test('An entry link brings the entry into view and focus to the list', async ({
  page,
  controller,
}) => {
  manyOutputs(controller);
  await controller.open(page, 'library?entry=out-1');
  const heading = page.getByRole('heading', { name: /^Library entries/ });
  await expect(heading).toBeFocused();
  const table = page.getByRole('table', { name: /Library entries/ });
  await expect(table.getByRole('row').filter({ hasText: 'c-1' })).toBeInViewport();
  await expect(page.getByText('Showing 1 entry from a link.')).toBeVisible();
  await expect(page.getByRole('searchbox', { name: 'Filter entries' })).toHaveValue('');
  await page.getByRole('button', { name: 'Show all entries' }).press('Enter');
  await expect(table.getByText(/c-2/).first()).toBeVisible();
  await expect(heading).toBeFocused();
  await expect(page).toHaveURL(/#\/library$/);
  await page.evaluate(() => {
    location.hash = '#/library?entry=removed';
  });
  await expect(page.getByText('This entry is not in the Library.')).toBeVisible();
});

test('Lineage does not offer a checkpoint above its size limit', async ({ page, controller }) => {
  manyOutputs(controller);
  await controller.open(page, 'library');
  const panel = page.getByRole('region', { name: 'Model lineage' });
  await panel.getByText('Model lineage', { exact: true }).click();
  await expect(panel.getByText(/up to 8 GiB for each checkpoint/)).toBeVisible();
  await expect(
    panel.getByRole('option', { name: /gone-big.*30\.0 GiB: larger than 8 GiB/ }).first(),
  ).toHaveAttribute('disabled', '');
});

test('A removal error stays beside its entry', async ({ page, controller }) => {
  libraryWeights(controller);
  controller.respond('DELETE', '/api/models/downloaded', {
    status: 409,
    json: { error: 'A job uses this entry.' },
  });
  await controller.open(page, 'library');
  await page.getByRole('button', { name: 'Remove Verified GGUF from library' }).click();
  await page.getByRole('button', { name: 'Remove entry' }).click();
  await expect(page.getByRole('group', { name: 'Confirm removal' }).getByRole('alert')).toHaveText(
    'A job uses this entry.',
  );
});

test('Saving a prompt names what is missing and confirms the save', async ({
  page,
  controller,
}) => {
  await controller.open(page, 'library');
  const form = page.getByRole('region', { name: 'Save a prompt' });
  await form.getByRole('button', { name: 'Save prompt' }).click();
  const name = form.getByRole('textbox', { name: 'Name' });
  await expect(name).toBeFocused();
  await expect(name).toHaveAccessibleDescription('Enter a name.');
  await name.fill('Greeting');
  await form.getByRole('button', { name: 'Save prompt' }).click();
  await expect(form.getByRole('textbox', { name: 'Prompt text' })).toBeFocused();
  expect(controller.requests('POST', '/api/prompts')).toHaveLength(0);
  await form.getByRole('textbox', { name: 'Prompt text' }).fill('Say hello.');
  await form.getByRole('button', { name: 'Save prompt' }).press('Enter');
  await expect(form.getByText('Saved prompt “Greeting”.')).toBeVisible();
  await expect(form.getByRole('button', { name: 'Save prompt' })).toBeFocused();
});

test('The registration draft survives a visit to another section', async ({ page, controller }) => {
  await controller.open(page, 'library');
  await page.getByRole('combobox', { name: 'Path on host' }).fill('/models/new.gguf');
  const nav = page.getByRole('navigation', { name: 'Sections' });
  await nav.getByRole('link', { name: 'Compare', exact: true }).click();
  await nav.getByRole('link', { name: 'Library', exact: true }).click();
  await expect(page.getByRole('combobox', { name: 'Path on host' })).toHaveValue(
    '/models/new.gguf',
  );
});

test('A button that only looks active is styled as disabled', async ({ page, controller }) => {
  libraryWeights(controller);
  let release;
  controller.respond(
    'DELETE',
    '/api/models/downloaded',
    () =>
      new Promise((resolve) => {
        release = () => resolve({ status: 204 });
      }),
  );
  await controller.open(page, 'library');
  await page.getByRole('button', { name: 'Remove Verified GGUF from library' }).click();
  await page.getByRole('button', { name: 'Remove entry' }).click();
  const busy = page.getByRole('button', { name: 'Removing…' });
  await expect(busy).toHaveCSS('opacity', '0.5');
  await expect(busy).toHaveCSS('cursor', 'not-allowed');
  release();
});
