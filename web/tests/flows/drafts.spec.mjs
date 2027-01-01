// Drafts must survive a failed job, a changed file with a reason, and a visit to Profiles.
import { test, expect } from './fixtures.mjs';

const tensor = 'blk.0.ffn_down.weight';
const button = (page, name) => page.getByRole('button', { name, exact: true });

async function openTile(page, controller) {
  controller.load('weight-reads');
  await controller.open(page, 'weights?source=gguf-a');
  await button(page, 'Read tensor list').click();
  await page.getByRole('option', { name: /^blk\.0\.ffn_down\.weight,/ }).click();
  await button(page, 'Read tile').click();
  await page.getByRole('gridcell').first().click();
  await page.getByText('Exact value', { exact: true }).click();
  await page.getByLabel('Exact value or change').fill('0.1');
  await button(page, 'Set to value').click();
}

test('a typed value stays beside the stored value and is sent as typed, and a failed proposal gives the edits back', async ({
  page,
  controller,
}) => {
  await openTile(page, controller);
  const draft = page.getByRole('table', { name: 'Edits in this proposal' });
  await expect(draft.getByRole('row').nth(1)).toContainText(
    /Set to 0\.1\s*Stored as 0\.1000000014/,
  );
  await button(page, 'Create proposal').click();
  await expect
    .poll(() => controller.requests('POST', '/api/jobs').at(-1).body.options.edits)
    .toEqual([{ tensor, index: [0, 0], op: 'set', value: 0.1 }]);
  await expect(page.getByRole('heading', { name: /^Proposal \(0 of/ })).toBeVisible();
  const queued = page.getByRole('region', { name: 'Review and apply' });
  await queued.getByRole('button', { name: /^Cancel job/ }).click();
  await queued.getByRole('button', { name: 'Confirm cancel' }).click();
  await expect(
    page.getByText('1 of 1 edit is back in this draft.', { exact: false }),
  ).toBeVisible();
  await expect(draft.getByRole('row').nth(1)).toContainText('Set to 0.1');
});

test('a changed source file says how many edits it removed, and keeps them as text', async ({
  page,
  controller,
}) => {
  await openTile(page, controller);
  await expect(page.getByRole('heading', { name: /^Proposal \(1 of/ })).toBeVisible();
  const other = 'c'.repeat(64);
  const post = {};
  controller.respond('POST', '/api/jobs', ({ body }) => {
    Object.assign(post, {
      id: 'read-new',
      kind: body.kind,
      host: body.host,
      input_ids: body.input_ids,
      options: body.options,
      state: 'succeeded',
      progress: null,
      has_result: true,
      created_at: Date.now(),
      updated_at: Date.now(),
      events: [],
    });
    return { status: 201, json: post };
  });
  controller.respond('GET', '/api/jobs/read-new', () => ({
    json: {
      ...post,
      result: {
        report: {
          mode: 'inventory',
          source_format: 'gguf',
          source_sha256: other,
          offset: 0,
          total: 1,
          next_offset: null,
          tensors: [{ name: tensor, dtype: 'F32', shape: [2, 33] }],
        },
      },
    },
  }));
  await button(page, 'Read from page 1').click();
  const note = page.getByRole('status').filter({ hasText: 'The source file changed' });
  await expect(note).toContainText('1 visual edit was removed');
  await note.getByText('Removed edits as text').click();
  await expect(note).toContainText(`${tensor} 0,0 set 0.1`);
  await expect(page.getByRole('heading', { name: /^Proposal \(0 of/ })).toBeVisible();
});

test('the Convert form stays when the operator opens Profiles and comes back', async ({
  page,
  controller,
}) => {
  await controller.open(page, 'convert');
  await page.getByRole('combobox', { name: 'Source checkpoint' }).first().click();
  await page.getByRole('option', { name: /Fixture checkpoint/ }).click();
  await page.getByText('Advanced options').first().click();
  await page.locator('#wf-seed').fill('42');
  await page.getByRole('link', { name: /Edit profiles|Create a custom profile/ }).click();
  await expect(page.getByRole('heading', { name: 'Conversion profiles' })).toBeVisible();
  await page.getByRole('link', { name: 'Back to Convert' }).click();
  await expect(page.locator('#wf-source')).toHaveValue('Fixture checkpoint');
  await expect(page.locator('#wf-seed')).toHaveValue('42');
  // A link that names another source starts a new form.
  await page.evaluate(() => {
    location.hash = '#/library';
  });
  await expect(page.getByRole('heading', { name: 'Library', exact: true })).toBeVisible();
  await page.evaluate(() => {
    location.hash = '#/convert?model=gguf-a';
  });
  await expect(page.locator('#wf-source')).toHaveValue('Fixture GGUF');
  await expect(page.locator('#wf-seed')).toHaveValue('');
});
