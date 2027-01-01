import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';
import { revision, SHA, uuid } from './mock/scratch.mjs';

const wcag = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const panel = (page) => page.getByRole('region', { name: /^Revision/ });

const sampleExport = (id, revSha, registered = {}) => ({
  id,
  schema: 'brewery.lora-export.v1',
  qualification: 'not release-qualified',
  source_kind: 'scratch_standalone',
  scratch_id: uuid(601),
  base_model_id: uuid(1),
  host: 'alpha',
  created_at_ms: Date.UTC(2026, 0, 2),
  library_model_ids: registered,
  report: {
    schema: 'brewery.lora-export.v1',
    qualification: 'not release-qualified',
    base_sha256: SHA,
    revision_sha256: revSha,
    options: {
      format: 'both',
      baseline: 'root',
      max_rank: 64,
      dtype: 'bf16',
      energy_threshold: 1,
      non_matrix_policy: 'error',
      exact_only: false,
      seed: 0,
    },
    architecture: 'llama',
    peft_dir: 'peft',
    gguf_file: 'adapter.gguf',
    files: [
      { path: 'peft/adapter_config.json', sha256: 'c'.repeat(64), bytes: 256 },
      { path: 'peft/adapter_model.safetensors', sha256: 'd'.repeat(64), bytes: 4096 },
      { path: 'adapter.gguf', sha256: 'e'.repeat(64), bytes: 4224 },
      { path: 'brewery_lora_manifest.json', sha256: 'f'.repeat(64), bytes: 512 },
    ],
    tensors: [
      {
        name: 'model.layers.0.mlp.down_proj.weight',
        shape: [8, 12],
        source_dtype: 'BF16',
        is_moe_3d: false,
        method: 'exact_sparse_columns',
        rank: 4,
        exact: true,
        delta_frobenius: 2.5,
        frobenius_error: 0,
        relative_frobenius_error: 0,
        max_abs_error: 0,
        energy_retained: 1,
        gguf_name: 'blk.0.ffn_down.weight',
      },
    ],
    skipped: [],
    max_rank_used: 4,
    all_exact: true,
    worst_relative_frobenius_error: 0,
    worst_max_abs_error: 0,
    total_parameters: 80,
    manifest_sha256: 'f'.repeat(64),
  },
});

test('the operator exports a scratch revision as LoRA and registers it in the Library after confirmation', async ({
  page,
  controller,
}) => {
  const revId = uuid(601);
  const expId = uuid(602);
  const revSha = SHA;
  const rev = revision(601, { method: 'rotate_neurons' });
  let stored = [];

  controller.respond('GET', '/api/scratch', { json: [rev] });
  controller.respond('GET', '/api/rotation-lists', { json: { rotation_lists: [] } });
  controller.respond('GET', `/api/scratch/${revId}/lora`, () => ({
    json: { lora_exports: stored },
  }));
  controller.respond('POST', `/api/scratch/${revId}/lora`, () => {
    const created = sampleExport(expId, revSha);
    stored = [created];
    return { status: 201, json: created };
  });
  controller.respond('POST', `/api/admin/lora-exports/${expId}/register`, () => {
    const updated = sampleExport(expId, revSha, { peft: uuid(701), gguf: uuid(702) });
    stored = [updated];
    return {
      status: 200,
      json: {
        lora_export: updated,
        models: [
          { id: uuid(701), name: 'rogue (peft)', host: 'alpha', path: '/lora/peft', kind: 'lora' },
          {
            id: uuid(702),
            name: 'rogue (gguf)',
            host: 'alpha',
            path: '/lora/adapter.gguf',
            kind: 'lora-gguf',
          },
        ],
      },
    };
  });

  await controller.open(page, `edits?rev=${revId}`);
  const loraSection = panel(page).locator('.lora-section');
  await expect(loraSection.getByRole('heading', { name: 'Export as LoRA' })).toBeVisible();
  await loraSection.getByText('Create LoRA export', { exact: true }).click();
  await loraSection.getByLabel('Both', { exact: true }).check();
  await loraSection.getByRole('button', { name: 'Export LoRA' }).click();

  await expect(loraSection).toContainText(expId);
  await expect(loraSection).toContainText('Exact');
  await expect(loraSection).toContainText('Not release-qualified');

  const [sent] = controller.requests('POST', `/api/scratch/${revId}/lora`);
  expect(sent.body.sha256).toBe(revSha);
  expect(sent.body.format).toBe('both');
  expect(sent.body.baseline).toBe('root');

  // Registration requires explicit confirmation.
  await loraSection.getByRole('button', { name: `Register LoRA ${expId} in Library` }).click();
  const confirm = loraSection.getByRole('group', { name: 'Register LoRA export in Library' });
  await expect(confirm.getByRole('button', { name: 'Cancel' })).toBeFocused();
  expect(controller.requests('POST', `/api/admin/lora-exports/${expId}/register`)).toEqual([]);

  await confirm.getByRole('button', { name: 'Register (peft, gguf)' }).click();
  await expect(loraSection).toContainText('Registered in Library:');
  await expect(loraSection).toContainText(uuid(701));
  await expect(loraSection).toContainText(uuid(702));

  const { violations } = await new AxeBuilder({ page })
    .include('.lora-section')
    .withTags(wcag)
    .analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth - innerWidth),
  ).toBeLessThanOrEqual(1);
});
