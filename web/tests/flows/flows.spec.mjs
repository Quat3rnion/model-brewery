import AxeBuilder from '@axe-core/playwright';
import { test, expect } from './fixtures.mjs';

const wcagAA = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const sha = 'a'.repeat(64);
const now = Date.UTC(2026, 0, 1, 12, 0, 0);

async function checkA11y(page) {
  const { violations } = await new AxeBuilder({ page }).include('main').withTags(wcagAA).analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
}

function makePausedFlow() {
  return {
    id: 'flow-fixture-1',
    name: 'qwen4-release',
    status: 'awaiting_approval',
    preauthorize_publish: false,
    fail_fast: true,
    qualification: 'not release-qualified',
    created_at_ms: now,
    updated_at_ms: now + 60_000,
    steps: [
      {
        step_id: 'stock_convert',
        kind: 'convert',
        depends_on: [],
        config: { source: { model_id: 'source-a' }, format: 'gguf', options: { preset: 'Q8_0' } },
        status: 'succeeded',
        child_ref: { conversion_id: 'conv-stock-1' },
        outputs: {
          artifact_model_id: 'model-stock-1',
          format: 'gguf',
          quality_status: 'passed',
          sha256: sha,
        },
        started_at_ms: now,
        finished_at_ms: now + 20_000,
      },
      {
        step_id: 'create_scratch',
        kind: 'create_scratch',
        depends_on: [],
        config: { source: { model_id: 'source-a' } },
        status: 'succeeded',
        child_ref: { scratch_id: 'scratch-1' },
        outputs: { scratch_id: 'scratch-1', sha256: sha },
        started_at_ms: now,
        finished_at_ms: now + 1_000,
      },
      {
        step_id: 'rotation_search',
        kind: 'rotation_search',
        depends_on: ['create_scratch'],
        config: {
          source: { from_step: 'create_scratch', output: 'scratch_id' },
          set: 'refusal-screen',
        },
        status: 'succeeded',
        child_ref: { rotation_search_id: 'rs-1' },
        outputs: { final_revision_id: 'rev-final-1', accepted_rounds: 2, sha256: sha },
        started_at_ms: now + 1_000,
        finished_at_ms: now + 40_000,
      },
      {
        step_id: 'ablit_convert',
        kind: 'convert',
        depends_on: ['rotation_search'],
        config: {
          source: { from_step: 'rotation_search', output: 'final_revision_id' },
          format: 'gguf',
          options: { preset: 'Q8_0' },
        },
        status: 'succeeded',
        child_ref: { conversion_id: 'conv-ablit-1' },
        outputs: {
          private_gguf: 'rev-final-1',
          format: 'gguf',
          quality_status: 'not_checked',
          sha256: sha,
        },
        started_at_ms: now + 40_000,
        finished_at_ms: now + 60_000,
      },
      {
        step_id: 'approval_gate',
        kind: 'approval_gate',
        depends_on: ['stock_convert', 'ablit_convert'],
        config: { skippable_when_preauthorized: false },
        status: 'waiting_approval',
        outputs: {
          preauth_blocked_reason:
            "upstream convert 'ablit_convert' quality_status is 'not_checked', not 'passed'",
        },
        started_at_ms: now + 60_000,
      },
      {
        step_id: 'upload_stock',
        kind: 'publish_hf',
        depends_on: ['approval_gate'],
        config: {
          source: { from_step: 'stock_convert', output: 'artifact_model_id' },
          repo_id: 'org/model-q8',
        },
        status: 'pending',
      },
      {
        step_id: 'upload_ablit',
        kind: 'publish_hf',
        depends_on: ['approval_gate'],
        config: {
          source: { from_step: 'ablit_convert', output: 'private_gguf' },
          repo_id: 'org/model-ablit-q8',
        },
        status: 'pending',
      },
    ],
    child_state: {
      stock_convert: {
        kind: 'conversion',
        id: 'conv-stock-1',
        state: 'succeeded',
        stage: 'verify',
        quality_status: 'passed',
        quality_reason: null,
        artifact_model_id: 'model-stock-1',
        error: null,
      },
      ablit_convert: {
        kind: 'conversion',
        id: 'conv-ablit-1',
        state: 'succeeded',
        stage: 'verify',
        quality_status: 'not_checked',
        quality_reason: 'host has no gguf_quality check',
        artifact_model_id: null,
        error: null,
      },
    },
  };
}

test('template launches branching DAG, pauses at approval gate, approves, and shows live upload MB/s progress', async ({
  page,
  controller,
}) => {
  controller.respond('GET', '/api/settings/hf-token', {
    json: { configured: true, updated_at_ms: now, hint: 'hf_f...9z' },
  });
  controller.respond('GET', '/api/evaluation-sets', {
    json: { sets: [{ name: 'refusal-screen', kind: 'contrast', rows: 32 }], generation_sets: [] },
  });

  let activeFlow = null;
  let uploadSample = 0;

  controller.respond('GET', '/api/flows', () => ({
    json: { flows: activeFlow ? [activeFlow] : [], next_cursor: null },
  }));
  controller.respond('POST', '/api/flows', () => {
    activeFlow = makePausedFlow();
    return { status: 201, json: activeFlow };
  });
  controller.respond('GET', '/api/flows/flow-fixture-1', () => {
    if (!activeFlow) return { status: 404, json: { error: 'flow not found', code: 'not_found' } };
    if (activeFlow.status === 'succeeded') {
      return {
        json: {
          ...activeFlow,
          child_state: {
            ...activeFlow.child_state,
            upload_stock: {
              kind: 'job',
              id: 'job-pub-1',
              state: 'succeeded',
              progress: 'Uploading file 3/3',
              error: null,
              progress_detail: {
                phase: 'hf_publish_upload',
                unit: 'bytes',
                completed: 1_000_000_000,
                total: 1_000_000_000,
                current_file: 'model-00003.gguf',
                files_completed: 3,
                files_total: 3,
                input_index: null,
                input_count: null,
                updated_at_ms: now + 65_000,
                estimated: false,
              },
            },
          },
        },
      };
    }
    if (activeFlow.status === 'running') {
      uploadSample += 1;
      const detail =
        uploadSample === 1
          ? {
              phase: 'hf_publish_upload',
              unit: 'bytes',
              completed: 100_000_000,
              total: 1_000_000_000,
              current_file: 'model-00001.gguf',
              files_completed: 1,
              files_total: 3,
              input_index: null,
              input_count: null,
              updated_at_ms: now + 61_000,
              estimated: false,
            }
          : {
              phase: 'hf_publish_upload',
              unit: 'bytes',
              completed: 192_000_000,
              total: 1_000_000_000,
              current_file: 'model-00001.gguf',
              files_completed: 1,
              files_total: 3,
              input_index: null,
              input_count: null,
              updated_at_ms: now + 62_000,
              estimated: false,
            };
      return {
        json: {
          ...activeFlow,
          child_state: {
            ...activeFlow.child_state,
            upload_stock: {
              kind: 'job',
              id: 'job-pub-1',
              state: 'running',
              progress: 'Uploading file 1/3',
              error: null,
              progress_detail: detail,
            },
          },
        },
      };
    }
    return { json: activeFlow };
  });
  controller.respond('POST', '/api/flows/flow-fixture-1/steps/approval_gate/approve', () => {
    const { child_state: _omitted, ...bare } = activeFlow;
    activeFlow = {
      ...activeFlow,
      status: 'running',
      steps: activeFlow.steps.map((s) =>
        s.step_id === 'approval_gate'
          ? {
              ...s,
              status: 'succeeded',
              approved_by: 'operator',
              approved_at_ms: now + 61_000,
              override_reason: 'Checked manually.',
            }
          : s.step_id === 'upload_stock'
            ? {
                ...s,
                status: 'running',
                child_ref: { job_id: 'job-pub-1' },
                started_at_ms: now + 61_000,
              }
            : s,
      ),
    };
    const { child_state: _ignored, ...reply } = activeFlow;
    void _omitted;
    void _ignored;
    return { json: { ...bare, ...reply } };
  });

  await controller.open(page, 'flows');
  await expect(page.getByRole('heading', { level: 1, name: 'Flows', exact: true })).toBeVisible();
  await expect(page.getByText('not release-qualified', { exact: false }).first()).toBeVisible();

  await page.getByLabel('Flow name').fill('qwen4-release');
  await page.getByLabel('Source model').selectOption('source-a');
  await page.getByLabel('Evaluation set').fill('refusal-screen');
  await page.getByLabel('Stock Hugging Face repo').fill('org/model-q8');
  await page.getByLabel('Abliterated Hugging Face repo').fill('org/model-ablit-q8');
  await page.getByLabel('Pre-authorize Hugging Face upload if all upstream checks pass').check();
  await checkA11y(page);

  await page.getByRole('button', { name: 'Start flow' }).click();
  await expect.poll(() => controller.requests('POST', '/api/flows').length).toBe(1);
  const sent = controller.requests('POST', '/api/flows')[0];
  expect(sent.headers['idempotency-key']).toBeTruthy();
  expect(sent.body.preauthorize_publish).toBe(true);
  expect(sent.body.steps.map((s) => s.step_id)).toEqual([
    'stock_convert',
    'create_scratch',
    'rotation_search',
    'ablit_convert',
    'approval_gate',
    'upload_stock',
    'upload_ablit',
  ]);

  await expect(page.getByRole('heading', { name: 'qwen4-release' })).toBeVisible();
  await expect(page.getByText('Waiting for approval', { exact: true }).first()).toBeVisible();
  await checkA11y(page);

  // ablit_convert is not_checked, so Approve & Upload stays disabled until an override reason is entered.
  const approveButton = page.getByRole('button', { name: 'Approve & Upload' });
  await expect(approveButton).toBeDisabled();
  await expect(page.getByText(/Enter an override reason above/i)).toBeVisible();
  const detailReadsBeforeApprove = controller.requests('GET', '/api/flows/flow-fixture-1').length;

  await page.getByLabel(/Override reason/).fill('Checked manually.');
  await expect(approveButton).toBeEnabled();
  await approveButton.click();
  await expect
    .poll(
      () =>
        controller.requests('POST', '/api/flows/flow-fixture-1/steps/approval_gate/approve').length,
    )
    .toBe(1);
  expect(
    controller.requests('POST', '/api/flows/flow-fixture-1/steps/approval_gate/approve')[0].body,
  ).toEqual({
    override_reason: 'Checked manually.',
  });
  // Returning a bare Flow triggers an immediate detail refresh to pull live child_state.
  await expect
    .poll(() => controller.requests('GET', '/api/flows/flow-fixture-1').length)
    .toBeGreaterThan(detailReadsBeforeApprove);

  await expect(page.getByRole('progressbar', { name: /Upload Stock/ })).toBeVisible();
  await page.evaluate(() => window.dispatchEvent(new Event('online')));
  await expect(page.getByText(/92\.0 MB\/s/)).toBeVisible();
  await checkA11y(page);

  // Once publish_hf finishes, show stepOutputSummary (repo_id, commit, sha256) even if stale progress_detail remains.
  const commitHash = 'b'.repeat(64);
  activeFlow = {
    ...activeFlow,
    status: 'succeeded',
    finished_at_ms: now + 66_000,
    steps: activeFlow.steps.map((s) =>
      s.step_id === 'upload_stock'
        ? {
            ...s,
            status: 'succeeded',
            finished_at_ms: now + 66_000,
            outputs: {
              repo_id: 'org/model-q8',
              commit: commitHash,
              source_sha256: sha,
              sha256: sha,
            },
          }
        : s.step_id === 'upload_ablit'
          ? { ...s, status: 'succeeded', finished_at_ms: now + 66_000 }
          : s,
    ),
  };
  await page.evaluate(() => window.dispatchEvent(new Event('online')));
  await expect(page.getByRole('progressbar', { name: /Upload Stock/ })).toHaveCount(0);
  await expect(
    page.getByText(`commit ${commitHash.slice(0, 12)}…`, { exact: false }),
  ).toBeVisible();
});

test('missing encrypted HF publishing token blocks launching a publishing flow', async ({
  page,
  controller,
}) => {
  await controller.open(page, 'flows');
  await page.getByLabel('Source model').selectOption('source-a');
  await page.getByLabel('Evaluation set').fill('refusal-screen');
  await page.getByLabel('Stock Hugging Face repo').fill('org/model-q8');
  await page.getByLabel('Abliterated Hugging Face repo').fill('org/model-ablit-q8');
  await expect(page.getByRole('button', { name: 'Start flow' })).toBeDisabled();
  await expect(page.getByText(/publishing token in Settings/i)).toBeVisible();
});

test('Settings manages encrypted HF publishing token without rendering plaintext', async ({
  page,
  controller,
}) => {
  const secret = ['hf', 'syntheticVaultSecret1234'].join('_');
  await controller.open(page, 'settings');
  const section = page.getByRole('region', { name: 'Encrypted Hugging Face publishing token' });
  await expect(section.getByText('Not configured', { exact: true })).toBeVisible();

  await section.getByLabel('New publishing token').fill(secret);
  await section.getByRole('button', { name: 'Save publishing token' }).click();
  await expect(section.getByText('Configured', { exact: true })).toBeVisible();
  await expect(section.getByLabel('New publishing token')).toHaveValue('');
  expect(await page.content()).not.toContain(secret);
  await checkA11y(page);

  await section.getByRole('button', { name: 'Clear publishing token' }).click();
  await section.getByRole('button', { name: 'Confirm clear' }).click();
  await expect(section.getByText('Not configured', { exact: true })).toBeVisible();
  expect(controller.requests('DELETE', '/api/settings/hf-token')).toHaveLength(1);
});

test('Flow Builder supports Heretic, Norm-Preserving Biprojected, and Contrastive LoRA / DPO with step-card outputs', async ({
  page,
  controller,
}) => {
  controller.respond('GET', '/api/settings/hf-token', {
    json: { configured: true, updated_at_ms: now, hint: 'hf_f...9z' },
  });
  controller.respond('GET', '/api/evaluation-sets', {
    json: { sets: [{ name: 'refusal-fit', kind: 'contrast', rows: 64 }], generation_sets: [] },
  });
  controller.respond('GET', '/api/directions', {
    json: {
      directions: [
        {
          id: 'dir-v2-1',
          version: 2,
          origin: 'fitted',
          model_id: 'source-a',
          model_sha256: sha,
          created_at_ms: now,
        },
      ],
    },
  });

  const multiMethodFlow = {
    id: 'flow-multi-1',
    name: 'multi-method-check',
    status: 'succeeded',
    preauthorize_publish: false,
    fail_fast: true,
    qualification: 'not release-qualified',
    created_at_ms: now,
    updated_at_ms: now + 90_000,
    finished_at_ms: now + 90_000,
    steps: [
      {
        step_id: 'create_scratch',
        kind: 'create_scratch',
        depends_on: [],
        config: { source: { model_id: 'source-a' } },
        status: 'succeeded',
        outputs: { scratch_id: 'scr-root-1', sha256: sha },
      },
      {
        step_id: 'heretic',
        kind: 'heretic',
        depends_on: ['create_scratch'],
        config: {
          source: { from_step: 'create_scratch', output: 'scratch_id' },
          profile: 'noslop-dolly',
          trials: 2,
          trial_index: 0,
          seed: 7,
        },
        status: 'succeeded',
        child_ref: { job_id: 'job-heretic-1' },
        outputs: { scratch_id: 'scr-heretic-1', sha256: sha, job_id: 'job-heretic-1' },
      },
      {
        step_id: 'biprojected_abliterate',
        kind: 'biprojected_abliterate',
        depends_on: ['create_scratch'],
        config: {
          source: { from_step: 'create_scratch', output: 'scratch_id' },
          evaluation_set: 'refusal-fit',
          variant: 'norm_preserving',
          first_layer: 8,
          last_layer: 24,
        },
        status: 'succeeded',
        child_ref: { direction_job_id: 'job-dir-1' },
        outputs: {
          scratch_id: 'scr-bip-1',
          sha256: sha,
          selected_layer: 14,
          variant: 'norm_preserving',
        },
      },
      {
        step_id: 'contrastive_lora',
        kind: 'contrastive_lora',
        depends_on: ['create_scratch'],
        config: {
          source: { from_step: 'create_scratch', output: 'scratch_id' },
          set: 'refusal-fit',
          rank: 16,
          steps: 80,
        },
        status: 'succeeded',
        child_ref: { job_id: 'job-clora-1' },
        outputs: {
          scratch_id: 'scr-clora-1',
          sha256: sha,
          final_loss: 0.321,
          mean_kl: 0.045,
          job_id: 'job-clora-1',
        },
      },
    ],
  };

  let createdCount = 0;
  controller.respond('GET', '/api/flows', () => ({
    json: { flows: createdCount > 0 ? [multiMethodFlow] : [], next_cursor: null },
  }));
  controller.respond('GET', '/api/flows/flow-multi-1', () => ({ json: multiMethodFlow }));
  controller.respond('POST', '/api/flows', () => {
    createdCount += 1;
    return { status: 201, json: multiMethodFlow };
  });

  await controller.open(page, 'flows');
  await page.getByLabel('Source model').selectOption('source-a');
  await page.getByLabel('Stock Hugging Face repo').fill('org/model-q8');
  await page.getByLabel('Abliterated Hugging Face repo').fill('org/model-ablit-q8');

  // 1. Heretic
  await page.getByLabel('Abliteration method').selectOption('heretic');
  await page.getByLabel('Offline Heretic profile').fill('noslop-dolly');
  await page.getByLabel('Heretic trials (1–64)').fill('2');
  await page.getByLabel('Heretic seed').fill('7');
  await checkA11y(page);
  await page.getByRole('button', { name: 'Start flow' }).click();
  await expect.poll(() => controller.requests('POST', '/api/flows').length).toBe(1);
  expect(controller.requests('POST', '/api/flows')[0].body.steps[2]).toMatchObject({
    step_id: 'heretic',
    kind: 'heretic',
    config: { profile: 'noslop-dolly', trials: 2, seed: 7 },
  });

  // Verify FlowRun renders all 3 new step kinds cleanly and passes WCAG 2.2 AA
  await expect(page.getByRole('heading', { name: 'Heretic', exact: true })).toBeVisible();
  await expect(
    page.getByRole('heading', { name: 'Norm-Preserving Biprojected', exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole('heading', { name: 'Contrastive LoRA / DPO', exact: true }),
  ).toBeVisible();
  await expect(page.getByText(/variant norm_preserving · layer 14/)).toBeVisible();
  await expect(page.getByText(/loss 0\.3210 · KL 0\.0450/)).toBeVisible();
  await checkA11y(page);

  // 2. Norm-Preserving Biprojected
  await page.getByRole('button', { name: '+ New Flow' }).click();
  await page.getByLabel('Source model').selectOption('source-a');
  await page.getByLabel('Stock Hugging Face repo').fill('org/model-q8');
  await page.getByLabel('Abliterated Hugging Face repo').fill('org/model-ablit-q8');
  await page.getByLabel('Abliteration method').selectOption('biprojected_abliterate');
  await page.getByLabel('Evaluation set').fill('refusal-fit');
  await checkA11y(page);
  await page.getByRole('button', { name: 'Start flow' }).click();
  await expect.poll(() => controller.requests('POST', '/api/flows').length).toBe(2);
  expect(controller.requests('POST', '/api/flows')[1].body.steps[2]).toMatchObject({
    step_id: 'biprojected_abliterate',
    kind: 'biprojected_abliterate',
    config: { evaluation_set: 'refusal-fit', variant: 'norm_preserving' },
  });

  // 3. Contrastive LoRA / DPO
  await page.getByRole('button', { name: '+ New Flow' }).click();
  await page.getByLabel('Source model').selectOption('source-a');
  await page.getByLabel('Stock Hugging Face repo').fill('org/model-q8');
  await page.getByLabel('Abliterated Hugging Face repo').fill('org/model-ablit-q8');
  await page.getByLabel('Abliteration method').selectOption('contrastive_lora');
  await page.getByLabel('Evaluation set (fit split only)').fill('refusal-fit');
  await page.getByLabel('LoRA rank (4–64)').fill('16');
  await page.getByLabel('Steps (10–500)').fill('80');
  await checkA11y(page);
  await page.getByRole('button', { name: 'Start flow' }).click();
  await expect.poll(() => controller.requests('POST', '/api/flows').length).toBe(3);
  expect(controller.requests('POST', '/api/flows')[2].body.steps[2]).toMatchObject({
    step_id: 'contrastive_lora',
    kind: 'contrastive_lora',
    config: { set: 'refusal-fit', rank: 16, steps: 80, merge: true },
  });
});
