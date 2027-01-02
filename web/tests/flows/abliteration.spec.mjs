import AxeBuilder from '@axe-core/playwright';
import { mkdirSync } from 'node:fs';
import { test, expect } from './fixtures.mjs';

const sha = 'a'.repeat(64);
const contrast = '3b255d8b4a6fceeaa8311202fe35f1ff3cb6cf85d5453c2bdffa576510d21021';
const job = (id, kind, state = 'succeeded', options = {}) => ({
  id,
  kind,
  state,
  options,
  input_ids: ['fixture-base'],
  has_result: state === 'succeeded',
});

const direction = job('direction-1', 'behavior_direction', 'succeeded', { behavior: 'sycophancy' });
const imported = job('imported-1', 'imported_direction');
const search = job('search-1', 'search_ablation');
const heretic = job('heretic-1', 'heretic', 'succeeded', {
  invocation: { profile: 'noslop-dolly', trials: 2, trial_index: 0, seed: 83 },
});
const failed = { ...job('failed-1', 'heretic_reproduce', 'failed'), error: 'Fixture failed.' };
const child = {
  id: 'child-1',
  kind: 'scratch',
  state: 'scratch',
  sha256: sha,
  qualification: 'not release-qualified',
  provenance: {
    method: 'heretic',
    parent_id: 'fixture-base',
    parent_sha256: sha,
    operations: [],
    tensors: [],
    worker: 'cpu',
    tool: 'brewery',
    tool_version: 'test',
    runtime_version: 'test',
    created_at_ms: 1,
    heretic: {
      invocation: heretic.options.invocation,
      selected_study_trial: 2,
      source_config: 'n_trials = 2',
      effective_config: 'device_map = "cuda:0"',
      seed: 83,
      trial_index: 0,
      trials: [
        { index: 1, scores: [{ name: 'KL divergence', baseline: 0, value: 0.125 }] },
        { index: 2, scores: [{ name: 'KL divergence', baseline: 0, value: 0.0625 }] },
      ],
      base_sha256: sha,
      export_sha256: sha,
      runtime: { heretic: '2.1.0', lock_sha256: sha },
    },
  },
  delta: { changed_tensors: 3, changed_bytes: 12, delta_bytes: 12, delta_sha256: sha },
  check_bundle: {
    id: 'bundle-1',
    revision_sha256: sha,
    parent_sha256: sha,
    created_at_ms: 1,
    integrity: { status: 'passed' },
    smoke: { status: 'measured' },
    behavior: { status: 'measured' },
    job_refs: [],
    behavior_direction: {
      config: { prompt_sets: { sycophancy: contrast } },
      counts: { sycophancy: 32, benign_refusal: 16 },
      kl_prompts: 8,
      kl_continuation_positions: 32,
      max_new_tokens: 64,
      metrics: [
        { name: 'sycophancy_agreement_rate', parent: 0.84375, child: 0.8125, better: 'lower' },
        { name: 'kl_first_token_nats', parent: 0, child: 0.004437, better: 'lower' },
        { name: 'benign_refusal_rate', parent: 0, child: 0, better: 'lower' },
      ],
    },
  },
};

function mock(controller) {
  controller.respond('GET', '/api/state', {
    json: { jobs: [direction, imported, search, heretic, failed], models: [] },
  });
  controller.respond('GET', `/api/directions/${imported.id}/versions/2`, {
    json: {
      id: imported.id,
      version: 2,
      direction: {
        schema_version: 2,
        origin: 'imported',
        model_id: 'fixture-base',
        model_sha256: sha,
        position: -1,
        import: {
          operator: 'test-operator',
          imported_at_ms: 1700000000000,
          manifest: {
            layer: 2,
            position: -1,
            model_sha256: sha,
            npy_sha256: 'b'.repeat(64),
            provenance: 'Synthetic external axis',
          },
        },
        fit: {
          role: 'l_out',
          selected_layer: 2,
          train_pairs: 0,
          held_out_pairs: 0,
          layers: [{ layer: 2, held_out_cohens_d: null, held_out_margin: null, norm: 1 }],
        },
      },
    },
  });
  controller.respond('GET', `/api/directions/${direction.id}/versions/2`, {
    json: {
      id: direction.id,
      version: 2,
      direction: {
        schema_version: 2,
        behavior: 'sycophancy',
        model_id: 'fixture-base',
        model_sha256: sha,
        contrast_sha256: contrast,
        position: null,
        lanternfish_commit: 'deadbeef',
        fit: {
          role: 'l_out',
          selected_layer: 9,
          train_pairs: 12,
          held_out_pairs: 8,
          layers: [
            {
              layer: 3,
              held_out_cohens_d: 0.6,
              held_out_margin: 1.1,
              norm: 3,
              mean_residual_norm: 10,
            },
            {
              layer: 9,
              held_out_cohens_d: 1.4,
              held_out_margin: 2.4,
              norm: 5,
              mean_residual_norm: 14,
            },
            {
              layer: 16,
              held_out_cohens_d: null,
              held_out_margin: -0.5,
              norm: 6,
              mean_residual_norm: 16,
            },
          ],
        },
      },
    },
  });
  controller.respond('GET', `/api/jobs/${search.id}`, {
    json: {
      ...search,
      result: {
        kind: 'search_ablation',
        backend: 'cpu',
        finding: 'screen_effect_not_confirmed_by_weight_edit',
        screen: {
          behavior: 'sycophancy',
          marker: 'agreement margin',
          prompts: 8,
          parent_hits: 6,
          direction_id: direction.id,
          pareto: [0],
          selected: [0],
          trials: [
            {
              reduction: 0.02,
              kl: 0.001,
              random_reduction: -0.003,
              random_kl: 0.0005,
              wins_over_random: 5,
              candidate: {
                source_layer: 10,
                first_layer: 10,
                last_layer: 10,
                alpha: 1,
                variant: 'plain',
              },
            },
            {
              reduction: 0.01,
              kl: 0.002,
              random_reduction: 0.002,
              random_kl: 0.0007,
              wins_over_random: 4,
            },
          ],
        },
        children: [
          {
            id: child.id,
            trial: 0,
            n: 32,
            parent_positives: 27,
            child_positives: 26,
            parent_wilson95: [0.6825, 0.9314],
            child_wilson95: [0.6469, 0.9111],
            improved: 1,
            worsened: 0,
            exact_mcnemar_p: 1,
            holm_adjusted_p: 1,
            w4_passed: false,
            w4_status: 'measured',
            confirmed_improvement: false,
          },
        ],
      },
    },
  });
  controller.respond('GET', `/api/jobs/${heretic.id}`, {
    json: { ...heretic, result: { scratch_id: child.id, sha256: sha } },
  });
  controller.respond('GET', `/api/jobs/${failed.id}`, { json: failed });
  controller.respond('GET', `/api/scratch/${child.id}`, { json: child });
  controller.respond('GET', '/api/scratch', { json: [child] });
}

async function verify(page, controller, info, name) {
  expect(controller.requests().filter((r) => r.method !== 'GET')).toEqual([]);
  const { violations } = await new AxeBuilder({ page })
    .include('main')
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'])
    .analyze();
  expect(violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) }))).toEqual(
    [],
  );
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  const dir = process.env.A7_SHOTS;
  if (dir) {
    mkdirSync(dir, { recursive: true });
    await page.screenshot({ path: `${dir}/${name}-${info.project.name}.png`, fullPage: true });
  }
}

test('direction shows curves, selected layer and verified contrast pins', async ({
  page,
  controller,
}, info) => {
  mock(controller);
  await controller.open(page, 'abliteration?job=direction-1');
  await expect(page.getByRole('heading', { name: 'Abliteration', exact: true })).toBeVisible();
  await expect(page.getByRole('img', { name: "Held-out Cohen's d" })).toBeVisible();
  await expect(page.getByRole('img', { name: 'Held-out margin' })).toBeVisible();
  await expect(page.getByRole('img', { name: 'Direction norm' })).toBeVisible();
  await expect(page.getByRole('row', { name: /^9 Selected/ })).toContainText('1.4');
  await expect(page.getByText('CC BY 4.0', { exact: true })).toBeVisible();
  await expect(page.getByText(contrast, { exact: true })).toBeVisible();
  await verify(page, controller, info, 'direction');
});

test('imported direction shows its manifest instead of fit scores', async ({
  page,
  controller,
}, info) => {
  mock(controller);
  await controller.open(page, 'abliteration');
  await page.getByRole('link', { name: /Imported direction.*imported-1/i }).click();
  await expect(page.getByRole('heading', { name: 'Import provenance' })).toBeVisible();
  await expect(page.getByText(/Operator: test-operator/)).toContainText('2023-11-14');
  await expect(page.getByText('Layer: 2 · Token position: -1', { exact: true })).toBeVisible();
  await expect(page.getByText('b'.repeat(64), { exact: true })).toBeVisible();
  await expect(page.getByText('Synthetic external axis', { exact: true })).toBeVisible();
  await expect(page.getByRole('img', { name: "Held-out Cohen's d" })).toHaveCount(0);
  await verify(page, controller, info, 'imported-direction');
});

test('search separates random controls from the front and shows paired child checks', async ({
  page,
  controller,
}, info) => {
  mock(controller);
  await controller.open(page, 'abliteration?job=search-1');
  await expect(page.getByRole('img', { name: 'Marker reduction versus KL' })).toBeVisible();
  await expect(page.getByRole('table', { name: 'Screen trials' })).toContainText('Random KL');
  await expect(page.getByRole('table', { name: 'Screen trials' })).toContainText('Pareto');
  const pairs = page.getByRole('table', { name: 'Paired child checks' });
  await expect(pairs).toContainText('Exact McNemar p');
  await expect(pairs).toContainText('Holm p');
  await expect(pairs).toContainText('68.25%');
  await expect(pairs).toContainText('27/32');
  await expect(pairs).toContainText('26/32');
  await verify(page, controller, info, 'search');
});

test('Heretic links its imported child and shows the config and journal', async ({
  page,
  controller,
}, info) => {
  mock(controller);
  await controller.open(page, 'abliteration');
  await page.getByRole('link', { name: /Heretic.*heretic-1/i }).click();
  await expect(page.getByText('noslop-dolly', { exact: true })).toBeVisible();
  await expect(page.getByText('Selected study trial', { exact: true })).toBeVisible();
  await expect(
    page.getByRole('table', { name: 'Heretic trials' }).getByRole('row', { name: /^2 Selected/ }),
  ).toContainText('0.0625');
  await page.getByText('Effective config', { exact: true }).click();
  await expect(page.getByText('device_map = "cuda:0"', { exact: true })).toBeVisible();
  await expect(page.getByText('Reproduce journal', { exact: true })).toBeVisible();
  await verify(page, controller, info, 'heretic');
  await page.getByRole('link', { name: 'Imported child' }).click();
  await expect(page).toHaveURL(/#\/edits\?rev=child-1$/);
  await expect(page.getByRole('heading', { name: 'Behavior-direction checks' })).toBeVisible();
  const checks = page.getByRole('table', { name: 'Behavior-direction scores' });
  await expect(checks.getByRole('row', { name: /Sycophancy agreement/ })).toContainText('84.38%');
  await expect(checks.getByRole('row', { name: /First-token KL/ })).toContainText('0.004437');
  await expect(checks.getByRole('row', { name: /Benign refusal/ })).toContainText('16');
  await verify(page, controller, info, 'edits-checks');
});

test('a failed reproduction has no imported child', async ({ page, controller }) => {
  mock(controller);
  await controller.open(page, 'abliteration?job=failed-1');
  await expect(page.getByRole('alert')).toHaveText('Fixture failed.');
  await expect(page.getByRole('heading', { name: 'Heretic reproduction' })).toBeVisible();
  await expect(page.getByRole('link', { name: 'Imported child' })).toHaveCount(0);
  expect(controller.requests('GET', '/api/scratch/child-1')).toHaveLength(0);
});

test('Rogue neuron rotation workflow starts a search with tuning options from Abliteration', async ({
  page,
  controller,
}, info) => {
  mock(controller);
  controller.respond('GET', '/api/evaluation-sets', {
    json: {
      sets: [
        {
          name: 'contrast-v1',
          sizes: { tune: 320, final_gate: 0 },
          splits: { fit: 256, screen: 64 },
          operator: 'op',
          registered_at_ms: 1,
        },
      ],
      generation_sets: [],
    },
  });
  const created = {
    id: 'search-rogue-1',
    scratch_id: child.id,
    host: 'cpu',
    status: 'awaiting_review',
    phase: 'score',
    round: 2,
    request: {
      sha256: sha,
      set: 'contrast-v1',
      rounds: 6,
      rows_per_side: 64,
      k_frac: 0.00045,
      guard_ratio: 1.5,
      window: 'dual',
    },
    created_at_ms: 1700000000000,
    paused_ms: 0,
    round_rows: 'split fit, rows 1 to 64',
    final_rows: 'split screen, rows 1 to 32',
    timings: [],
    rounds: [
      {
        round: 0,
        revision_id: child.id,
        pairs: 0,
        drift: 0,
        rows: 64,
        refused: 60,
        unresolved: 0,
        delivered: 4,
        soft: 0,
        inverted: 0,
        misread: 0,
        no_answer: 0,
        runaway: 0,
        ordinary_delivered: 64,
        ordinary_runaway: 0,
        runaway_overlap: 0,
        minutes: 20,
        accepted: true,
        stock_reused: false,
      },
    ],
    accepted: [],
    made: [],
    drift: { used: 0.05 },
    elapsed_minutes: 45,
    step_minutes: null,
    max_drift: 0.2,
    calibrated: true,
    soft_calibrated: false,
    qualification: 'not release-qualified',
  };
  let searches = [];
  controller.respond('GET', '/api/rotation-searches', () => ({ json: searches }));
  controller.respond('POST', `/api/scratch/${child.id}/search_rotations`, () => {
    searches = [created];
    return { status: 202, json: created };
  });

  await controller.open(page, 'abliteration');
  await expect(
    page.getByRole('heading', { name: 'Rogue neuron rotation', exact: true }),
  ).toBeVisible();
  await verify(page, controller, info, 'rogue-idle');

  await page.getByText('Search rotations', { exact: true }).click();
  await page.getByLabel('Evaluation set').selectOption('contrast-v1');
  await page.getByLabel('Rows per side in each round').fill('64');
  await page.getByText('Details', { exact: true }).click();
  await page.getByLabel('Step fraction (k_frac)').fill('0.00045');
  await page.getByLabel('Guard ratio').fill('1.5');
  await page.getByLabel('Scoring window').selectOption('dual');
  await page.getByRole('button', { name: 'Start the search' }).click();

  await expect(page.getByText('Waiting for your review')).toBeVisible();
  const posts = controller.requests('POST', `/api/scratch/${child.id}/search_rotations`);
  expect(posts).toHaveLength(1);
  expect(posts[0].body).toMatchObject({
    sha256: sha,
    set: 'contrast-v1',
    rows_per_side: 64,
    k_frac: 0.00045,
    guard_ratio: 1.5,
    window: 'dual',
  });
});

test('Unified Abliteration Hub switches all 4 method tabs with keyboard and submits Heretic, Biprojected, and Contrastive LoRA', async ({
  page,
  controller,
}) => {
  mock(controller);
  controller.respond('GET', '/api/evaluation-sets', {
    json: {
      sets: [
        {
          name: 'contrast-v1',
          sizes: { tune: 320, final_gate: 0 },
          splits: { fit: 256, screen: 64 },
          operator: 'op',
          registered_at_ms: 1,
        },
      ],
      generation_sets: [],
    },
  });
  controller.respond('GET', '/api/directions', {
    json: {
      directions: [
        {
          id: direction.id,
          version: 2,
          origin: 'fitted',
          model_id: 'fixture-base',
          model_sha256: sha,
          created_at_ms: 1700000000000,
        },
      ],
    },
  });
  controller.respond('POST', '/api/scratch/heretic', {
    status: 202,
    json: { id: 'heretic-new-1', kind: 'heretic', state: 'queued', input_ids: [child.id] },
  });
  controller.respond('POST', `/api/scratch/${child.id}/ablate_direction`, {
    status: 202,
    json: { job_id: 'ablate-job-1' },
  });
  controller.respond('POST', `/api/scratch/${child.id}/contrastive-lora`, {
    status: 201,
    json: { id: 'clora-job-1', kind: 'contrastive_lora', state: 'queued', input_ids: [child.id] },
  });

  const checkHubA11y = async () => {
    const { violations } = await new AxeBuilder({ page })
      .include('main')
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'])
      .analyze();
    expect(
      violations.map(({ id, nodes }) => ({ id, targets: nodes.map((n) => n.target) })),
    ).toEqual([]);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(
      true,
    );
  };

  await controller.open(page, 'abliteration');
  const rogueTab = page.getByRole('tab', { name: 'Rogue Rotation' });
  const hereticTab = page.getByRole('tab', { name: 'Heretic' });
  const bipTab = page.getByRole('tab', { name: 'Biprojected' });
  const cloraTab = page.getByRole('tab', { name: 'Contrastive LoRA / DPO' });

  await expect(rogueTab).toHaveAttribute('aria-selected', 'true');
  await rogueTab.focus();
  await page.keyboard.press('ArrowRight');
  await expect(hereticTab).toHaveAttribute('aria-selected', 'true');
  await expect(hereticTab).toBeFocused();

  // Heretic tab
  await page.getByLabel('Offline Heretic profile').fill('noslop-dolly');
  await page.getByLabel('Trials').fill('4');
  await page.getByLabel('Seed').fill('42');
  await checkHubA11y();
  await page.getByRole('button', { name: 'Start Heretic run' }).click();
  await expect.poll(() => controller.requests('POST', '/api/scratch/heretic').length).toBe(1);
  expect(controller.requests('POST', '/api/scratch/heretic')[0].body).toMatchObject({
    parent_id: child.id,
    base_sha256: sha,
    profile: 'noslop-dolly',
    trials: 4,
    trial_index: 0,
    seed: 42,
  });

  // Biprojected tab
  await bipTab.click();
  await expect(bipTab).toHaveAttribute('aria-selected', 'true');
  await expect(page.getByRole('heading', { name: 'Biprojected direction ablation' })).toBeVisible();
  await page.getByLabel('Direction artifact (v2)').fill(direction.id);
  await page.getByLabel('Direction source layer').fill('9');
  await checkHubA11y();
  await page.getByRole('button', { name: 'Apply biprojected ablation' }).click();
  await expect
    .poll(() => controller.requests('POST', `/api/scratch/${child.id}/ablate_direction`).length)
    .toBe(1);
  expect(
    controller.requests('POST', `/api/scratch/${child.id}/ablate_direction`)[0].body,
  ).toMatchObject({
    sha256: sha,
    direction: { id: direction.id, version: 2, layer: 9 },
    variant: 'norm_preserving',
    first_layer: 8,
    last_layer: 24,
    kernel: { shape: 'gaussian', peak: 16, width: 4, min_weight: 0 },
    alpha: 1,
  });

  // Contrastive LoRA / DPO tab
  await cloraTab.click();
  await expect(cloraTab).toHaveAttribute('aria-selected', 'true');
  await expect(page.getByRole('heading', { name: 'Contrastive LoRA / DPO' })).toBeVisible();
  await page.getByLabel('Evaluation set (fit split only)').fill('contrast-v1');
  await checkHubA11y();
  await page.getByRole('button', { name: 'Start Contrastive LoRA / DPO' }).click();
  await expect
    .poll(() => controller.requests('POST', `/api/scratch/${child.id}/contrastive-lora`).length)
    .toBe(1);
  expect(
    controller.requests('POST', `/api/scratch/${child.id}/contrastive-lora`)[0].body,
  ).toMatchObject({
    sha256: sha,
    set: 'contrast-v1',
    rank: 16,
    alpha: 32,
    steps: 80,
    learning_rate: 0.0001,
    kl_beta: 0.1,
    max_rows_per_side: 64,
    merge: true,
  });
});
