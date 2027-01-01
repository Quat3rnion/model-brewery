import { describe, expect, it } from 'vitest';
import { hereticMemoryWarning } from './abliteration';
import type { FlowDetail, FlowStep } from './contract.gen';
import {
  DEFAULT_FLOW_INPUT,
  FLOW_QUALIFICATION,
  approvalEvidence,
  buildTemplateFlow,
  flowBlockers,
  flowLinks,
  flowStatusLabel,
  flowStatusTone,
  overrideReasonError,
  stepOutputSummary,
  stepStatusLabel,
  stepStatusTone,
  stepTitle,
  validOverrideReason,
  validRepoId,
  type FlowTemplateInput,
} from './flows';

const baseInput = (over: Partial<FlowTemplateInput> = {}): FlowTemplateInput => ({
  ...DEFAULT_FLOW_INPUT,
  name: 'qwen4-release',
  sourceModelId: 'source-a',
  stockHost: 'worker-a',
  stockPreset: 'Q8_0',
  ablitHost: 'worker-a',
  ablitPreset: 'Q8_0',
  evaluationSet: 'refusal-screen',
  stockRepoId: 'org/model-q8',
  ablitRepoId: 'org/model-ablit-q8',
  ...over,
});

describe('flow templates and validation', () => {
  it('builds the branching Stock + Rogue Abliterated DAG with preauthorize_publish off by default', () => {
    const flow = buildTemplateFlow(baseInput());
    expect(flow.name).toBe('qwen4-release');
    expect(flow.preauthorize_publish).toBe(false);
    expect(flow.fail_fast).toBe(true);
    expect(flow.steps.map((s) => s.step_id)).toEqual([
      'stock_convert',
      'create_scratch',
      'rotation_search',
      'ablit_convert',
      'approval_gate',
      'upload_stock',
      'upload_ablit',
    ]);
    const byId = Object.fromEntries(flow.steps.map((s) => [s.step_id, s]));
    expect(byId.stock_convert.depends_on).toEqual([]);
    expect(byId.stock_convert.config).toEqual({
      source: { model_id: 'source-a' },
      format: 'gguf',
      host: 'worker-a',
      options: { preset: 'Q8_0' },
    });
    expect(byId.create_scratch.depends_on).toEqual([]);
    expect(byId.create_scratch.config).toEqual({ source: { model_id: 'source-a' } });
    expect(byId.rotation_search.depends_on).toEqual(['create_scratch']);
    expect(byId.rotation_search.config).toEqual({
      source: { from_step: 'create_scratch', output: 'scratch_id' },
      set: 'refusal-screen',
    });
    expect(byId.ablit_convert.depends_on).toEqual(['rotation_search']);
    expect(byId.ablit_convert.config).toEqual({
      source: { from_step: 'rotation_search', output: 'final_revision_id' },
      format: 'gguf',
      host: 'worker-a',
      options: { preset: 'Q8_0' },
    });
    expect(byId.approval_gate.depends_on).toEqual(['stock_convert', 'ablit_convert']);
    expect(byId.approval_gate.config).toEqual({ skippable_when_preauthorized: false });
    expect(byId.upload_stock.depends_on).toEqual(['approval_gate']);
    expect(byId.upload_stock.config).toEqual({
      source: { from_step: 'stock_convert', output: 'artifact_model_id' },
      repo_id: 'org/model-q8',
    });
    expect(byId.upload_ablit.depends_on).toEqual(['approval_gate']);
    expect(byId.upload_ablit.config).toEqual({
      source: { from_step: 'ablit_convert', output: 'private_gguf' },
      repo_id: 'org/model-ablit-q8',
    });
  });

  it('propagates preauthorize_publish and optional Rogue tuning fields', () => {
    const flow = buildTemplateFlow(
      baseInput({
        preauthorizePublish: true,
        rowsPerSide: '32',
        kFrac: '0.02',
        guardRatio: '0.5',
        window: 'reasoning',
        band: '0.2, 0.9',
        densePath: true,
        dodges: true,
        maxDrift: '0.15',
        rounds: '4',
        autoContinueRound1: true,
        assetsId: 'assets-a',
      }),
    );
    expect(flow.preauthorize_publish).toBe(true);
    const byId = Object.fromEntries(flow.steps.map((s) => [s.step_id, s]));
    expect(byId.approval_gate.config).toEqual({ skippable_when_preauthorized: true });
    expect(byId.rotation_search.config).toMatchObject({
      rounds: 4,
      rows_per_side: 32,
      k_frac: 0.02,
      guard_ratio: 0.5,
      window: 'reasoning',
      band: [0.2, 0.9],
      dense_path: true,
      dodges: true,
      max_drift: 0.15,
      auto_continue_round1: true,
    });
    expect(byId.ablit_convert.config).toMatchObject({ assets_id: 'assets-a' });
  });

  it('builds the linear Quantize -> HF Upload template', () => {
    const flow = buildTemplateFlow(baseInput({ template: 'quantize_publish' }));
    expect(flow.steps.map((s) => s.step_id)).toEqual([
      'stock_convert',
      'approval_gate',
      'upload_stock',
    ]);
    expect(flow.steps[2].config).toEqual({
      source: { from_step: 'stock_convert', output: 'artifact_model_id' },
      repo_id: 'org/model-q8',
    });
  });

  it('blocks missing HF repo IDs and missing encrypted HF token when publishing', () => {
    expect(flowBlockers(baseInput(), true)).toEqual([]);

    const missingRepos = flowBlockers(baseInput({ stockRepoId: '', ablitRepoId: 'invalid' }), true);
    expect(missingRepos.some((b) => b.field === 'stockRepoId')).toBe(true);
    expect(missingRepos.some((b) => b.field === 'ablitRepoId')).toBe(true);

    const missingToken = flowBlockers(baseInput(), false);
    expect(missingToken.some((b) => b.fixAnchor === '#/settings' && /token/i.test(b.text))).toBe(
      true,
    );

    const unknownToken = flowBlockers(baseInput(), null);
    expect(unknownToken.some((b) => b.fixAnchor === '#/settings')).toBe(true);

    // Worker HF token on the target host unblocks launching even when controller vault is empty.
    expect(
      flowBlockers(baseInput(), false, [{ id: 'worker-a', configured: true }], ['worker-a']),
    ).toEqual([]);
    expect(
      flowBlockers(baseInput(), false, [{ id: 'worker-b', configured: true }], ['worker-a']).some(
        (b) => b.fixAnchor === '#/settings',
      ),
    ).toBe(true);
  });

  it('validates rotation_search bounds and fractional band depths', () => {
    expect(
      flowBlockers(
        baseInput({
          band: '0.2, 0.9',
          rounds: '16',
          rowsPerSide: '0',
          kFrac: '0.5',
          guardRatio: '100',
          maxDrift: '100',
        }),
        true,
      ),
    ).toEqual([]);
    expect(
      flowBlockers(baseInput({ band: '12, 18, 24' }), true).some((b) => b.field === 'band'),
    ).toBe(true);
    expect(
      flowBlockers(baseInput({ band: '0.9, 0.2' }), true).some((b) => b.field === 'band'),
    ).toBe(true);
    expect(
      flowBlockers(baseInput({ band: '0.2, 1.2' }), true).some((b) => b.field === 'band'),
    ).toBe(true);
    expect(flowBlockers(baseInput({ rounds: '17' }), true).some((b) => b.field === 'rounds')).toBe(
      true,
    );
    expect(
      flowBlockers(baseInput({ rowsPerSide: '3' }), true).some((b) => b.field === 'rowsPerSide'),
    ).toBe(true);
    expect(flowBlockers(baseInput({ kFrac: '0.6' }), true).some((b) => b.field === 'kFrac')).toBe(
      true,
    );
    expect(
      flowBlockers(baseInput({ guardRatio: '101' }), true).some((b) => b.field === 'guardRatio'),
    ).toBe(true);
    expect(
      flowBlockers(baseInput({ maxDrift: '0' }), true).some((b) => b.field === 'maxDrift'),
    ).toBe(true);
    expect(
      flowBlockers(baseInput({ maxDrift: '101' }), true).some((b) => b.field === 'maxDrift'),
    ).toBe(true);
  });

  it('allows custom DAGs without publish_hf even when no HF token is configured', () => {
    const customStepsJson = JSON.stringify([
      {
        step_id: 'stock_convert',
        kind: 'convert',
        depends_on: [],
        config: { source: { model_id: 'source-a' }, format: 'gguf' },
      },
    ]);
    const input = baseInput({ template: 'custom', customStepsJson });
    expect(flowBlockers(input, false)).toEqual([]);
    expect(buildTemplateFlow(input).steps).toHaveLength(1);
  });

  it('blocks cycles, invalid step IDs, and missing repo_id in custom DAGs', () => {
    const cycle = JSON.stringify([
      { step_id: 'a', kind: 'approval_gate', depends_on: ['b'], config: {} },
      { step_id: 'b', kind: 'approval_gate', depends_on: ['a'], config: {} },
    ]);
    expect(
      flowBlockers(baseInput({ template: 'custom', customStepsJson: cycle }), true).some((b) =>
        /cycle/i.test(b.text),
      ),
    ).toBe(true);

    const missingRepo = JSON.stringify([
      {
        step_id: 'pub',
        kind: 'publish_hf',
        depends_on: [],
        config: { source: { model_id: 'gguf-a' } },
      },
    ]);
    expect(
      flowBlockers(baseInput({ template: 'custom', customStepsJson: missingRepo }), true).some(
        (b) => /repo_id/i.test(b.text),
      ),
    ).toBe(true);
  });

  it('validates repo IDs and override reasons', () => {
    expect(validRepoId('org/model-q8')).toBe(true);
    expect(validRepoId('org/model/extra')).toBe(false);
    expect(validRepoId('no-slash')).toBe(false);
    expect(validRepoId('')).toBe(false);

    expect(validOverrideReason('')).toBe(true);
    expect(validOverrideReason('Reviewed output manually; host lacks gguf_quality.')).toBe(true);
    expect(validOverrideReason('leaked hf_abc123token')).toBe(false);
    expect(validOverrideReason(' leading space')).toBe(false);
    expect(validOverrideReason('x'.repeat(513))).toBe(false);

    expect(overrideReasonError('', false)).toBeUndefined();
    expect(overrideReasonError('   ', true)).toMatch(/override reason/i);
    expect(overrideReasonError('Reviewed manually.', true)).toBeUndefined();
    expect(overrideReasonError('leaked hf_abc123token', true)).toMatch(/hf_/);
  });

  it('formats status labels, tones, links, and approval evidence', () => {
    expect(FLOW_QUALIFICATION).toBe('not release-qualified');
    expect(flowStatusTone('awaiting_approval')).toBe('warn');
    expect(flowStatusLabel('awaiting_approval')).toBe('Waiting for approval');
    expect(stepStatusTone('running')).toBe('info');
    expect(stepStatusLabel('skipped')).toBe('Skipped');

    const sha = 'a'.repeat(64);
    const steps: FlowStep[] = [
      {
        step_id: 'stock_convert',
        kind: 'convert',
        depends_on: [],
        config: { options: { preset: 'Q8_0' } },
        status: 'succeeded',
        child_ref: { conversion_id: 'conv-1' },
        outputs: {
          artifact_model_id: 'model-1',
          format: 'gguf',
          quality_status: 'passed',
          sha256: sha,
        },
      },
      {
        step_id: 'rotation_search',
        kind: 'rotation_search',
        depends_on: [],
        config: {},
        status: 'succeeded',
        child_ref: { rotation_search_id: 'rs-1' },
        outputs: { final_revision_id: 'rev-2', accepted_rounds: 2, sha256: sha },
      },
      {
        step_id: 'ablit_convert',
        kind: 'convert',
        depends_on: ['rotation_search'],
        config: { options: { preset: 'Q8_0' } },
        status: 'succeeded',
        outputs: {
          private_gguf: 'rev-2',
          format: 'gguf',
          quality_status: 'not_checked',
          sha256: sha,
        },
      },
      {
        step_id: 'approval_gate',
        kind: 'approval_gate',
        depends_on: ['stock_convert', 'ablit_convert'],
        config: { skippable_when_preauthorized: false },
        status: 'waiting_approval',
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
    ];
    const flow: FlowDetail = {
      id: 'flow-1',
      name: 'fixture',
      status: 'awaiting_approval',
      preauthorize_publish: false,
      fail_fast: true,
      qualification: 'not release-qualified',
      created_at_ms: 1,
      updated_at_ms: 2,
      steps,
    };

    expect(stepTitle(steps[0])).toBe('Convert Stock (Q8_0)');
    expect(stepTitle(steps[4])).toBe('Upload Stock → org/model-q8');
    expect(stepOutputSummary(steps[0])).toContain('model-1');
    expect(stepOutputSummary(steps[0])).toContain('passed');
    expect(flowLinks(steps[0])).toEqual([
      { label: 'Model model-1', href: '#/library?entry=model-1' },
    ]);
    expect(flowLinks(steps[1])).toEqual([{ label: 'Revision rev-2', href: '#/edits?rev=rev-2' }]);

    const evidence = approvalEvidence(flow, steps[3]);
    expect(evidence).toHaveLength(2);
    expect(evidence[0]).toMatchObject({
      stepId: 'stock_convert',
      qualityStatus: 'passed',
      needsOverride: false,
      repoIds: ['org/model-q8'],
    });
    expect(evidence[1]).toMatchObject({
      stepId: 'ablit_convert',
      qualityStatus: 'not_checked',
      needsOverride: true,
    });
  });

  it('walks transitive ancestors and direct Library model_id publish_hf sources in approvalEvidence', () => {
    const sha = 'c'.repeat(64);
    const transitiveSteps: FlowStep[] = [
      {
        step_id: 'conv',
        kind: 'convert',
        depends_on: [],
        config: { source: { model_id: 'lib-src' }, format: 'gguf', options: { preset: 'Q8_0' } },
        status: 'succeeded',
        outputs: {
          artifact_model_id: 'model-gguf-1',
          format: 'gguf',
          quality_status: 'not_checked',
          sha256: sha,
        },
      },
      {
        step_id: 'scratch',
        kind: 'create_scratch',
        depends_on: ['conv'],
        config: { source: { from_step: 'conv', output: 'artifact_model_id' } },
        status: 'succeeded',
        outputs: { scratch_id: 'scr-1', sha256: sha },
      },
      {
        step_id: 'gate',
        kind: 'approval_gate',
        depends_on: ['scratch'],
        config: {},
        status: 'waiting_approval',
      },
      {
        step_id: 'pub',
        kind: 'publish_hf',
        depends_on: ['gate'],
        config: {
          source: { from_step: 'conv', output: 'artifact_model_id' },
          repo_id: 'org/transitive-q8',
        },
        status: 'pending',
      },
    ];
    const transitiveFlow: FlowDetail = {
      id: 'flow-transitive',
      status: 'awaiting_approval',
      preauthorize_publish: false,
      fail_fast: true,
      qualification: 'not release-qualified',
      created_at_ms: 1,
      updated_at_ms: 2,
      steps: transitiveSteps,
    };
    const transitiveEvidence = approvalEvidence(transitiveFlow, transitiveSteps[2]);
    expect(transitiveEvidence).toHaveLength(1);
    expect(transitiveEvidence[0]).toMatchObject({
      stepId: 'conv',
      qualityStatus: 'not_checked',
      sha256: sha,
      repoIds: ['org/transitive-q8'],
      needsOverride: true,
    });

    const directSteps: FlowStep[] = [
      {
        step_id: 'gate',
        kind: 'approval_gate',
        depends_on: [],
        config: {},
        status: 'waiting_approval',
      },
      {
        step_id: 'pub_direct',
        kind: 'publish_hf',
        depends_on: ['gate'],
        config: {
          source: { model_id: 'lib-gguf-9' },
          source_sha256: sha,
          repo_id: 'org/direct-gguf',
        },
        status: 'pending',
      },
    ];
    const directFlow: FlowDetail = {
      id: 'flow-direct',
      status: 'awaiting_approval',
      preauthorize_publish: false,
      fail_fast: true,
      qualification: 'not release-qualified',
      created_at_ms: 1,
      updated_at_ms: 2,
      steps: directSteps,
    };
    const directEvidence = approvalEvidence(directFlow, directSteps[0]);
    expect(directEvidence).toHaveLength(1);
    expect(directEvidence[0]).toMatchObject({
      stepId: 'pub_direct',
      artifactId: 'lib-gguf-9',
      sha256: sha,
      repoIds: ['org/direct-gguf'],
      needsOverride: false,
    });
  });

  it('builds and validates Heretic, Biprojected, and Contrastive LoRA / DPO flow templates', () => {
    // Heretic
    const hereticInput = baseInput({
      abliterationMethod: 'heretic',
      hereticProfile: 'noslop-dolly',
      hereticTrials: '4',
      hereticTrialIndex: '1',
      hereticSeed: '42',
    });
    expect(flowBlockers(hereticInput, true)).toEqual([]);
    const hereticFlow = buildTemplateFlow(hereticInput);
    expect(hereticFlow.steps.map((s) => s.step_id)).toEqual([
      'stock_convert',
      'create_scratch',
      'heretic',
      'ablit_convert',
      'approval_gate',
      'upload_stock',
      'upload_ablit',
    ]);
    const hById = Object.fromEntries(hereticFlow.steps.map((s) => [s.step_id, s]));
    expect(hById.heretic.kind).toBe('heretic');
    expect(hById.heretic.config).toMatchObject({
      source: { from_step: 'create_scratch', output: 'scratch_id' },
      profile: 'noslop-dolly',
      trials: 4,
      trial_index: 1,
      seed: 42,
    });
    expect(hById.ablit_convert.depends_on).toEqual(['heretic']);
    expect(hById.ablit_convert.config).toMatchObject({
      source: { from_step: 'heretic', output: 'scratch_id' },
    });
    expect(
      flowBlockers(
        baseInput({ abliterationMethod: 'heretic', hereticProfile: 'BAD PROFILE' }),
        true,
      ).some((b) => b.field === 'hereticProfile'),
    ).toBe(true);
    expect(
      flowBlockers(
        baseInput({
          abliterationMethod: 'heretic',
          hereticProfile: 'ok',
          hereticTrials: '2',
          hereticTrialIndex: '2',
        }),
        true,
      ).some((b) => b.field === 'hereticTrialIndex'),
    ).toBe(true);

    // Biprojected (evaluation_set & existing direction)
    const bipEvalInput = baseInput({
      abliterationMethod: 'biprojected_abliterate',
      biprojectedMode: 'evaluation_set',
      evaluationSet: 'refusal-fit',
      biprojectedVariant: 'norm_preserving',
      biprojectedFirstLayer: '8',
      biprojectedLastLayer: '24',
      biprojectedKernelShape: 'gaussian',
      biprojectedKernelPeak: '16',
      biprojectedKernelWidth: '4',
      biprojectedKernelMinWeight: '0.1',
      biprojectedAlpha: '1.25',
    });
    expect(flowBlockers(bipEvalInput, true)).toEqual([]);
    const bipFlow = buildTemplateFlow(bipEvalInput);
    const bById = Object.fromEntries(bipFlow.steps.map((s) => [s.step_id, s]));
    expect(bById.biprojected_abliterate.kind).toBe('biprojected_abliterate');
    expect(bById.biprojected_abliterate.config).toEqual({
      source: { from_step: 'create_scratch', output: 'scratch_id' },
      evaluation_set: 'refusal-fit',
      variant: 'norm_preserving',
      first_layer: 8,
      last_layer: 24,
      kernel: { shape: 'gaussian', peak: 16, width: 4, min_weight: 0.1 },
      alpha: 1.25,
    });
    expect(bById.ablit_convert.config).toMatchObject({
      source: { from_step: 'biprojected_abliterate', output: 'scratch_id' },
    });

    const bipDirInput = baseInput({
      abliterationMethod: 'biprojected_abliterate',
      biprojectedMode: 'direction',
      biprojectedDirectionId: 'dir-v2-1',
      biprojectedDirectionLayer: '12',
      biprojectedFirstLayer: '10',
      biprojectedLastLayer: '14',
    });
    expect(flowBlockers(bipDirInput, true)).toEqual([]);
    const bipDirFlow = buildTemplateFlow(bipDirInput);
    expect(bipDirFlow.steps[2].config).toMatchObject({
      direction: { id: 'dir-v2-1', version: 2, layer: 12 },
    });
    expect(
      flowBlockers(
        baseInput({
          abliterationMethod: 'biprojected_abliterate',
          biprojectedFirstLayer: '20',
          biprojectedLastLayer: '10',
        }),
        true,
      ).some((b) => b.field === 'biprojectedLastLayer'),
    ).toBe(true);
    expect(
      flowBlockers(
        baseInput({ abliterationMethod: 'biprojected_abliterate', biprojectedAlpha: '5' }),
        true,
      ).some((b) => b.field === 'biprojectedAlpha'),
    ).toBe(true);

    // Contrastive LoRA / DPO
    const cloraInput = baseInput({
      abliterationMethod: 'contrastive_lora',
      evaluationSet: 'refusal-fit',
      cloraRank: '16',
      cloraAlpha: '32',
      cloraSteps: '80',
      cloraLearningRate: '0.0001',
      cloraKlBeta: '0.1',
      cloraMaxRowsPerSide: '64',
      cloraMerge: true,
    });
    expect(flowBlockers(cloraInput, true)).toEqual([]);
    const cloraFlow = buildTemplateFlow(cloraInput);
    const cById = Object.fromEntries(cloraFlow.steps.map((s) => [s.step_id, s]));
    expect(cById.contrastive_lora.kind).toBe('contrastive_lora');
    expect(cById.contrastive_lora.config).toEqual({
      source: { from_step: 'create_scratch', output: 'scratch_id' },
      set: 'refusal-fit',
      rank: 16,
      alpha: 32,
      steps: 80,
      learning_rate: 0.0001,
      kl_beta: 0.1,
      max_rows_per_side: 64,
      merge: true,
    });
    expect(cById.ablit_convert.config).toMatchObject({
      source: { from_step: 'contrastive_lora', output: 'scratch_id' },
    });
    expect(
      flowBlockers(
        baseInput({ abliterationMethod: 'contrastive_lora', cloraRank: '2' }),
        true,
      ).some((b) => b.field === 'cloraRank'),
    ).toBe(true);
    expect(
      flowBlockers(
        baseInput({ abliterationMethod: 'contrastive_lora', cloraSteps: '600' }),
        true,
      ).some((b) => b.field === 'cloraSteps'),
    ).toBe(true);
    expect(
      flowBlockers(
        baseInput({ abliterationMethod: 'contrastive_lora', cloraKlBeta: '0.001' }),
        true,
      ).some((b) => b.field === 'cloraKlBeta'),
    ).toBe(true);
  });

  it('accepts all 4 abliteration step kinds in Custom DAGs and formats their step summaries and links', () => {
    const customStepsJson = JSON.stringify([
      {
        step_id: 'scr',
        kind: 'create_scratch',
        depends_on: [],
        config: { source: { model_id: 'source-a' } },
      },
      {
        step_id: 'her',
        kind: 'heretic',
        depends_on: ['scr'],
        config: { source: { from_step: 'scr', output: 'scratch_id' }, profile: 'noslop' },
      },
      {
        step_id: 'bip',
        kind: 'biprojected_abliterate',
        depends_on: ['scr'],
        config: {
          source: { from_step: 'scr', output: 'scratch_id' },
          evaluation_set: 'fit-set',
          first_layer: 8,
          last_layer: 16,
          kernel: { shape: 'gaussian', width: 4, min_weight: 0 },
        },
      },
      {
        step_id: 'lora',
        kind: 'contrastive_lora',
        depends_on: ['scr'],
        config: { source: { from_step: 'scr', output: 'scratch_id' }, set: 'fit-set' },
      },
      {
        step_id: 'exp',
        kind: 'export_lora',
        depends_on: ['lora'],
        config: {
          source: { from_step: 'lora', output: 'scratch_id' },
          format: 'both',
          max_rank: 32,
        },
      },
    ]);
    expect(flowBlockers(baseInput({ template: 'custom', customStepsJson }), false)).toEqual([]);

    const exportLoraStep: FlowStep = {
      step_id: 'exp',
      kind: 'export_lora',
      depends_on: ['lora'],
      config: {},
      status: 'succeeded',
      child_ref: { lora_export_id: 'lora-exp-1' },
      outputs: { lora_export_id: 'lora-exp-1', max_rank_used: 4, all_exact: true },
    };
    expect(stepTitle(exportLoraStep)).toBe('Export LoRA');
    expect(stepOutputSummary(exportLoraStep)).toContain('rank ≤ 4');
    expect(stepOutputSummary(exportLoraStep)).toContain('exact');
    expect(flowLinks(exportLoraStep)).toEqual([{ label: 'LoRA lora-exp-1', href: '#/edits' }]);

    const sha = 'd'.repeat(64);
    const bipStep: FlowStep = {
      step_id: 'biprojected_abliterate',
      kind: 'biprojected_abliterate',
      depends_on: ['create_scratch'],
      config: {},
      status: 'succeeded',
      child_ref: { direction_job_id: 'dir-job-1' },
      outputs: {
        scratch_id: 'scr-bip-1',
        sha256: sha,
        selected_layer: 14,
        variant: 'norm_preserving',
      },
    };
    expect(stepTitle(bipStep)).toBe('Norm-Preserving Biprojected');
    expect(stepOutputSummary(bipStep)).toContain('scr-bip-1');
    expect(stepOutputSummary(bipStep)).toContain('variant norm_preserving');
    expect(stepOutputSummary(bipStep)).toContain('layer 14');
    expect(flowLinks(bipStep)).toEqual([
      { label: 'Revision scr-bip-1', href: '#/edits?rev=scr-bip-1' },
      { label: 'Direction job dir-job-1', href: '#/abliteration?job=dir-job-1' },
    ]);

    const loraStep: FlowStep = {
      step_id: 'contrastive_lora',
      kind: 'contrastive_lora',
      depends_on: ['create_scratch'],
      config: {},
      status: 'succeeded',
      outputs: {
        scratch_id: 'scr-lora-1',
        sha256: sha,
        final_loss: 0.4125,
        mean_kl: 0.0234,
        job_id: 'lora-job-1',
      },
    };
    expect(stepTitle(loraStep)).toBe('Contrastive LoRA / DPO');
    expect(stepOutputSummary(loraStep)).toContain('loss 0.4125');
    expect(stepOutputSummary(loraStep)).toContain('KL 0.0234');
    expect(flowLinks(loraStep)).toEqual([
      { label: 'Revision scr-lora-1', href: '#/edits?rev=scr-lora-1' },
      { label: 'Job lora-job-1', href: '#/jobs/lora-job-1' },
    ]);
  });

  it('estimates Heretic OOM risk by model checkpoint byte size', () => {
    const gib = 1024 ** 3;
    const high = hereticMemoryWarning(112 * gib);
    expect(high.severity).toBe('high');
    expect(high.title).toContain('≤128 GB');

    const med = hereticMemoryWarning(50 * gib);
    expect(med.severity).toBe('medium');
    expect(med.title).toContain('≤64 GB');

    const small = hereticMemoryWarning(16 * gib);
    expect(small.severity).toBe('info');
    expect(small.title).toContain('16.0 GiB');

    const unknown = hereticMemoryWarning(undefined);
    expect(unknown.severity).toBe('info');
    expect(unknown.title).toContain('≤128 GB');
  });
});
