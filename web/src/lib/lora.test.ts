import { describe, expect, it } from 'vitest';
import {
  buildScratchLoraRequest,
  defaultLoraForm,
  formatParams,
  isLoraExportReply,
  loraFormBlockers,
  unregisteredFormats,
} from './lora';
import type { LoraExport } from './contract.gen';

const SHA = 'a'.repeat(64);

describe('lora form helpers', () => {
  it('validates defaults and rejects invalid rank, energy, and architecture', () => {
    const form = defaultLoraForm();
    expect(loraFormBlockers(form)).toEqual([]);

    expect(loraFormBlockers({ ...form, maxRank: '0' })).toContain(
      'Max rank must be an integer from 1 to 512.',
    );
    expect(loraFormBlockers({ ...form, maxRank: '513' })).toContain(
      'Max rank must be an integer from 1 to 512.',
    );
    expect(loraFormBlockers({ ...form, energyThreshold: '0' })).toContain(
      'Energy threshold must be greater than 0 and at most 1.',
    );
    expect(loraFormBlockers({ ...form, energyThreshold: '1.5' })).toContain(
      'Energy threshold must be greater than 0 and at most 1.',
    );
    expect(loraFormBlockers({ ...form, architecture: 'Bad Arch!' })).toContain(
      'Architecture must use lowercase letters, digits, underscores, or hyphens.',
    );
  });

  it('builds request omitting empty architecture and formats counts', () => {
    const base = defaultLoraForm();
    expect(buildScratchLoraRequest(SHA, base)).toEqual({
      sha256: SHA,
      format: 'peft',
      baseline: 'root',
      max_rank: 64,
      dtype: 'bf16',
      energy_threshold: 1,
      non_matrix_policy: 'error',
      exact_only: false,
    });
    expect(
      buildScratchLoraRequest(SHA, { ...base, format: 'both', architecture: ' qwen4exp ' })
        .architecture,
    ).toBe('qwen4exp');
    expect(formatParams(420)).toBe('420');
    expect(formatParams(12500)).toBe('12.5K');
    expect(formatParams(2_500_000)).toBe('2.50M');
  });

  it('detects LoraExport replies and unregistered formats', () => {
    const exp = {
      id: 'exp-1',
      schema: 'brewery.lora-export.v1',
      qualification: 'not release-qualified',
      source_kind: 'scratch_standalone',
      base_model_id: 'm1',
      host: 'alpha',
      created_at_ms: 1,
      library_model_ids: { peft: 'lib-1' },
      report: {
        schema: 'brewery.lora-export.v1',
        qualification: 'not release-qualified',
        base_sha256: SHA,
        revision_sha256: SHA,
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
        peft_dir: 'peft',
        gguf_file: 'adapter.gguf',
        files: [],
        tensors: [],
        skipped: [],
        max_rank_used: 4,
        all_exact: true,
        worst_relative_frobenius_error: 0,
        worst_max_abs_error: 0,
        total_parameters: 1024,
        manifest_sha256: SHA,
      },
    } satisfies LoraExport;

    expect(isLoraExportReply(exp)).toBe(true);
    expect(isLoraExportReply({ id: 'job-1', kind: 'scratch_export_lora', state: 'queued' })).toBe(
      false,
    );
    expect(unregisteredFormats(exp)).toEqual(['gguf']);
  });
});
