// Pure helpers for validating and formatting LoRA export forms and receipts.
import type {
  LoraBaseline,
  LoraDType,
  LoraExport,
  LoraFormat,
  LoraNonMatrixPolicy,
  ScratchLoraExportRequest,
} from './contract.gen';

export interface LoraFormState {
  format: LoraFormat;
  baseline: LoraBaseline;
  maxRank: string;
  dtype: LoraDType;
  energyThreshold: string;
  nonMatrixPolicy: LoraNonMatrixPolicy;
  exactOnly: boolean;
  architecture: string;
}

export function defaultLoraForm(): LoraFormState {
  return {
    format: 'peft',
    baseline: 'root',
    maxRank: '64',
    dtype: 'bf16',
    energyThreshold: '1',
    nonMatrixPolicy: 'error',
    exactOnly: false,
    architecture: '',
  };
}

const ARCH_RE = /^[a-z0-9_-]{1,64}$/;

export function loraFormBlockers(form: LoraFormState): string[] {
  const out: string[] = [];
  const rank = Number(form.maxRank);
  if (!Number.isInteger(rank) || rank < 1 || rank > 512) {
    out.push('Max rank must be an integer from 1 to 512.');
  }
  const energy = Number(form.energyThreshold);
  if (!Number.isFinite(energy) || energy <= 0 || energy > 1) {
    out.push('Energy threshold must be greater than 0 and at most 1.');
  }
  const arch = form.architecture.trim();
  if (arch && !ARCH_RE.test(arch)) {
    out.push('Architecture must use lowercase letters, digits, underscores, or hyphens.');
  }
  return out;
}

export function buildScratchLoraRequest(
  sha256: string,
  form: LoraFormState,
): ScratchLoraExportRequest {
  const arch = form.architecture.trim();
  return {
    sha256,
    format: form.format,
    baseline: form.baseline,
    max_rank: Number(form.maxRank),
    dtype: form.dtype,
    energy_threshold: Number(form.energyThreshold),
    non_matrix_policy: form.nonMatrixPolicy,
    exact_only: form.exactOnly,
    ...(arch ? { architecture: arch } : {}),
  };
}

export function isLoraExportReply(reply: unknown): reply is LoraExport {
  return typeof reply === 'object' && reply !== null && 'report' in reply && 'source_kind' in reply;
}

export function formatParams(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

export function unregisteredFormats(exp: LoraExport): ('peft' | 'gguf')[] {
  const out: ('peft' | 'gguf')[] = [];
  if (exp.report.peft_dir && !exp.library_model_ids.peft) out.push('peft');
  if (exp.report.gguf_file && !exp.library_model_ids.gguf) out.push('gguf');
  return out;
}
