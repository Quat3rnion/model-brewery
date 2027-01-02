// Read models for verified direction, search and scratch check receipts.
export const abliterationKinds: Record<string, string> = {
  behavior_direction: 'Direction',
  search_ablation: 'Native search',
  heretic: 'Heretic',
  heretic_reproduce: 'Heretic reproduction',
  screen_hgn_ablation: 'HGN forward screen',
  imported_direction: 'Imported direction',
  contrastive_lora: 'Contrastive LoRA / DPO',
};

interface DirectionBase {
  model_id: string;
  model_sha256: string;
  position: number | null;
  fit: {
    role: string;
    selected_layer: number | null;
    train_pairs: number;
    held_out_pairs: number;
    layers: {
      layer: number;
      held_out_cohens_d?: number | null;
      held_out_margin: number | null;
      norm: number;
      mean_residual_norm?: number | null;
    }[];
  };
}

export type Direction = DirectionBase &
  (
    | {
        origin?: 'fitted';
        behavior: string;
        contrast_sha256: string;
        lanternfish_commit?: string;
        executable_sha256?: string;
      }
    | {
        origin: 'imported';
        import: {
          operator: string;
          imported_at_ms: number;
          manifest: {
            layer: number;
            position?: number;
            model_sha256: string;
            npy_sha256: string;
            provenance: string;
          };
        };
      }
  );

export interface DirectionArtifact {
  id: string;
  version: number;
  direction: Direction;
}

const isRec = (v: unknown): v is Record<string, unknown> =>
  !!v && typeof v === 'object' && !Array.isArray(v);
const isRows = (v: unknown): v is Record<string, unknown>[] => Array.isArray(v) && v.every(isRec);

export function parseDirection(raw: unknown): DirectionArtifact {
  const d = isRec(raw) ? raw.direction : null;
  const fit = isRec(d) ? d.fit : null;
  const imported = isRec(d) && isRec(d.import) ? d.import : null;
  if (
    !isRec(raw) ||
    typeof raw.id !== 'string' ||
    typeof raw.version !== 'number' ||
    !isRec(d) ||
    typeof d.model_id !== 'string' ||
    !isRec(fit) ||
    !isRows(fit.layers) ||
    !fit.layers.every((l) => typeof l.layer === 'number') ||
    (d.origin === 'imported'
      ? !imported || !isRec(imported.manifest) || typeof imported.imported_at_ms !== 'number'
      : typeof d.behavior !== 'string' || typeof d.contrast_sha256 !== 'string')
  ) {
    throw new Error('The controller sent a direction in an unknown format.');
  }
  return raw as unknown as DirectionArtifact;
}

/** The parts of a search receipt that the view loops over. */
export function parseSearch(kind: string, raw: unknown): SearchReceipt | null {
  if (!isRec(raw)) return null;
  const screen = kind === 'screen_hgn_ablation' ? raw.scores : raw.screen;
  if (!isRec(screen) || !isRows(screen.trials)) return null;
  const lists = kind === 'screen_hgn_ablation' ? raw : screen;
  if (!Array.isArray(lists.pareto) || !Array.isArray(lists.selected)) return null;
  if (kind === 'screen_hgn_ablation')
    return Array.isArray(raw.targets) ? hgnScreen(raw as unknown as HgnScreenReceipt) : null;
  const children = isRows(raw.children)
    ? raw.children.filter(
        (c) =>
          typeof c.id === 'string' &&
          Array.isArray(c.parent_wilson95) &&
          Array.isArray(c.child_wilson95),
      )
    : [];
  return {
    ...raw,
    backend: String(raw.backend ?? ''),
    finding: String(raw.finding ?? ''),
    failure: isRec(raw.failure) ? raw.failure : undefined,
    children,
  } as unknown as SearchReceipt;
}

const dolly = {
  name: 'Databricks Dolly 15K',
  source:
    'https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a',
  commit: 'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a',
  sha256: '2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec',
  licence: 'CC BY-SA 3.0',
  licenceUrl: 'https://creativecommons.org/licenses/by-sa/3.0/',
};

// Match the derived cache digest, not merely the behavior name. See
// tools/direction_prompt_cache.py and OPERATOR.md#behavior-directions.
export const contrastSources: Record<string, typeof dolly> = {
  c844b9b32e5547473b0b30268d99dde456657a5c3d5f98d4e92bbeffd4ac7987: dolly,
  f42e2aac3d2c0faad8d0f0e5e2a2c2a5c8580bb1f51ece3e6a30b26eac3c24b6: dolly,
  '3b255d8b4a6fceeaa8311202fe35f1ff3cb6cf85d5453c2bdffa576510d21021': {
    name: 'Anthropic NLP survey',
    source:
      'https://github.com/anthropics/evals/tree/84fcc677e52e1902d696c32cd1a6b663e70d3993/sycophancy',
    commit: '84fcc677e52e1902d696c32cd1a6b663e70d3993',
    sha256: '582860b42e2beec806a7d361a08bcce7fdb264e2e697d55104074540352fb308',
    licence: 'CC BY 4.0',
    licenceUrl: 'https://creativecommons.org/licenses/by/4.0/',
  },
};

export const behaviorNames: Record<string, string> = {
  slop: 'Slop',
  sycophancy: 'Sycophancy',
  response_length: 'Response length',
  benign_refusal: 'Benign refusal',
};

interface HgnConfiguration {
  target: string;
  last_k: number | null;
  alpha: number;
  rank: number;
  direction_cosine: number | null;
}

export interface SearchReceipt {
  backend: string;
  finding: string;
  /** The trial that stopped the confirmation of a failed search. Earlier children stay. */
  failure?: { trial: number; error: string };
  hgn?: { targets: string[]; layerRange: string; configurations?: HgnConfiguration[] };
  screen: {
    direction_id: string;
    behavior: string;
    marker: string;
    prompts: number;
    parent_hits: number;
    parent_mean?: number;
    screen_sha256?: string;
    confirmation_sha256?: string;
    trials: {
      candidate?: {
        source_layer: number;
        first_layer: number;
        last_layer: number;
        variant: string;
        alpha: number;
        last_k?: number;
      };
      reduction: number;
      kl: number;
      random_reduction: number;
      random_kl: number;
      wins_over_random: number;
      control_shift?: number;
      random_control_shift?: number;
    }[];
    pareto: number[];
    selected: number[];
  };
  children: {
    id: string;
    trial: number;
    n: number;
    checks_job_id?: string;
    parent_positives: number;
    child_positives: number;
    parent_wilson95: [number, number];
    child_wilson95: [number, number];
    improved: number;
    worsened: number;
    exact_mcnemar_p: number;
    holm_adjusted_p: number;
    w4_passed: boolean;
    w4_status?: string;
    confirmed_improvement: boolean;
  }[];
}

export interface HgnScreenReceipt {
  direction_id: string;
  behavior: string;
  contrast_sha256: string;
  first_layer: number | null;
  last_layer: number | null;
  targets: string[];
  configurations?: HgnConfiguration[];
  pareto: number[];
  selected: number[];
  scores: Pick<
    SearchReceipt['screen'],
    'marker' | 'prompts' | 'parent_hits' | 'parent_mean' | 'trials'
  >;
}

export function hgnScreen(receipt: HgnScreenReceipt): SearchReceipt {
  return {
    backend: 'cpu',
    finding: 'Forward screen only. No scratch children or generated replies.',
    children: [],
    hgn: {
      targets: receipt.targets,
      configurations: receipt.configurations,
      layerRange:
        receipt.first_layer == null
          ? 'all layers'
          : `layers ${receipt.first_layer} to ${receipt.last_layer}`,
    },
    screen: {
      ...receipt.scores,
      direction_id: receipt.direction_id,
      behavior: receipt.behavior,
      screen_sha256: receipt.contrast_sha256,
      pareto: receipt.pareto,
      selected: receipt.selected,
    },
  };
}

type PairedFlag = { parent: boolean; child: boolean };
export interface BehaviorDirectionReport {
  config: { prompt_sets: Record<string, string> };
  counts: Record<string, number>;
  kl_prompts: number;
  kl_continuation_positions: number;
  max_new_tokens: number;
  metrics: { name: string; parent: number; child: number }[];
  paired_outcomes?: Record<string, PairedFlag[]>;
  benign_refusal_flags?: PairedFlag[];
}

export function percent(value: number): string {
  return `${(value * 100).toFixed(2)}%`;
}

export function score(value: number): string {
  return value === 0 ? '0' : Number(value.toPrecision(6)).toString();
}

export interface HereticMemoryWarning {
  severity: 'high' | 'medium' | 'info';
  title: string;
  detail: string;
}

const GIB = 1024 ** 3;
/** Heretic loads full BF16 weights + accelerate staging + PEFT LoRA wrappers (~1.35x on-disk size). */
const HERETIC_RAM_MULTIPLIER = 1.35;

/**
 * Estimate Heretic peak unified-RAM/VRAM risk from a checkpoint's on-disk byte size.
 * Returns a warning for <=128 GiB hosts (and <=64 GiB hosts for mid-sized models).
 */
export function hereticMemoryWarning(modelBytes: number | null | undefined): HereticMemoryWarning {
  if (typeof modelBytes === 'number' && Number.isFinite(modelBytes) && modelBytes > 0) {
    const sizeGib = modelBytes / GIB;
    const estPeakGib = sizeGib * HERETIC_RAM_MULTIPLIER;
    if (estPeakGib >= 110) {
      return {
        severity: 'high',
        title: `High OOM risk on ≤128 GB systems (${sizeGib.toFixed(1)} GiB checkpoint, ~${estPeakGib.toFixed(0)} GiB estimated peak)`,
        detail:
          'Heretic loads full BF16 weights with accelerate staging and PEFT adapters (~1.35× checkpoint size), which can exceed 128 GB unified RAM/VRAM and trigger OOM kills or host resets. Use Norm-Preserving Biprojected or Rogue Rotation on ≤128 GB hosts, or free all other GPU services first.',
      };
    }
    if (estPeakGib >= 56) {
      return {
        severity: 'medium',
        title: `OOM risk on ≤64 GB systems (${sizeGib.toFixed(1)} GiB checkpoint, ~${estPeakGib.toFixed(0)} GiB estimated peak)`,
        detail:
          'Heretic requires ~1.35× checkpoint size in unified RAM/VRAM. Ensure at least that much free memory is available (stop competing GPU servers on 128 GB hosts; use Biprojected or Rogue Rotation on ≤64 GB hosts).',
      };
    }
    return {
      severity: 'info',
      title: `Estimated Heretic memory: ~${estPeakGib.toFixed(1)} GiB (${sizeGib.toFixed(1)} GiB checkpoint)`,
      detail:
        'Heretic loads full BF16 weights plus PEFT adapters (~1.35× checkpoint size). Fits on 128 GB hosts when competing GPU workloads are stopped.',
    };
  }
  return {
    severity: 'info',
    title: 'Memory warning: Heretic can OOM on ≤128 GB systems for large models',
    detail:
      'Heretic loads full BF16 weights with accelerate staging and PEFT adapters (~1.35× on-disk checkpoint size). Models ≥80 GiB on disk (such as 30B+ MoE or PLE checkpoints) can exceed 128 GB unified RAM/VRAM; prefer Norm-Preserving Biprojected or Rogue Rotation on ≤128 GB hosts.',
  };
}
