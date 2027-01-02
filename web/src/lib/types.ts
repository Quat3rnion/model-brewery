// Shapes of the controller HTTP API. The wire types come from
// api/openapi.json (contract.gen.ts); this file only states what the UI
// tolerates beyond them: newer or older controllers, and partial records.
// The UI never invents values that the controller did not send.
import type * as wire from './contract.gen';

/** `K` is always sent; each other field can be absent for the UI. */
type Wire<T, K extends keyof T> = Pick<T, K> & Partial<Omit<T, K>>;
/** `T` with wider types for some of its fields. A name that `T` lacks is an error. */
type Widen<
  T,
  O extends Partial<Record<keyof T, unknown>> & Record<Exclude<keyof O, keyof T>, never>,
> = Omit<T, keyof O> & O;

export type JobState = wire.JobState | 'interrupted' | 'missing' | (string & {});

export type JobKind = wire.Job['kind'] | (string & {});

export type FixReason = wire.FixReason;

export type EligibilityEntry = wire.EligibilityEntry;

export type Workflow =
  | 'managed_conversion'
  | 'component_conversion'
  | 'custom_profile_conversion'
  | 'pool_conversion'
  | 'pool_component_conversion'
  | 'pool_custom_profile_conversion'
  | 'gguf_output'
  | 'compare'
  | 'generate'
  | 'baseline'
  | 'evaluate'
  | 'benchmark'
  | 'register_manual'
  | 'transfer'
  | 'transfer_preview'
  | 'qsa_train';

export type GgufSourceKind = 'gguf' | 'hf' | 'safetensors';

export interface WorkflowEligibility {
  global: Record<Workflow, EligibilityEntry>;
  hosts: Record<
    string,
    Record<Workflow, EligibilityEntry> & {
      gguf_output_by_kind: Record<GgufSourceKind, EligibilityEntry>;
      gguf_rocmfpx_by_kind: Record<GgufSourceKind, EligibilityEntry>;
    }
  >;
}

export type Host = Widen<
  Wire<wire.Host, 'id'>,
  {
    capabilities?: Record<string, boolean>;
    /** Operator-configured GSM8K baseline sources (IDs only, never URLs). */
    baseline_sources?: { id: string; label?: string | null }[];
    /** Validated in lib/benchmark. */
    benchmark_targets?: unknown;
    benchmarks?: unknown;
  }
>;

export type Model = Widen<Wire<wire.Model, 'id' | 'host' | 'path' | 'kind'>, { kind: string }> & {
  /** Not on the wire. The UI adds it: the tree pin from a job receipt. */
  bundle_sha256?: string;
};

export type Prompt = wire.Prompt;

/** Progress is either a fraction, or a structured counter, or absent. */
export type Progress =
  | string
  | number
  | {
      done?: number;
      total?: number;
      unit?: string;
      fraction?: number;
      message?: string;
      phase?: string;
      [extra: string]: unknown;
    }
  | null
  | undefined;

export type JobSummary = Widen<
  Wire<wire.Job, 'id' | 'input_ids'>,
  {
    kind: JobKind;
    state: JobState;
    /** Concrete host, or 'auto' while a pool conversion waits for assignment. */
    host?: string;
    /** Host as requested ('auto' for pool conversions); kept for provenance. */
    requested_host?: string;
    progress?: Progress;
    /** Structured measured progress; see lib/progress.ts. */
    progress_detail?: unknown;
    error?: string | null;
    options?: Record<string, unknown>;
    prompt_id?: string | null;
    /** Unix milliseconds or ISO text. Null or absent: not reached, or an older controller. */
    started_at?: number | string | null;
    finished_at?: number | string | null;
  }
>;

export type JobEvent = Widen<
  wire.JobEvent,
  {
    state: JobState;
    progress?: Progress;
    error?: string | null;
  }
> & { progress_detail?: unknown };

export type JobDetail = JobSummary & {
  /** Text sent to the worker at submission. Null if no prompt was recorded. */
  prompt_text?: string | null;
  result?: unknown;
  events?: JobEvent[];
};

export type BrewState = Widen<
  Wire<wire.WorkbenchState, 'hosts' | 'models' | 'prompts' | 'jobs'>,
  {
    hosts: Host[];
    models: Model[];
    prompts: Prompt[];
    /** Active jobs and the ended jobs that finished last. Older ones are in GET /api/jobs. */
    jobs: JobSummary[];
    ended_jobs_total?: number;
    capabilities?: Record<string, unknown>;
    eligibility?: WorkflowEligibility;
  }
>;

export type NewModel = Widen<
  wire.NewModel,
  { name?: string; host: string; path: string; kind: string }
>;

export type NewPrompt = wire.NewPrompt;

export interface NewJob {
  kind: JobKind;
  host?: string;
  input_ids: string[];
  options?: Record<string, unknown>;
  prompt_id?: string;
  prompt?: string;
}
