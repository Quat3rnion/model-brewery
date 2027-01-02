// Shared tensor-inventory reading state machine for VisualEditor, LayerRecipe,
// and GgufEditor. Tracks per-visit visibility, version-deduplicated detail
// loading, optional receipt validation, and restart superseding without
// re-triggering on idle state ticks.
import { SvelteMap } from 'svelte/reactivity';
import { errorText } from './api';
import { validSha } from './ggufSource';
import { brewery } from './store.svelte';
import { ReadVisit } from './submit.svelte';
import type { JobDetail, JobSummary, Model, NewJob } from './types';
import { inventoryJob, supersededInventory, walkInventory, type InventoryWalk } from './weightmap';

/** Expected source digest from a Library entry (HF prefers bundle_sha256). */
export function expectedSourceSha(
  source: Pick<Model, 'kind' | 'sha256' | 'bundle_sha256'>,
): string | undefined {
  return source.kind === 'hf'
    ? (validSha(source.bundle_sha256) ?? validSha(source.sha256))
    : validSha(source.sha256);
}

export interface InventoryWalkerOptions {
  /** Custom detail loader (defaults to `brewery.loadJob`). */
  loadDetail?: (id: string) => Promise<JobDetail>;
  /**
   * Optional validator for loaded job details. Return an error string to reject
   * the job from the walk, or `null` to accept it into the validated detail cache.
   */
  validate?: (jobId: string, detail: JobDetail) => string | null;
}

export interface WalkRequestOptions {
  packed?: boolean;
  format?: string;
  sha?: string;
  matchHost?: boolean;
}

export class InventoryWalker {
  readonly visit = new ReadVisit();
  readonly detailErrors = new SvelteMap<string, string>();
  readonly rejected = new SvelteMap<string, string>();
  readonly #loaded = new SvelteMap<string, JobDetail | null>();
  readonly #attempted = new Map<string, number>();
  readonly #loadDetail: (id: string) => Promise<JobDetail>;
  readonly #validate?: (jobId: string, detail: JobDetail) => string | null;

  constructor(options: InventoryWalkerOptions = {}) {
    this.#loadDetail = options.loadDetail ?? ((id) => brewery.loadJob(id));
    this.#validate = options.validate;
  }

  /**
   * Detail map for `walkInventory`: when a validator is configured, only
   * validated records are exposed; otherwise the shared `brewery.details` cache
   * is used directly.
   */
  get details(): Readonly<Record<string, JobDetail>> {
    if (!this.#validate) return brewery.details;
    const out: Record<string, JobDetail> = {};
    for (const [id, detail] of this.#loaded) {
      if (detail) out[id] = detail;
    }
    return out;
  }

  detailError(jobId?: string | null): string | undefined {
    return jobId ? this.detailErrors.get(jobId) : undefined;
  }

  rejection(jobId?: string | null): string | undefined {
    return jobId ? this.rejected.get(jobId) : undefined;
  }

  /**
   * Observe a job for visit visibility and load its detail once per
   * `brewery.dataVersion` when it has succeeded and is not yet cached.
   */
  want(
    job: JobSummary | null | undefined,
    version = brewery.dataVersion,
    preReject?: string | null,
  ): void {
    this.visit.observe(job);
    if (job?.state !== 'succeeded') return;
    const jobId = job.id;
    if (this.#validate) {
      if (preReject) {
        this.rejected.set(jobId, preReject);
        return;
      }
      if (
        this.#loaded.has(jobId) ||
        this.rejected.has(jobId) ||
        this.#attempted.get(jobId) === version
      )
        return;
      this.#attempted.set(jobId, version);
      this.#loaded.set(jobId, null);
      void this.#loadDetail(jobId).then(
        (detail) => {
          const problem = this.#validate!(jobId, detail);
          if (problem) {
            this.rejected.set(jobId, problem);
            this.#loaded.delete(jobId);
            return;
          }
          this.#loaded.set(jobId, detail);
          this.detailErrors.delete(jobId);
        },
        (error) => {
          this.detailErrors.set(jobId, errorText(error));
          this.#loaded.delete(jobId);
        },
      );
      return;
    }
    if (brewery.details[jobId] || this.#attempted.get(jobId) === version) return;
    this.#attempted.set(jobId, version);
    void this.#loadDetail(jobId).then(
      () => this.detailErrors.delete(jobId),
      (error) => this.detailErrors.set(jobId, errorText(error)),
    );
  }

  /**
   * Merge controller/history jobs with locally accepted reads without duplicates,
   * keeping only jobs visible to this visit and not excluded by restarts/ignores/rejections.
   */
  collectJobs(
    baseJobs: readonly JobSummary[],
    submittedJobs: readonly JobSummary[],
    {
      restarted,
      ignored,
      filter,
    }: {
      restarted?: ReadonlySet<string>;
      ignored?: ReadonlySet<string>;
      filter?: (job: JobSummary) => boolean;
    } = {},
  ): JobSummary[] {
    const seen = new Set<string>();
    const out: JobSummary[] = [];
    for (const list of [baseJobs, submittedJobs]) {
      for (const job of list) {
        if (seen.has(job.id)) continue;
        seen.add(job.id);
        if (!this.visit.shows(job)) continue;
        if (this.rejected.has(job.id) || restarted?.has(job.id) || ignored?.has(job.id)) continue;
        if (filter && !filter(job)) continue;
        out.push(job);
      }
    }
    return out;
  }

  walk(
    source: Pick<Model, 'id' | 'host'>,
    jobs: readonly JobSummary[],
    options: WalkRequestOptions = {},
  ): InventoryWalk {
    return walkInventory(source, jobs, this.details, options);
  }

  /** Build the next-page and page-one requests for the current walk state. */
  requests(
    source: Pick<Model, 'id' | 'host'>,
    walk: InventoryWalk | null,
    packed = false,
  ): { need: NewJob | null; firstPage: NewJob } {
    return {
      need: walk?.need
        ? inventoryJob(source.id, source.host, walk.need.offset, walk.need.sha, packed)
        : null,
      firstPage: inventoryJob(source.id, source.host, 0, undefined, packed),
    };
  }

  /** Whether a fresh walk from page 1 is useful and permitted. */
  canRestart(walk: InventoryWalk | null, allowed: boolean): boolean {
    return allowed && !!walk?.pages.length && (!!walk.need || !!walk.error);
  }

  /** Record superseded inventory jobs when the user explicitly restarts from page 1. */
  markRestart(
    restarts: SvelteMap<string, Set<string>>,
    key: string,
    allJobs: readonly JobSummary[],
    sourceId: string,
    keepJobId: string,
  ): void {
    restarts.set(key, supersededInventory(allJobs, sourceId, keepJobId));
  }
}
