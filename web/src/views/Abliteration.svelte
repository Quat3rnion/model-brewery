<script lang="ts">
  import Badge from '../components/Badge.svelte';
  import JobLink from '../components/JobLink.svelte';
  import LoadError from '../components/LoadError.svelte';
  import DirectionResult from '../components/abliteration/DirectionResult.svelte';
  import HereticResult from '../components/abliteration/HereticResult.svelte';
  import SearchResult from '../components/abliteration/SearchResult.svelte';
  import { abliterationKinds as kinds, behaviorNames, parseDirection, parseSearch, type DirectionArtifact } from '../lib/abliteration';
  import { JobHistory } from '../lib/job-history.svelte';
  import { JobReader } from '../lib/job-reader.svelte';
  import OlderJobs from '../components/OlderJobs.svelte';
  import { api, ApiError, errorText } from '../lib/api';
  import { isActive, newestFirst, stateLabel, stateTone } from '../lib/format';
  import { obj } from '../lib/reports';
  import { parseScratchRevision } from '../lib/scratch';
  import { hashParam, route } from '../lib/route.svelte';
  import { brewery } from '../lib/store.svelte';
  import type { JobDetail, JobSummary } from '../lib/types';
  import type { ScratchRevision } from '../lib/weightspace';

  const history = new JobHistory(() => Object.keys(kinds).map(kind => ({ kind })), { limit: 20 });
  const jobs = $derived(newestFirst(history.jobs.filter(j => Object.hasOwn(kinds, j.kind))));
  const selected = $derived(hashParam(route.hash, 'job'));
  // An ended job in the older pages does not change, so its arrival is not a reason to read again.
  const selectedState = $derived(brewery.state?.jobs.find(j => j.id === selected)?.state);
  const isDirection = (job: JobSummary | undefined | null) =>
    job?.state === 'succeeded' && (job.kind === 'behavior_direction' || job.kind === 'imported_direction');
  const label = (job: JobSummary) => {
    const behavior = job.options?.behavior;
    return kinds[job.kind] + (typeof behavior === 'string' ? `: ${behaviorNames[behavior] ?? behavior}` : '');
  };
  const knownSelected = $derived(selected ? jobs.find((j) => j.id === selected) : undefined);
  const knownDirection = $derived(isDirection(knownSelected));
  // JobReader manages fetching, caching, state changes, and retry for non-direction jobs.
  const reader = new JobReader(() => selected && !knownDirection ? { id: selected, state: selectedState } : null, { follow: 3000 });
  const detail = $derived<JobDetail | null>(knownDirection ? (knownSelected as JobDetail) : reader.detail);

  let direction = $state<DirectionArtifact | null>(null);
  let directionError = $state<string | null>(null);
  let directionLoading = $state(false);
  let child = $state<ScratchRevision | null>(null);
  let childError = $state<string | null>(null);
  const search = $derived(detail && ['search_ablation', 'screen_hgn_ablation'].includes(detail.kind) ? parseSearch(detail.kind, detail.result) : null);

  // Load direction artifact (v2 with v1 fallback) when the selected job is a succeeded direction.
  const directionId = $derived(selected && detail && isDirection(detail) ? detail.id : null);
  $effect(() => {
    const id = directionId;
    direction = null;
    directionError = null;
    directionLoading = !!id;
    if (!id) return;
    const abort = new AbortController();
    const signal = abort.signal;
    void (async () => {
      try {
        let raw: unknown;
        try {
          raw = await api.direction(id, 2, signal);
        } catch (e) {
          if (!(e instanceof ApiError) || e.status !== 404) throw e;
          raw = await api.direction(id, 1, signal);
        }
        const parsed = parseDirection(raw);
        if (!signal.aborted) direction = parsed;
      } catch (e) {
        if (!signal.aborted) directionError = errorText(e);
      } finally {
        if (!signal.aborted) directionLoading = false;
      }
    })();
    return () => abort.abort();
  });

  // Load Heretic imported child scratch revision when present.
  const hereticChildId = $derived.by(() => {
    if (!detail || (detail.kind !== 'heretic' && detail.kind !== 'heretic_reproduce')) return null;
    const id = obj(detail.result)?.scratch_id;
    return typeof id === 'string' ? id : null;
  });
  $effect(() => {
    const childId = hereticChildId;
    child = null;
    childError = null;
    if (!childId) return;
    const abort = new AbortController();
    void (async () => {
      try {
        const rev = parseScratchRevision(await api.scratchRevision(childId, abort.signal));
        if (!rev) throw new Error('The controller sent a scratch revision in an unknown format.');
        if (!abort.signal.aborted) child = rev;
      } catch (e) {
        if (!abort.signal.aborted) childError = errorText(e);
      }
    })();
    return () => abort.abort();
  });

  const error = $derived(directionError ?? (!knownDirection ? reader.error : null));
  const loading = $derived(!!selected && (directionLoading || (!detail && !error)));
</script>

<div class="stack">
  <div>
    <h1 tabindex="-1">Abliteration</h1>
    <p class="muted">Inspect fitted and imported directions, native searches, and Heretic imports. These results are not release-qualified.</p>
  </div>
  <div class="workbench">
    <section class="panel" aria-labelledby="abliteration-runs">
      <header><h2 id="abliteration-runs">Runs</h2><span class="small muted">{jobs.length}{history.hasMore ? ' newest' : ''}</span></header>
      <div class="body">
        {#if jobs.length}
          <ul class="run-list">
            {#each jobs as job (job.id)}
              <li>
                <a href="#/abliteration?job={encodeURIComponent(job.id)}" aria-current={job.id === selected ? 'true' : undefined}>
                  <span>{label(job)}</span><span class="mono xs break">{job.id}</span>
                </a>
                <Badge tone={stateTone(job.state)} label={stateLabel(job.state)} />
              </li>
            {/each}
          </ul>
        {:else}
          <p class="muted">{history.busy ? 'Reading older runs…' : 'No direction, search, or Heretic jobs.'}</p>
        {/if}
        <OlderJobs {history} what="runs" />
      </div>
    </section>

    <div class="stack readout">
      {#if !selected}
        <p class="note">Select a run to read its results. Use an agent or the API to start a run.</p>
      {:else if error}
        {#if !knownDirection && !directionError}
          <LoadError text="Could not read the run: {error}" retry={reader.retry} />
        {:else}
          <p class="note err" role="alert">Could not read the run: {error}</p>
        {/if}
      {:else if loading}
        <p class="note" role="status">Reading run…</p>
      {:else if detail && Object.hasOwn(kinds, detail.kind)}
        <div class="row"><JobLink id={detail.id} label="Job details" />
          <Badge tone={stateTone(detail.state)} label={stateLabel(detail.state)} />
        </div>
        {#if detail.error}<p class="note err" role="alert">{detail.error}</p>{/if}
        {#if direction}
          <DirectionResult artifact={direction} />
        {:else if search}
          <SearchResult result={search} />
        {:else if detail.kind === 'heretic' || detail.kind === 'heretic_reproduce'}
          <HereticResult job={detail} {child} {childError} />
        {:else}
          <p class="note">{isActive(detail.state) ? 'Results will appear after the job finishes.' : 'No results are available for this run.'}</p>
        {/if}
      {:else}
        <p class="note">This job is not an abliteration run.</p>
      {/if}
    </div>
  </div>
</div>

<style>
  .workbench { display: grid; align-items: start; grid-template-columns: minmax(13rem, 1fr) minmax(0, 3fr); gap: var(--s-4); }
  .readout { min-width: 0; }
  .run-list { list-style: none; padding: 0; margin: 0; }
  .run-list li { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s-2); padding-block: var(--s-2); }
  .run-list li + li { border-top: 1px solid var(--line-soft); }
  .run-list a { display: grid; min-width: 0; border-radius: var(--r-sm); padding: var(--s-1); }
  .run-list a[aria-current] { background: var(--surface-2); font-weight: 600; }
  @media (max-width: 760px) { .workbench { grid-template-columns: minmax(0, 1fr); } }
</style>
