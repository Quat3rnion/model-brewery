<script lang="ts">
  import { onMount, untrack } from 'svelte';
  import Badge from '../components/Badge.svelte';
  import JobLink from '../components/JobLink.svelte';
  import LoadError from '../components/LoadError.svelte';
  import BiprojectedLaunch from '../components/abliteration/BiprojectedLaunch.svelte';
  import ContrastiveLoraLaunch from '../components/abliteration/ContrastiveLoraLaunch.svelte';
  import DirectionResult from '../components/abliteration/DirectionResult.svelte';
  import HereticLaunch from '../components/abliteration/HereticLaunch.svelte';
  import HereticResult from '../components/abliteration/HereticResult.svelte';
  import SearchResult from '../components/abliteration/SearchResult.svelte';
  import RotationSearch from '../components/trace/RotationSearch.svelte';
  import { abliterationKinds as kinds, behaviorNames, parseDirection, parseSearch, type DirectionArtifact } from '../lib/abliteration';
  import { JobHistory } from '../lib/job-history.svelte';
  import { JobReader } from '../lib/job-reader.svelte';
  import OlderJobs from '../components/OlderJobs.svelte';
  import { api, ApiError, errorText, type DirectionSummary } from '../lib/api';
  import type { EvaluationSetSummary } from '../lib/contract.gen';
  import { feed } from '../lib/feed';
  import { isActive, newestFirst, shortHash, stateLabel, stateTone } from '../lib/format';
  import { Poller } from '../lib/poller';
  import { obj } from '../lib/reports';
  import { parseScratchList, parseScratchRevision } from '../lib/scratch';
  import { hashParam, route } from '../lib/route.svelte';
  import { brewery } from '../lib/store.svelte';
  import type { JobDetail, JobSummary } from '../lib/types';
  import type { ScratchRevision } from '../lib/weightspace';

  type MethodTab = 'rogue' | 'heretic' | 'biprojected' | 'contrastive_lora';
  const METHOD_TABS: { id: MethodTab; label: string }[] = [
    { id: 'rogue', label: 'Rogue Rotation' },
    { id: 'heretic', label: 'Heretic' },
    { id: 'biprojected', label: 'Biprojected' },
    { id: 'contrastive_lora', label: 'Contrastive LoRA / DPO' },
  ];

  const uid = $props.id();
  let activeTab = $state<MethodTab>('rogue');
  let tabButtons: (HTMLButtonElement | undefined)[] = $state([]);

  function onTabKeydown(event: KeyboardEvent, index: number) {
    let next: number | null = null;
    if (event.key === 'ArrowRight') next = (index + 1) % METHOD_TABS.length;
    else if (event.key === 'ArrowLeft') next = (index - 1 + METHOD_TABS.length) % METHOD_TABS.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = METHOD_TABS.length - 1;
    if (next === null) return;
    event.preventDefault();
    activeTab = METHOD_TABS[next].id;
    tabButtons[next]?.focus();
  }

  const history = new JobHistory(() => Object.keys(kinds).map(kind => ({ kind })), { limit: 20 });
  const jobs = $derived(newestFirst(history.jobs.filter(j => Object.hasOwn(kinds, j.kind))));
  const hereticJobs = $derived(jobs.filter(j => j.kind === 'heretic' || j.kind === 'heretic_reproduce'));
  const loraJobs = $derived(jobs.filter(j => j.kind === 'contrastive_lora'));
  const selected = $derived(hashParam(route.hash, 'job'));
  let scratchRows = $state.raw<ScratchRevision[]>([]);
  let directions = $state.raw<DirectionSummary[]>([]);
  let evalSets = $state.raw<EvaluationSetSummary[]>([]);
  let chosenRevId = $state('');
  const eligibleRevs = $derived(scratchRows.filter(
    r => r.state === 'scratch' && (r.kind === 'scratch' || r.kind === 'scratch_indexed_hf'),
  ));
  const chosenRev = $derived(eligibleRevs.find(r => r.id === chosenRevId) ?? eligibleRevs[0] ?? null);
  const scratchPoll = new Poller<unknown>({
    load: feed.follow('scratch', (signal) => api.scratch(signal)),
    done: (raw) => {
      if (raw === null) return;
      scratchRows = parseScratchList(raw).rows;
    },
    failed: () => {},
    every: () => null,
  });
  $effect(() => {
    void scratchPoll.refresh();
    return () => scratchPoll.stop();
  });
  $effect(() => {
    if (!chosenRevId && eligibleRevs[0]) chosenRevId = eligibleRevs[0].id;
  });

  async function refreshSupportingLists() {
    try {
      const res = await api.listDirections();
      if (Array.isArray(res?.directions)) directions = res.directions;
    } catch { /* optional for read-only mocks */ }
    try {
      const res = await api.evaluationSets();
      if (Array.isArray(res?.sets)) evalSets = res.sets;
    } catch { /* optional for read-only mocks */ }
  }

  onMount(() => {
    void refreshSupportingLists();
  });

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
  const loraResult = $derived(detail && detail.kind === 'contrastive_lora' ? obj(detail.result) : null);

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
    <p class="muted">Run Rogue neuron-rotation, Heretic, norm-preserving biprojected, or bounded Contrastive LoRA / DPO abliteration and inspect run history. These results are not release-qualified.</p>
  </div>

  <div class="panel">
    <header class="hub-head">
      <div class="segmented tablist" role="tablist" aria-label="Abliteration method">
        {#each METHOD_TABS as tab, idx (tab.id)}
          <button
            type="button"
            role="tab"
            id="{uid}-tab-{tab.id}"
            aria-selected={activeTab === tab.id ? 'true' : 'false'}
            aria-controls="{uid}-panel-{tab.id}"
            tabindex={activeTab === tab.id ? 0 : -1}
            class:on={activeTab === tab.id}
            bind:this={tabButtons[idx]}
            onclick={() => { activeTab = tab.id; }}
            onkeydown={(e) => onTabKeydown(e, idx)}
          >
            {tab.label}
          </button>
        {/each}
      </div>
      <a class="small" href={chosenRev ? `#/edits?rev=${encodeURIComponent(chosenRev.id)}` : '#/edits'}>
        {chosenRev ? 'Open revision in Edits' : 'Manage revisions in Edits'}
      </a>
    </header>

    <div class="body">
      <div
        id="{uid}-panel-rogue"
        role="tabpanel"
        aria-labelledby="{uid}-tab-rogue"
        hidden={activeTab !== 'rogue'}
        class="stack"
      >
        {#if activeTab === 'rogue'}
          <h2 id="rogue-rotation-heading">Rogue neuron rotation</h2>
          {#if eligibleRevs.length}
            <div class="field">
              <label for="rogue-rev-select">Start revision</label>
              <select id="rogue-rev-select" class="input" bind:value={chosenRevId}>
                {#each eligibleRevs as r (r.id)}
                  <option value={r.id}>
                    {r.id.slice(0, 8)} · {r.provenance.method} · {r.provenance.worker} ({r.kind === 'scratch_indexed_hf' ? 'indexed HF' : 'SafeTensors'})
                  </option>
                {/each}
              </select>
            </div>
            {#if chosenRev}
              {#key chosenRev.id}
                <RotationSearch rev={chosenRev} showAll={true} onchanged={() => void scratchPoll.refresh()} />
              {/key}
            {/if}
          {:else}
            <p class="note small">No eligible scratch revision is available yet. Create a scratch copy of a SafeTensors or indexed Hugging Face model in <a href="#/edits">Edits</a> to start a Rogue neuron-rotation search.</p>
          {/if}
        {/if}
      </div>

      <div
        id="{uid}-panel-heretic"
        role="tabpanel"
        aria-labelledby="{uid}-tab-heretic"
        hidden={activeTab !== 'heretic'}
      >
        {#if activeTab === 'heretic'}
          <HereticLaunch
            revs={eligibleRevs}
            {hereticJobs}
            onLaunched={() => { void scratchPoll.refresh(); }}
          />
        {/if}
      </div>

      <div
        id="{uid}-panel-biprojected"
        role="tabpanel"
        aria-labelledby="{uid}-tab-biprojected"
        hidden={activeTab !== 'biprojected'}
      >
        {#if activeTab === 'biprojected'}
          <BiprojectedLaunch
            revs={eligibleRevs}
            {directions}
            {evalSets}
            onLaunched={() => { void scratchPoll.refresh(); void refreshSupportingLists(); }}
          />
        {/if}
      </div>

      <div
        id="{uid}-panel-contrastive_lora"
        role="tabpanel"
        aria-labelledby="{uid}-tab-contrastive_lora"
        hidden={activeTab !== 'contrastive_lora'}
      >
        {#if activeTab === 'contrastive_lora'}
          <ContrastiveLoraLaunch
            revs={eligibleRevs}
            {evalSets}
            {loraJobs}
            onLaunched={() => { void scratchPoll.refresh(); }}
          />
        {/if}
      </div>
    </div>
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
          <p class="muted">{history.busy ? 'Reading older runs…' : 'No direction, search, Heretic, or Contrastive LoRA jobs.'}</p>
        {/if}
        <OlderJobs {history} what="runs" />
      </div>
    </section>

    <div class="stack readout">
      {#if !selected}
        <p class="note">Select a run to read its results.</p>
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
        {:else if detail.kind === 'contrastive_lora' && loraResult}
          <section class="panel" aria-labelledby="clora-result-heading">
            <header>
              <h2 id="clora-result-heading">Contrastive LoRA / DPO result</h2>
              <Badge tone="muted" label="not release-qualified" />
            </header>
            <div class="body stack">
              <dl class="kv">
                {#if typeof loraResult.scratch_id === 'string'}
                  <dt>Scratch child</dt>
                  <dd class="row">
                    <a class="mono" href="#/edits?rev={encodeURIComponent(loraResult.scratch_id)}">{loraResult.scratch_id}</a>
                    {#if detail.options?.merge !== false}
                      <a class="small" href="#/edits?rev={encodeURIComponent(loraResult.scratch_id)}">Export LoRA</a>
                    {:else}
                      <span class="xs muted">(unmerged PEFT output)</span>
                    {/if}
                  </dd>
                {/if}
                {#if typeof loraResult.final_loss === 'number'}
                  <dt>Final loss</dt>
                  <dd class="num">{loraResult.final_loss.toFixed(4)}</dd>
                {/if}
                {#if typeof loraResult.mean_kl === 'number'}
                  <dt>Mean KL</dt>
                  <dd class="num">{loraResult.mean_kl.toFixed(4)}</dd>
                {/if}
                {#if typeof loraResult.steps_completed === 'number'}
                  <dt>Steps completed</dt>
                  <dd class="num">{loraResult.steps_completed}</dd>
                {/if}
                {#if typeof loraResult.tensors_merged === 'number'}
                  <dt>Tensors merged</dt>
                  <dd class="num">{loraResult.tensors_merged}</dd>
                {/if}
                {#if typeof loraResult.sha256 === 'string'}
                  <dt>SHA-256</dt>
                  <dd class="mono xs break">{shortHash(loraResult.sha256)}</dd>
                {/if}
              </dl>
            </div>
          </section>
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
  .hub-head {
    flex-wrap: wrap;
    gap: var(--s-2);
  }
  .tablist button {
    border: none;
    background: transparent;
    display: inline-flex;
    align-items: center;
    min-height: 30px;
    padding: 0 12px;
    border-radius: var(--r-sm);
    font-family: inherit;
    font-size: var(--fs-sm);
    color: var(--text-2);
    cursor: pointer;
    white-space: nowrap;
  }
  .tablist button:hover {
    color: var(--text);
    background: var(--accent-soft);
  }
  .tablist button.on {
    background: var(--accent);
    color: var(--accent-text);
    font-weight: 600;
  }
  .workbench { display: grid; align-items: start; grid-template-columns: minmax(13rem, 1fr) minmax(0, 3fr); gap: var(--s-4); }
  .readout { min-width: 0; }
  .run-list { list-style: none; padding: 0; margin: 0; }
  .run-list li { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s-2); padding-block: var(--s-2); }
  .run-list li + li { border-top: 1px solid var(--line-soft); }
  .run-list a { display: grid; min-width: 0; border-radius: var(--r-sm); padding: var(--s-1); }
  .run-list a[aria-current] { background: var(--surface-2); font-weight: 600; }
  .kv { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: var(--s-1) var(--s-3); margin: 0; font-size: var(--fs-sm); }
  .kv dt { color: var(--muted); }
  .kv dd { margin: 0; }
  @media (max-width: 760px) { .workbench { grid-template-columns: minmax(0, 1fr); } }
</style>
