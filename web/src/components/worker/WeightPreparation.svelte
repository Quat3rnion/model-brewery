<script lang="ts">
  // The record that lets a worker read a large source without a new hash of all its files.
  import { api, errorText } from '../../lib/api';
  import type { WorkerLane } from '../../lib/contract.gen';
  import { formatBytes, formatTime, isActive, modelLabel } from '../../lib/format';
  import { keepFocus } from '../../lib/focus';
  import { keyed } from '../../lib/keyed.svelte';
  import { brewery } from '../../lib/store.svelte';
  import type { Model } from '../../lib/types';
  import { needsRecord, preparation, PREPARATION } from '../../lib/worker-settings';
  import Badge from '../Badge.svelte';
  import CancelButton from '../CancelButton.svelte';
  import JobLink from '../JobLink.svelte';
  import JobProgress from '../JobProgress.svelte';

  let { model, lane, reload, buttonId }: {
    model: Model; lane: WorkerLane | undefined;
    /** Read the lanes again. The record of an ended job is there. */
    reload: () => Promise<unknown>; buttonId?: string;
  } = $props();
  let busy = $state(false);
  let reading = $state(false);
  let error = $state<string | null>(null);
  let status = $state<HTMLElement>();
  const p = $derived(preparation(lane, model, brewery.jobs));
  const proof = $derived('proof' in p ? p.proof : undefined);
  const blocker = $derived(!lane ? 'The controller did not report a weight editor for this host.' : lane.status === 'unsupported' ? 'Update the worker first.' : undefined);
  let active = '';
  keyed(() => p.job ? `${p.job.id} ${p.job.state}` : '', () => {
    if (isActive(p.job?.state)) { active = p.job!.id; return; }
    if (!active) return;
    active = '';
    reading = true;
    void reload().finally(() => { reading = false; });
  });
  // A preparation of another model has nothing to do with this one.
  keyed(() => model.id, () => { error = null; });
  async function prepare() {
    if (busy || blocker || !lane) return;
    busy = true;
    error = null;
    const id = model.id;
    try {
      await api.prepareWeights({ worker: model.host, lane: lane.id, model_id: id });
      await brewery.refresh();
    } catch (e) {
      if (model.id === id) error = errorText(e);
    } finally { busy = false; }
  }
</script>

<div class="prep" bind:this={status} tabindex="-1" role="group" aria-label="Preparation of {modelLabel(model)}">
  <div class="row" role="status">
    {#if reading}<Badge tone="info" label="Reading the record" />{:else}<Badge {...PREPARATION[p.state]} />{/if}
    {#if proof && !reading && p.state !== 'preparing'}<span class="small num">{formatBytes(proof.bytes)} in {proof.members} {proof.members === 1 ? 'file' : 'files'}, prepared {formatTime(proof.completed_at_ms)}</span>{/if}
  </div>
  {#if p.state === 'preparing'}
    <JobProgress job={p.job} label="Progress of the preparation" />
    <div class="row"><CancelButton job={p.job} next={() => status} /><span class="xs">Job <JobLink id={p.job.id} /></span></div>
    <p class="xs muted">The worker reads each file one time. You can leave this page.</p>
  {:else if !reading}
    {#if p.state === 'changed'}<p class="small">The files are not the ones that the worker read. Prepare them again before the next read.</p>
    {:else if p.state === 'unknown'}<p class="small">The worker did not compare the files with this record yet. It does so at the next read.</p>
    {:else if p.state === 'none' && !needsRecord(model)}<p class="small">This file is small. The worker can read it without a record.</p>
    {:else if p.state === 'none'}<p class="small">The worker needs a record before it can read the weights of a source larger than 64 MiB. To make it, the worker reads all files one time.</p>{/if}
    {#if p.state === 'failed'}<p class="note bad small break">{p.job?.error ?? 'The job did not end well.'} <JobLink id={p.job!.id} label="Open the job" /></p>{/if}
    <div class="row">
      <button id={buttonId} type="button" class="btn" class:primary={p.state !== 'ready' && p.state !== 'unknown'} disabled={busy || !!blocker} aria-busy={busy}
        onclick={() => keepFocus(prepare, () => status)}>{busy ? 'Starting…' : proof ? 'Prepare again' : 'Prepare for weight reading'}</button>
      {#if blocker}<span class="small">{blocker}</span>{/if}
    </div>
  {/if}
  {#if error}<p class="note bad small break" role="alert">{error}</p>{/if}
</div>

<style>
  .prep {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
    min-width: 0;
  }
</style>
