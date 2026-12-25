<script lang="ts">
  // One durable conversion workflow: stage list with job links, output entry, cancel.
  import Badge from './Badge.svelte';
  import JobProgress from './JobProgress.svelte';
  import ComponentEvidence from './ComponentEvidence.svelte';
  import { selectionFrom } from '../lib/components';
  import Confirm from './Confirm.svelte';
  import { api } from '../lib/api';
  import { brewery } from '../lib/store.svelte';
  import { conversions } from '../lib/conversions.svelte';
  import { formatTime, hostName, modelLabel } from '../lib/format';
  import { parseConversion, stageRows, STAGE_LABEL, type Conversion, type StageStatus } from '../lib/conversion';
  import type { Tone } from '../lib/format';

  let { c }: { c: Conversion } = $props();
  const uid = $props.id();
  // Stage jobs that are older than the snapshot are read only when the operator opens the components.
  let opened = $state(false);
  const stageIds = $derived((['inspect', 'plan', 'convert', 'verify'] as const).map((st) => c.jobIds[st]).filter((id): id is string => !!id));
  const jobs = $derived(opened ? brewery.jobs : brewery.recent);
  const unread = $derived(brewery.hasOlder ? stageIds.filter((id) => !jobs.some((j) => j.id === id) && !brewery.missing.has(id)) : []);
  $effect(() => { if (opened) brewery.want(stageIds); });
  const hosts = $derived(brewery.state?.hosts ?? []);
  const models = $derived(brewery.state?.models ?? []);
  const states = $derived(Object.fromEntries(jobs.map((j) => [j.id, String(j.state)])));
  const rows = $derived(stageRows(c, states));
  const current = $derived(c.stage && c.state === 'running' ? jobs.find((j) => j.id === c.jobIds[c.stage!]) : undefined);
  const source = $derived(models.find((m) => m.id === c.inputIds[0]));
  const output = $derived(c.artifactModelId ? models.find((m) => m.id === c.artifactModelId) : undefined);
  const ggufPreset = $derived(c.format === 'gguf' && typeof c.options.preset === 'string' ? c.options.preset : null);
  const layerRecipe = $derived(!!c.options.layer_recipe);
  const nativeRecipe = $derived(c.format !== 'gguf' && layerRecipe);
  const profile = $derived(layerRecipe ? (nativeRecipe ? 'HGN layer recipe' : 'GGUF layer recipe') : c.format === 'gguf' ? `GGUF ${c.profileRevision ? `${c.profileName ?? 'profile'} · ${c.profileRevision.slice(0, 10)}` : (ggufPreset ?? '')}` : c.profileRevision ? `${c.profileName ?? 'Custom profile'} · ${c.profileRevision.slice(0, 10)}` : typeof c.options.profile === 'string' ? (c.options.profile === 'v2' ? 'HGN v2' : c.options.profile === 'ht43' ? 'HT43' : c.options.profile) : 'Converter default');

  const TONE: Record<StageStatus, Tone> = { pending: 'muted', queued: 'muted', running: 'info', succeeded: 'ok', failed: 'bad', cancelled: 'warn', skipped: 'muted', unknown: 'muted' };
  const LABEL: Record<StageStatus, string> = { pending: 'Waiting', queued: 'Queued', running: 'Running', succeeded: 'Done', failed: 'Failed', cancelled: 'Cancelled', skipped: 'Not run', unknown: 'Unknown' };
  const OVERALL: Record<string, [Tone, string]> = { running: ['info', 'Running'], succeeded: ['ok', 'Verified bundle ready'], failed: ['bad', 'Failed'], cancelled: ['warn', 'Cancelled'] };
  const requested = $derived(selectionFrom(c.inputIds, c.options));
  const replaced = $derived(Object.values(requested).some(Boolean));
  // Newest stage result that states components (plan, convert or verify).
  const evidenceJob = $derived(
    (['verify', 'convert', 'plan', 'inspect'] as const).map((st) => c.jobIds[st]).filter((id): id is string => !!id).map((id) => brewery.details[id]).find((d) => d && d.result && typeof d.result === 'object' && 'components' in (d.result as object)),
  );
  $effect(() => {
    // Load finished stage details once so their component evidence can be shown.
    for (const id of stageIds) if (jobs.find((x) => x.id === id)?.state === 'succeeded') brewery.ensureJob(id);
  });
  const overall = $derived(c.state === 'succeeded' && c.format === 'strata' ? ['ok', 'Verified STRATA pack ready'] as [Tone, string]
    : c.state === 'succeeded' && nativeRecipe ? ['ok', 'Structural HGN archive ready'] as [Tone, string]
    : c.state === 'succeeded' && c.format === 'gguf' ? ['ok', 'Verified GGUF ready'] as [Tone, string]
    : OVERALL[c.state] ?? (['muted', c.state] as [Tone, string]));

  let title: HTMLHeadingElement | undefined = $state();
  async function cancel() {
    const r = parseConversion(await api.cancelConversion(c.id));
    if (r) conversions.upsert(r);
    void conversions.refresh();
  }
</script>

<article class="run" aria-labelledby="{uid}-h">
  <header class="top">
    <div class="who">
      <h3 id="{uid}-h" class="title" tabindex="-1" bind:this={title}>{source ? modelLabel(source) : 'Source not in Library'} → {c.format === 'strata' ? 'STRATA Balanced' : profile}</h3>
      <p class="xs muted break">
        on {c.requestedHost === 'auto' && c.host ? `${hostName(hosts, c.host)} (pool)` : hostName(hosts, c.host)}{#if c.createdAt}{' · started '}{formatTime(c.createdAt)}{/if}{' · '}<span class="mono">{c.id}</span>
      </p>
    </div>
    <div class="side">
      <Badge tone={overall[0]} label={overall[1]} />
      {#if c.state === 'running'}
        {#if c.cancelRequested}
          <span class="xs muted">Cancel requested</span>
        {:else}
          <Confirm trigger="Cancel" triggerLabel="Cancel conversion {c.id}" name="Confirm cancellation" keep="Keep running"
            confirm="Confirm cancel" busyLabel="Cancelling…" action={cancel} next={() => title}>The current stage stops. Later stages do not start.</Confirm>
        {/if}
      {/if}
    </div>
  </header>
  <ol class="stages" aria-label="Stages">
    {#each rows as r (r.stage)}
      <li class:now={r.status === 'running'}>
        <span class="sname">{STAGE_LABEL[r.stage]}</span>
        <Badge tone={TONE[r.status]} label={LABEL[r.status]} />
        {#if r.jobId}<a class="xs" href="#/jobs/{encodeURIComponent(r.jobId)}" aria-label="{STAGE_LABEL[r.stage]} job {r.jobId}">Job</a>{/if}
      </li>
    {/each}
  </ol>

  {#if current}
    <JobProgress job={current} compact label="Progress of {current.kind} stage" />
  {/if}
  {#if replaced || evidenceJob || unread.length || opened}
    <details class="disclosure" bind:open={opened}>
      <summary><span class="xs"><strong>Components</strong></span><span class="xs muted">{replaced ? 'Replacements requested' : 'Defaults'}{evidenceJob ? ' · reported' : unread.length ? ' · open to read the older stage jobs' : ''}</span></summary>
      <ComponentEvidence {requested} result={evidenceJob?.result} title="Per component" />
      {#if unread.length}
        {@const failed = unread.map((id) => brewery.lookupErrors[id]).find(Boolean)}
        <p class="xs muted" role="status">{failed ? `The stage jobs could not be read: ${failed} The page tries again.` : 'Reading the stage jobs…'}</p>
      {/if}
    </details>
  {/if}
  {#if c.error}<p class="note bad">{c.error}</p>{/if}
  {#if c.state === 'succeeded'}
    <p class="small">
      {#if c.artifactModelId}Output: <a href="#/library?entry={encodeURIComponent(c.artifactModelId)}">{output ? modelLabel(output) : c.artifactModelId} in the Library</a>.{:else}Finished; the controller did not name an output entry.{/if}
      {#if nativeRecipe}The native reader verified the archive structure. Runtime loading and quality were not tested.
      {:else if c.qualityStatus === 'passed'}The CPU runtime loaded the file and the perplexity check passed.
      {:else if c.qualityReason}{c.qualityReason}
      {:else}File verification passed. This does not prove GPU execution or quality.{/if}
      This result is not release-qualified.
    </p>
  {/if}
</article>

<style>
  .run {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
    padding: var(--s-3) var(--s-4);
    border-bottom: 1px solid var(--line-soft);
  }
  .run:last-child {
    border-bottom: none;
  }
  .top {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-2) var(--s-4);
    justify-content: space-between;
    align-items: flex-start;
  }
  .who {
    min-width: 0;
  }
  .title {
    font-size: var(--fs-md);
    font-weight: 600;
    overflow-wrap: anywhere;
  }
  .side {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s-2);
  }
  .stages {
    list-style: none;
    margin: 0;
    padding: 0;
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: var(--s-2);
  }
  .stages li {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px 8px;
    padding: 6px 8px;
    border: 1px solid var(--line-soft);
    border-radius: var(--r-md);
    min-width: 0;
  }
  .stages li.now {
    border-color: var(--info);
  }
  .sname {
    font-size: var(--fs-sm);
    font-weight: 500;
    width: 100%;
  }
  @media (max-width: 560px) {
    .stages {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
</style>
