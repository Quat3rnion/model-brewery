<script lang="ts">
  import type { Submitter } from '../lib/submit.svelte';
  import { brewery } from '../lib/store.svelte';
  import { isTerminal } from '../lib/format';
  import JobLink from './JobLink.svelte';
  import JobState from './JobState.svelte';
  import WeightFix from './worker/WeightFix.svelte';
  let { s, resultLinkLabel, allowRepeat = true }: { s: Submitter; resultLinkLabel?: string; allowRepeat?: boolean } = $props();
  // The state of the job now, not at the moment of the request.
  const current = $derived(brewery.jobs.find((job) => job.id === s.job?.id));
  let element: HTMLElement | undefined = $state();
  $effect(() => {
    const submitter = s;
    const status = element;
    submitter.statusElement = status;
    return () => {
      if (submitter.statusElement === status) submitter.statusElement = undefined;
    };
  });
</script>

<div aria-live="polite" class="xs" bind:this={element}>
  {#if s.error}
    <p class="note bad" role="alert" tabindex="-1">{s.error}</p>
  {:else if s.job}
    <p class="muted">{s.repeat ? 'This request is already queued as job' : s.replayed ? 'This request was already queued as job' : 'Queued as job'} <JobLink id={s.job.id} label={resultLinkLabel} />. {s.replayed ? 'No second job was queued.' : ''}
      {#if isTerminal(current?.state) && current}<JobState job={current} />{:else if current?.state === 'running'}It is running now.{:else if !s.replayed}It runs when the queue reaches it.{/if}</p>
    {#if current?.error}<p class="err break">{current.error}</p><WeightFix job={current} />{/if}
  {/if}
  {#if s.repeat && allowRepeat}
    <button type="button" class="btn small" disabled={s.busy} onclick={s.repeat}>Queue another</button>
  {/if}
</div>

<style>
  .err {
    color: var(--bad);
  }
</style>
