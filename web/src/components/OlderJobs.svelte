<script lang="ts">
  // The end of a list of jobs: older pages, a read in progress, or an error.
  import { focusWhenRemoved, pageHeading } from '../lib/focus';
  import type { JobHistory } from '../lib/job-history.svelte';
  import LoadError from './LoadError.svelte';

  let { history, what = 'jobs', onmore, next = pageHeading }: {
    history: JobHistory;
    /** The rows, in the plural: "Show older traces". */
    what?: string;
    onmore?: () => void;
    /** Focus target when the last page is read and the button goes away. */
    next?: () => HTMLElement | null | undefined;
  } = $props();
</script>

{#if history.error}
  <LoadError text="Older {what} could not be read: {history.error}" retry={history.more} />
{:else if history.hasMore}
  <div class="older">
    <button type="button" class="btn small" aria-disabled={history.busy} aria-busy={history.busy} {@attach focusWhenRemoved(next)}
      onclick={() => { if (!history.busy) { onmore?.(); void history.more(); } }}>{history.busy ? `Reading older ${what}…` : `Show older ${what}`}</button>
  </div>
{/if}

<style>
  .older {
    padding: var(--s-2) 0;
  }
</style>
