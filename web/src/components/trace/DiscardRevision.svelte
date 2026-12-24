<script lang="ts">
  // Operator discard of a revision that is not published. The controller has
  // no other way to decline a publish request.
  import { api } from '../../lib/api';
  import { Submission } from '../../lib/submit.svelte';
  import type { ScratchRevision } from '../../lib/weightspace';
  import Confirm from '../Confirm.svelte';

  let { rev, block, ondiscarded, next }: {
    rev: ScratchRevision;
    /** Why the controller would refuse. */
    block: string | null;
    ondiscarded: (rev: ScratchRevision) => void;
    /** Focus target when this control goes away. */
    next: () => HTMLElement | null | undefined;
  } = $props();
  const uid = $props.id();
  const asked = $derived(rev.state === 'publish_requested');
  /** The controller removes only files that it stores. */
  const onWorker = $derived(rev.kind === 'scratch_hgn' || rev.kind === 'scratch_indexed_hf');
  const submission = new Submission();

  async function discard(event: MouseEvent) {
    const { id } = rev;
    const done = await submission.send(`edits.discard:${id}`, { id }, (_, key) => api.discardScratch(id, key.replace(/^conv-/, 'discard-')), event);
    if (submission.error) throw new Error(submission.error);
    if (!done) return false;
    ondiscarded(rev);
  }
</script>

<div class="discard">
  <Confirm trigger={asked ? 'Decline and discard…' : 'Discard revision…'} name="Confirm discard" keep="Keep revision" confirm="Discard revision"
    busyLabel="Discarding…" boxed disabled={!!block} describedby={block ? `${uid}-why` : undefined} action={discard} {next}>
    Discard revision <span class="mono">{rev.id.slice(0, 8)}</span>? You cannot get it back. {onWorker
      ? 'The worker keeps its files. This page does not show the revision again.' : 'The controller removes its files.'}
  </Confirm>
  {#if block}<span class="xs muted" id="{uid}-why">{block}</span>{/if}
</div>

<style>
  .discard {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px var(--s-3);
  }
</style>
