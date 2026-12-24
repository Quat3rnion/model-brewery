<script lang="ts">
  // Operator removal of the files of a published revision. The record stays.
  import { api } from '../../lib/api';
  import { focusAfterRemoval } from '../../lib/focus';
  import { formatBytes } from '../../lib/format';
  import { Submission } from '../../lib/submit.svelte';
  import type { ScratchRevision } from '../../lib/weightspace';

  let { rev, ondiscarded }: { rev: ScratchRevision; ondiscarded: () => void } = $props();
  const uid = $props.id();
  let confirming = $state(false);
  const submission = new Submission();
  const byId = (name: string) => document.getElementById(`${uid}-${name}`);

  async function discard(event: MouseEvent) {
    const done = await submission.send(`edits.discard-files:${rev.id}`, { sha256: rev.sha256 },
      (body, key) => api.discardScratchFiles(rev.id, body, key.replace(/^conv-/, 'discard-')), event);
    if (done) ondiscarded();
  }
</script>

<section aria-labelledby="{uid}-h" class="stack">
  <h3 id="{uid}-h">Stored files</h3>
  <p class="small muted">This revision is published, or a published revision comes from it. Its files stay on the controller until you remove them. They do not count against the revision limit.</p>
  {#if confirming}
    <div class="note warn stack" role="group" aria-label="Confirm file removal">
      <p class="small">
        Remove the files of revision <span class="mono">{rev.id.slice(0, 8)}</span>? You cannot get them back, and you cannot edit, check or compare this revision again.
        {#if rev.library_model_id}The Library entry uses the same file. The entry stays, but its file is gone.{/if}
        {#if rev.gguf}This also removes the private GGUF file ({formatBytes(rev.gguf.bytes)}).{/if}
      </p>
      <div class="row">
        <button type="button" class="btn small" id="{uid}-keep" disabled={submission.busy}
          onclick={() => focusAfterRemoval(() => { confirming = false; }, () => byId('open'))}>Keep files</button>
        <button type="button" class="btn small danger" disabled={submission.busy} aria-busy={submission.busy} onclick={discard}>{submission.busy ? 'Removing…' : 'Remove files'}</button>
      </div>
    </div>
  {:else}
    <div><button type="button" class="btn small danger" id="{uid}-open"
      onclick={() => focusAfterRemoval(() => { confirming = true; }, () => byId('keep'))}>Remove files…</button></div>
  {/if}
  {#if submission.error}<p class="note bad small" role="alert">{submission.error}</p>{/if}
</section>

<style>
  h3 {
    font-size: var(--fs-md);
    font-weight: 600;
  }
  .stack {
    gap: var(--s-2);
  }
</style>
