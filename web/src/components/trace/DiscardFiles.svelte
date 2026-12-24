<script lang="ts">
  // Operator removal of the files of a published revision. The record stays.
  import { api } from '../../lib/api';
  import { formatBytes } from '../../lib/format';
  import { Submission } from '../../lib/submit.svelte';
  import type { ScratchRevision } from '../../lib/weightspace';
  import Confirm from '../Confirm.svelte';

  let { rev, ondiscarded, next }: { rev: ScratchRevision; ondiscarded: () => Promise<unknown>; next: () => HTMLElement | null | undefined } = $props();
  const uid = $props.id();
  const submission = new Submission();

  async function discard(event: MouseEvent) {
    const done = await submission.send(`edits.discard-files:${rev.id}`, { sha256: rev.sha256 },
      (body, key) => api.discardScratchFiles(rev.id, body, key.replace(/^conv-/, 'discard-')), event);
    if (submission.error) throw new Error(submission.error);
    if (!done) return false;
    // The next list says that the files are gone, and removes this control.
    await ondiscarded();
  }
</script>

<section aria-labelledby="{uid}-h" class="stack">
  <h3 id="{uid}-h">Stored files</h3>
  <p class="small muted">This revision is published, or a published revision comes from it. Its files stay on the controller until you remove them. They do not count against the revision limit.</p>
  <div>
  <Confirm trigger="Remove files…" name="Confirm file removal" keep="Keep files" confirm="Remove files" busyLabel="Removing…" boxed action={discard} {next}>
    Remove the files of revision <span class="mono">{rev.id.slice(0, 8)}</span>? You cannot get them back, and you cannot edit, check or compare this revision again.
    {#if rev.library_model_id}The Library entry uses the same file. The entry stays, but its file is gone.{/if}
    {#if rev.gguf}This also removes the private GGUF file ({formatBytes(rev.gguf.bytes)}).{/if}
  </Confirm>
  </div>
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
