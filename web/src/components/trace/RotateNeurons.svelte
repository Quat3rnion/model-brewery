<script lang="ts">
  // Apply an imported rotation list to one scratch revision. The result is a
  // new child, so the parent stays as it is.
  import { api } from '../../lib/api';
  import { brewery } from '../../lib/store.svelte';
  import { captureResultFocus } from '../../lib/focus';
  import type { RotationList } from '../../lib/contract.gen';
  import { obj } from '../../lib/reports';
  import { rotationBlock } from '../../lib/scratch';
  import { Submission } from '../../lib/submit.svelte';
  import type { ScratchRevision } from '../../lib/weightspace';
  import JobLink from '../JobLink.svelte';
  import Submit from '../Submit.svelte';

  let { rev, lists, picked = null, onrotated }: {
    rev: ScratchRevision; lists: RotationList[]; /** Open with this list. */ picked?: { id: string } | null; onrotated: () => void;
  } = $props();
  let details: HTMLDetailsElement | undefined = $state();
  let select: HTMLSelectElement | undefined = $state();
  const uid = $props.id();
  let listId = $state('');
  let accepted = $state<{ id: string; job: boolean } | null>(null);
  const submission = new Submission();
  const list = $derived(lists.find((l) => l.id === listId));
  const blockers = $derived.by(() => {
    const parent = rotationBlock(rev);
    if (parent) return [parent];
    if (!lists.length) return ['Import a rotation list first.'];
    return list ? [] : ['Select a rotation list.'];
  });

  $effect(() => {
    if (!picked || !details || !select) return;
    listId = picked.id;
    details.open = true;
    select.focus();
  });

  async function run(event: MouseEvent) {
    if (blockers.length || !list) return;
    accepted = null;
    const focus = captureResultFocus(event);
    const button = event.currentTarget as HTMLElement;
    const id = rev.id;
    const body = { sha256: rev.sha256, rotation_list_id: list.id, rotation_list_sha256: list.sha256 };
    const reply = obj(await submission.send(`edits.rotate:${id}`, body,
      (body, key) => api.rotateNeurons(id, body, key.replace(/^conv-/, 'rotate-')), event));
    void focus?.(() => button);
    if (!reply || typeof reply.id !== 'string') return;
    // Standalone weights answer with the revision, an indexed edit with a job.
    accepted = { id: reply.id, job: !reply.provenance };
    onrotated();
    void brewery.refresh();
  }
</script>

<details class="disclosure" bind:this={details}>
  <summary><span class="small t">Rotate neurons</span> <span class="xs s">{list ? list.name : 'No list selected'}</span></summary>
  <div class="stack body">
    <p class="small muted">
      A rotation list turns pairs of MLP down projection columns by 90 degrees in a new child. This edit can weaken safeguards and reduce accuracy. Check both before you use the child.
    </p>
    <div class="field">
      <label for="{uid}-list">Rotation list</label>
      <select id="{uid}-list" class="input" bind:value={listId} bind:this={select}>
        <option value="">Select a list</option>
        {#each lists as l (l.id)}<option value={l.id}>{l.name} · {l.pairs} pairs · {l.sha256.slice(0, 8)}</option>{/each}
      </select>
    </div>
    <Submit variant="secondary" {blockers} busy={submission.busy} onclick={run}>Rotate neurons</Submit>
    <div aria-live="polite" class="small">
      {#if submission.error}<p class="note bad" role="alert">{submission.error}</p>
      {:else if accepted?.job}<p>Rotation queued as <JobLink id={accepted.id} label="job {accepted.id.slice(0, 8)}" />.</p>
      {:else if accepted}<p>Made <a href="#/edits?rev={encodeURIComponent(accepted.id)}">revision {accepted.id.slice(0, 8)}</a>.</p>{/if}
    </div>
  </div>
</details>

<style>
  .t {
    font-weight: 500;
  }
  .body {
    padding-top: var(--s-2);
  }
</style>
