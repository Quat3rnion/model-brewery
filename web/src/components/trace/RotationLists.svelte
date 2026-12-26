<script lang="ts">
  // The imported rotation lists, the import of a list file and the removal of an unused list.
  import { api } from '../../lib/api';
  import type { RotationList } from '../../lib/contract.gen';
  import { formatTime, shortHash } from '../../lib/format';
  import { Submission } from '../../lib/submit.svelte';
  import Confirm from '../Confirm.svelte';
  import Submit from '../Submit.svelte';

  let { lists, error, onchanged }: { lists: RotationList[] | null; error: string | null; onchanged: () => void } = $props();
  const uid = $props.id();
  // The limit of the import route.
  const MAX_FILE = 8 << 20;
  let input: HTMLInputElement | undefined = $state();
  let file = $state.raw<File | null>(null);
  let name = $state('');
  let source = $state('');
  let imported = $state<RotationList | null>(null);
  let heading: HTMLElement | undefined = $state();
  const submission = new Submission();
  const blockers = $derived([
    ...(!file ? ['Select a list file.'] : file.size > MAX_FILE ? ['The list file exceeds 8 MiB.'] : []),
    ...(!name.trim() ? ['Enter a name.'] : []),
  ]);

  async function run(event: MouseEvent) {
    if (blockers.length || !file) return;
    imported = null;
    const chosen = file;
    const reply = await submission.send('edits.rotation-import', { file: chosen.name, size: chosen.size, name, source },
      () => api.importRotationList(chosen, name.trim(), source.trim()), event);
    if (!reply) return;
    imported = reply;
    file = null;
    name = source = '';
    if (input) input.value = '';
    onchanged();
  }

  /** The controller refuses a list in use. Confirm shows that reason. */
  async function remove(id: string) {
    await api.removeRotationList(id);
    imported = null;
    onchanged();
  }
</script>

<section class="panel rotation" aria-labelledby="{uid}-h">
  <header><h2 id="{uid}-h" tabindex="-1" bind:this={heading}>Rotation lists</h2><span class="xs muted">{lists?.length ?? 0} lists</span></header>
  <div class="body stack">
    {#if error}<p class="note bad small" role="alert">Could not read rotation lists: {error}</p>{/if}
    {#if lists?.length}
      <div class="table-wrap">
        <table class="data num stackable">
          <caption class="sr-only">Imported rotation lists</caption>
          <thead><tr><th scope="col">Name</th><th scope="col">Pairs</th><th scope="col">Source</th><th scope="col">List SHA-256</th><th scope="col">Imported</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead>
          <tbody>
            {#each lists as l (l.id)}
              <tr>
                <th scope="row" class="break">{l.name}</th>
                <td data-label="Pairs">{l.pairs}</td>
                <td data-label="Source" class="break">{l.source ?? '—'}</td>
                <td data-label="List SHA-256" class="mono" title={l.sha256}>{shortHash(l.sha256)}</td>
                <td data-label="Imported">{formatTime(l.created_at_ms)}</td>
                <td>
                  <Confirm trigger="Delete" triggerLabel="Delete {l.name}" name="Confirm deletion of {l.name}"
                    keep="Keep list" confirm="Delete list" busyLabel="Deleting…" action={() => remove(l.id)} next={() => heading}>
                    This removes the list. You can import its file again.
                  </Confirm>
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
    <details class="disclosure">
      <summary><span class="small t">Import a list file</span></summary>
      <div class="stack body">
        <p class="small muted" id="{uid}-hint">
          Use a brewery.rotation-list.v1 file or a Rogue edits.json, at most 8 MiB. Only 90 degree rotations are accepted.
        </p>
        <div class="grid-2">
          <div class="field">
            <label for="{uid}-file">List file</label>
            <input id="{uid}-file" bind:this={input} class="input" type="file" accept=".json,application/json" aria-describedby="{uid}-hint" onchange={(e) => { file = e.currentTarget.files?.[0] ?? null; }} />
          </div>
          <div class="field">
            <label for="{uid}-name">Name</label>
            <input id="{uid}-name" class="input" bind:value={name} maxlength="200" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-source">Source <span class="muted">(optional URL or revision)</span></label>
            <input id="{uid}-source" class="input" bind:value={source} maxlength="2048" autocomplete="off" />
          </div>
        </div>
        <Submit {blockers} busy={submission.busy} onclick={run} variant="secondary">Import list</Submit>
        {#if submission.error}<p class="note bad small" role="alert">{submission.error}</p>{/if}
      </div>
    </details>
    <p class="small" role="status">{imported ? `Imported ${imported.name}: ${imported.pairs} pairs.` : ''}</p>
  </div>
</section>

<style>
  .t {
    font-weight: 500;
  }
  .body .body {
    padding-top: var(--s-2);
  }
</style>
