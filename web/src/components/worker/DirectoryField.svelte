<script lang="ts">
  // The folders that a worker can read models from. A change replaces the whole list.
  import { tick } from 'svelte';
  import type { WorkerDirectoryState, WorkerLane } from '../../lib/contract.gen';
  import { pathProblem, savedValue, tooOld } from '../../lib/worker-settings';
  import type { Edit } from '../../lib/worker-settings';
  import Badge from '../Badge.svelte';
  import FieldError from '../FieldError.svelte';

  let { lane, edit, dirty, refused, answers, disabled, set, heading }: {
    lane: WorkerLane; edit: Edit | undefined; dirty: boolean; refused?: string;
    /** The answers of the worker about the draft folders. */
    answers: WorkerDirectoryState[]; disabled: boolean; set: (edit: Edit) => void; heading: () => HTMLElement | null;
  } = $props();
  const uid = $props.id();
  let path = $state('');
  let touched = $state(false);
  let input = $state<HTMLInputElement>();
  const saved = $derived(savedValue(lane.requested, 'directories') as string[] | undefined);
  const seen = $derived(lane.verified?.effective.directories);
  const old = $derived(tooOld(lane, 'directories'));
  /** Null while the present list is not known: a change would then drop folders without a word. */
  const list = $derived(Array.isArray(edit) ? edit as string[] : edit === null ? null : saved ?? seen?.map((d) => d.path) ?? null);
  const stateOf = (p: string) => answers.find((d) => d.path === p) ?? seen?.find((d) => d.path === p);
  const problem = $derived(path ? pathProblem(path) ?? (list?.includes(path) ? 'This folder is in the list.' : undefined) : 'Enter a folder.');
  const error = $derived(refused ?? (touched ? problem : undefined));
  async function add(event: SubmitEvent) {
    event.preventDefault();
    touched = true;
    if (problem || !list) return;
    set([...list, path]);
    path = '';
    touched = false;
    await tick();
    input?.focus();
  }
  async function remove(p: string) {
    set(list!.filter((x) => x !== p));
    await tick();
    heading()?.focus();
  }
</script>

<p class="small">The worker can read models only below these folders. It cannot change files there. Folders that hold private worker state are refused.</p>
{#if edit === null}
  <p class="small">After you save, the worker uses its own list again.</p>
  <div><button type="button" class="btn small" {disabled} onclick={() => set(saved ?? [])}>Keep the saved list</button></div>
{:else if !list}
  <p class="note">The present folders are not known. Select <strong>Check now</strong> in Worker status and update first.</p>
{:else}
  <ul>
    {#each list as p (p)}
      {@const d = stateOf(p)}
      <li>
        <code>{p}</code>
        <Badge tone={!d ? 'muted' : d.ok ? 'ok' : 'bad'} label={!d ? 'Not checked' : d.ok ? 'Readable' : 'Problem'} />
        {#if !old}<button type="button" class="btn small" {disabled} aria-label="Remove {p}" onclick={() => remove(p)}>Remove</button>{/if}
        {#if d && !d.ok}<span class="xs bad">{d.reason ?? 'The worker cannot read this folder.'}</span>{/if}
      </li>
    {:else}<li class="muted small">No folders. The worker cannot read a model.</li>{/each}
  </ul>
  {#if !old}
    <form class="field" onsubmit={add} novalidate>
      <label for={uid}>Add a directory</label>
      <div class="add">
        <input bind:this={input} id={uid} class="input mono" bind:value={path} {disabled} autocomplete="off" spellcheck="false" placeholder="/path/to/models"
          aria-invalid={error ? 'true' : undefined} aria-describedby={error ? `${uid}-error` : `${uid}-hint`} onblur={() => touched = !!path} />
        <button type="submit" class="btn" {disabled}>Add</button>
      </div>
      <FieldError id="{uid}-error" {error} />
      {#if !error}<span class="hint" id="{uid}-hint">The absolute path on this worker.</span>{/if}
    </form>
    <div class="row">
      {#if dirty}<Badge tone="warn" label="Unsaved" />{/if}
      {#if saved || Array.isArray(edit)}<button type="button" class="btn small" {disabled} onclick={async () => { set(null); await tick(); heading()?.focus(); }}>Use the worker’s default</button>{/if}
    </div>
  {/if}
{/if}

<style>
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  li {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s-1) var(--s-3);
    min-height: 40px;
    border-top: 1px solid var(--line-soft);
  }
  code {
    flex: 1 1 14rem;
    min-width: 0;
    overflow-wrap: anywhere;
  }
  li .bad {
    flex-basis: 100%;
    color: var(--bad);
    padding-bottom: var(--s-2);
  }
  .add {
    display: flex;
    gap: var(--s-2);
  }
</style>
