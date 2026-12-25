<script lang="ts">
  // One program or folder that the worker uses: its path, the hash that the worker measured and the result of the check.
  import type { WorkerLane, WorkerToolChoice, WorkerToolState } from '../../lib/contract.gen';
  import { editValue, isCurrent, savedValue, tooOld, toolId, toolLabel, type Edit } from '../../lib/worker-settings';
  import { focusAfterRemoval } from '../../lib/focus';
  import Badge from '../Badge.svelte';
  import FieldError from '../FieldError.svelte';

  let { lane, name, edit, dirty, refused, answer, attempted, disabled, checking, set, settle, check }: {
    lane: WorkerLane; name: string; edit: Edit | undefined; dirty: boolean; refused?: string;
    /** The answer of the worker about the draft path. */
    answer?: WorkerToolState; attempted: boolean; disabled: boolean; checking: boolean;
    set: (edit: Edit) => void; settle: () => void; check: () => void;
  } = $props();
  const uid = $props.id();
  let touched = $state(false);
  let input = $state<HTMLInputElement>();
  const id = $derived(toolId(name));
  const saved = $derived(savedValue(lane.requested, name) as WorkerToolChoice | undefined);
  const old = $derived(tooOld(lane));
  const now = $derived(lane.verified?.effective.tools[id]);
  const shown = $derived(answer ?? now);
  const path = $derived(edit === undefined ? saved?.path ?? '' : (edit as WorkerToolChoice | null)?.path ?? '');
  const error = $derived(refused ?? (touched || attempted ? edit !== undefined && editValue(lane, name, edit).error || undefined : undefined));
  const canCheck = $derived(dirty && !!path && !editValue(lane, name, edit!).error);
</script>

<div class="tool" role="group" aria-labelledby="{uid}-name">
  <div class="row head">
    <label id="{uid}-name" for={uid}>{toolLabel(id)}</label>
    {#if answer}<Badge tone={answer.ok ? 'ok' : 'bad'} label={answer.ok ? 'New path checked' : 'New path has a problem'} />
    {:else if now}<Badge tone={now.ok ? isCurrent(lane) ? 'ok' : 'muted' : 'bad'} label={now.ok ? isCurrent(lane) ? 'Works' : 'Worked at the last check' : 'Problem'} />
    {:else}<Badge tone="muted" label={lane.verified ? 'Not configured' : 'Not checked'} />{/if}
    {#if dirty}<Badge tone="warn" label="Unsaved" />{/if}
  </div>
  <div class="path">
    <input bind:this={input} id={uid} class="input mono" value={path} placeholder={now?.resolved_path ?? 'Path on this worker'} autocomplete="off" spellcheck="false" disabled={disabled || old}
      aria-invalid={error ? 'true' : undefined} aria-describedby="{error ? `${uid}-error ` : ''}{uid}-facts"
      oninput={(e) => set(e.currentTarget.value ? { path: e.currentTarget.value } : null)} onchange={settle} onblur={() => touched = true} />
    {#if canCheck}<button type="button" class="btn" disabled={disabled && !checking} aria-busy={checking} onclick={check}>{checking ? 'Checking…' : 'Check'}</button>{/if}
  </div>
  <FieldError id="{uid}-error" {error} />
  <div class="facts xs" id="{uid}-facts" aria-live="polite">
    {#if answer?.ok}<p>This path works.{answer.version ? ` Version ${answer.version}.` : ''} Save to use it.</p>
    {:else if !answer && now && !now.ok}<p class="bad">{now.reason ?? 'The worker cannot use this path.'}</p>{/if}
    <dl>
      {#if !answer && now?.resolved_path}<dt>Worker uses</dt><dd class="mono">{now.resolved_path}{#if !now.requested_path}{" "}<span class="note-text">the worker’s default</span>{/if}</dd>{/if}
      {#if !answer && now?.version}<dt>Version</dt><dd>{now.version}</dd>{/if}
      {#if shown?.sha256}<dt>Measured SHA-256</dt><dd class="mono">{shown.sha256}</dd>{/if}
      {#if shown?.required_sha256}<dt>Required SHA-256</dt><dd>{#if shown.required_sha256 === shown.sha256}The same as the measured hash{:else}<span class="mono">{shown.required_sha256}</span>{/if}</dd>{/if}
      {#if dirty}<dt>Saved</dt><dd class:mono={!!saved}>{saved?.path ?? 'The worker’s default'}</dd>{/if}
    </dl>
  </div>
  {#if path && !old}<div><button type="button" class="btn small" {disabled}
    onclick={() => focusAfterRemoval(() => { set(null); settle(); }, () => input)}>Use the worker’s default</button></div>{/if}
</div>

<style>
  .tool {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
    padding-block: var(--s-3);
    border-top: 1px solid var(--line-soft);
    min-width: 0;
  }
  label {
    font-weight: 600;
    font-size: var(--fs-sm);
  }
  .path {
    display: flex;
    gap: var(--s-2);
  }
  .facts {
    display: flex;
    flex-direction: column;
    gap: var(--s-1);
  }
  dl {
    display: grid;
    grid-template-columns: max-content minmax(0, 1fr);
    gap: 2px var(--s-3);
    margin: 0;
  }
  dt {
    color: var(--text-2);
  }
  dd {
    margin: 0;
    overflow-wrap: anywhere;
  }
  .note-text {
    font-family: var(--font-sans);
    color: var(--text-2);
  }
  .bad {
    color: var(--bad);
  }
  @container (max-width: 640px) {
    dl {
      grid-template-columns: minmax(0, 1fr);
    }
    dd {
      margin-bottom: var(--s-1);
    }
  }
</style>
