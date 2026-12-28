<script lang="ts">
  // One switch or number: the requested value beside the value that the worker verified.
  import { tick } from 'svelte';
  import type { WorkerLane } from '../../lib/contract.gen';
  import { convert, editValue, isCurrent, rangeText, savedValue, showValue, toQuantity, tooOld, verifiedText, type Edit, type Setting } from '../../lib/worker-settings';
  import Badge from '../Badge.svelte';
  import FieldError from '../FieldError.svelte';

  let { lane, setting: s, edit, dirty, refused, attempted, disabled, set, settle }: {
    lane: WorkerLane; setting: Setting; edit: Edit | undefined; dirty: boolean;
    /** The reason of the controller, for exactly this draft. */
    refused?: string; attempted: boolean; disabled: boolean;
    set: (edit: Edit) => void;
    /** The person ended the change of this field. */
    settle: () => void;
  } = $props();
  const uid = $props.id();
  let touched = $state(false);
  let picked = $state<string>();
  let input = $state<HTMLInputElement>();
  let select = $state<HTMLSelectElement>();
  let area = $state<HTMLTextAreaElement>();
  const saved = $derived(savedValue(lane.requested, s.name) as number | boolean | string | string[] | undefined);
  const lines = $derived(Array.isArray(edit) ? edit : edit === null ? [] : Array.isArray(saved) ? saved : []);
  const seen = $derived(lane.verified?.effective.values[s.name]);
  const old = $derived(tooOld(lane));
  const base = $derived(typeof saved === 'number' && edit !== null ? saved : typeof seen?.value === 'number' ? seen.value : undefined);
  const typed = $derived(edit && typeof edit === 'object' && 'text' in edit ? edit : undefined);
  const unit = $derived(typed?.unit ?? picked ?? (base === undefined ? s.unit : toQuantity(s, base).unit) ?? '');
  const inUnit = (n: number) => s.units ? convert(n, unit).text : String(n);
  const text = $derived(typed ? typed.text : edit === null || typeof saved !== 'number' ? '' : inUnit(saved));
  const fallback = $derived(seen?.source === 'baseline' && typeof seen.value === 'number' ? `Default: ${inUnit(seen.value)}` : 'Default');
  const on = $derived(typeof edit === 'boolean' ? edit : (edit === null ? undefined : saved) ?? (seen?.source === 'baseline' || edit === undefined ? seen?.value : undefined));
  const error = $derived(refused ?? (touched || attempted ? edit !== undefined && editValue(lane, s.name, edit).error || undefined : undefined));
  const asks = $derived(edit === undefined ? saved !== undefined : edit !== null && (typed ? !!typed.text.trim() : true));

  function pick(next: string) {
    // A typed number keeps its digits. A saved number keeps its amount.
    if (typed?.text.trim() && dirty) set({ text: typed.text, unit: next });
    picked = next;
    settle();
  }
  async function reset() {
    set(null);
    settle();
    await tick();
    (input ?? select ?? area)?.focus();
  }
</script>

<div class="setting" role="group" aria-labelledby="{uid}-name">
  <div class="about">
    <label id="{uid}-name" for={uid}>{s.label}</label>
    <p class="xs muted" id="{uid}-help">{s.help}</p>
  </div>
  <div class="ask">
    {#if s.kind === 'paths'}
      <textarea bind:this={area} id={uid} class="input mono" rows="3" value={lines.join('\n')} placeholder={typeof seen?.value === 'string' && seen.source === 'baseline' ? seen.value.split(':').join('\n') : 'Default'} spellcheck="false" autocomplete="off"
        disabled={disabled || old} aria-invalid={error ? 'true' : undefined} aria-describedby="{error ? `${uid}-error ` : ''}{uid}-help {uid}-seen"
        oninput={(e) => set(e.currentTarget.value.split('\n'))} onchange={settle} onblur={() => touched = true}></textarea>
      <FieldError id="{uid}-error" {error} />
    {:else if s.kind === 'choice'}
      <select bind:this={select} id={uid} class="input" value={typeof edit === 'string' ? edit : edit === null ? '' : typeof saved === 'string' ? saved : ''}
        disabled={disabled || old} aria-describedby="{uid}-help {uid}-seen"
        onchange={(e) => { set(e.currentTarget.value || null); settle(); }}>
        <option value="">Automatic</option>
        {#each s.choices ?? [] as c (c.value)}<option value={c.value}>{c.label}</option>{/each}
      </select>
    {:else if s.kind === 'switch'}
      <span class="switch small">
        <input bind:this={input} id={uid} type="checkbox" checked={on === true} indeterminate={on === undefined || on === null} disabled={disabled || old} aria-describedby="{uid}-help {uid}-seen"
          onchange={(e) => { set(e.currentTarget.checked); settle(); }} />
        <span aria-hidden="true">{on === undefined || on === null ? 'The worker’s default' : on ? 'On' : 'Off'}</span>
      </span>
    {:else}
      <div class="quantity">
        <input bind:this={input} id={uid} class="input num" value={text} placeholder={fallback} inputmode={s.units ? 'decimal' : 'numeric'} autocomplete="off"
          disabled={disabled || old} aria-invalid={error ? 'true' : undefined} aria-describedby="{error ? `${uid}-error ` : ''}{uid}-range {uid}-help {uid}-seen"
          oninput={(e) => set({ text: e.currentTarget.value, unit })} onchange={settle} onblur={() => touched = true} />
        {#if s.units}
          <select class="input" aria-label="Unit" value={unit} disabled={disabled || old} onchange={(e) => pick(e.currentTarget.value)}>
            {#each s.units as u (u)}<option value={u}>{u}</option>{/each}
          </select>
        {/if}
      </div>
      <FieldError id="{uid}-error" {error} />
      <span class="xs muted" id="{uid}-range">{rangeText(lane, s)}</span>
    {/if}
    {#if s.kind === 'switch'}<FieldError id="{uid}-error" {error} />{/if}
    {#if asks && !old}<button type="button" class="btn small" {disabled} onclick={reset}>Use the worker’s default</button>{/if}
  </div>
  <div class="seen small" id="{uid}-seen">
    {#if old}<span class="muted">Not available. Update the worker.</span>
    {:else if !lane.verified}<span class="muted">Not checked yet</span>
    {:else}
      <span class="xs muted">{isCurrent(lane) ? 'Worker uses' : 'At the last check'}</span>
      <span class="num break">{verifiedText(s, seen, saved)}</span>
    {/if}
    {#if dirty}
      <span class="unsaved"><Badge tone="warn" label="Unsaved" /><span class="xs muted">Saved: {saved === undefined ? 'the worker’s default' : showValue(s, saved)}</span></span>
    {/if}
  </div>
</div>

<style>
  .setting {
    display: grid;
    grid-template-columns: minmax(0, 5fr) minmax(0, 4fr) minmax(0, 4fr);
    gap: var(--s-2) var(--s-4);
    align-items: start;
    padding-block: var(--s-3);
    border-top: 1px solid var(--line-soft);
  }
  label {
    font-weight: 600;
    font-size: var(--fs-sm);
  }
  .ask {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: var(--s-2);
    min-width: 0;
  }
  textarea {
    width: 100%;
    resize: vertical;
  }
  .quantity {
    display: flex;
    gap: var(--s-1);
    width: 100%;
    max-width: 18rem;
  }
  .quantity select {
    width: auto;
    flex: none;
  }
  .switch {
    display: inline-flex;
    align-items: center;
    gap: var(--s-2);
    min-height: 24px;
  }
  .seen {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
  }
  .unsaved {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s-1) var(--s-2);
    margin-top: var(--s-1);
  }
  @container (max-width: 640px) {
    .setting {
      grid-template-columns: minmax(0, 1fr);
    }
  }
</style>
