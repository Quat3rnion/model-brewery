<script lang="ts">
  // Change a range of layers in one step. Used by the layer recipe and the GGUF profile editor.
  import type { Snippet } from 'svelte';
  import { layerRange } from '../lib/layer-range';
  import FieldError from './FieldError.svelte';

  let { layers, types, filter, summary, onapply }: {
    layers: number[];
    /** <option> elements for the types. */
    types: Snippet;
    /** Another field that narrows the change. */
    filter?: Snippet;
    /** What the change does to these layers. `type` is empty before a choice. */
    summary: (layers: number[], type: string) => string;
    /** `type` is null to clear the overrides. */
    onapply: (layers: number[], type: string | null) => void;
  } = $props();
  const uid = $props.id();
  let from = $state<number | null>();
  let to = $state<number | null>();
  let type = $state('');
  let touched = $state<{ from?: boolean; to?: boolean }>({});
  const range = $derived(layerRange(layers, from, to));
  const inRange = (n: number | null | undefined) => n != null && !layerRange(layers, n, n).problem;
  const shown = $derived((touched.from && !inRange(from)) || (touched.to && !inRange(to)) ? range.problem : '');
</script>

<fieldset class="tool">
  <legend>Layer range</legend>
  <div class="field">
    <label for="{uid}-from">From layer</label>
    <input id="{uid}-from" class="input num" type="number" min={layers[0]} max={layers.at(-1)} step="1" bind:value={from} onblur={() => (touched.from = true)}
      aria-invalid={touched.from && !inRange(from) ? 'true' : undefined} aria-describedby="{uid}-note" />
  </div>
  <div class="field">
    <label for="{uid}-to">To layer</label>
    <input id="{uid}-to" class="input num" type="number" min={layers[0]} max={layers.at(-1)} step="1" bind:value={to} onblur={() => (touched.to = true)}
      aria-invalid={touched.to && !inRange(to) ? 'true' : undefined} aria-describedby="{uid}-note" />
  </div>
  {@render filter?.()}
  <div class="field">
    <label for="{uid}-type">Type</label>
    <select id="{uid}-type" class="input" bind:value={type}><option value="" disabled>Choose a type</option>{@render types()}</select>
  </div>
  <button type="button" class="btn" disabled={!!range.problem || !type} aria-describedby="{uid}-note" onclick={() => onapply(range.layers, type)}>Set type</button>
  <button type="button" class="btn ghost" disabled={!!range.problem} aria-describedby="{uid}-note" onclick={() => onapply(range.layers, null)}>Clear overrides</button>
  <div class="effect" role="status" id="{uid}-note">
    {#if shown}<FieldError id="{uid}-error" error={shown} />
    {:else}<span class="xs muted">{range.problem || summary(range.layers, type)}</span>{/if}
  </div>
</fieldset>

<style>
  .tool {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-2) var(--s-3);
    align-items: flex-end;
    border: 1px solid var(--line-soft);
    border-radius: var(--r-tile);
    padding: var(--s-2) var(--s-3) var(--s-3);
    margin: 0;
    min-width: 0;
  }
  legend {
    padding: 0 4px;
    font-weight: 600;
    font-size: var(--fs-sm);
  }
  .num {
    width: 7em;
  }
  .effect {
    flex: 1 1 100%;
    min-height: 1.2em;
  }
</style>
