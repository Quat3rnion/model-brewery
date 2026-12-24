<script lang="ts">
  // Reads the remaining tensor-list pages after one click. The worker still gets
  // one job for each page, and each page starts after the previous one ends.
  import { untrack } from 'svelte';
  import { focusAfterRemoval } from '../lib/focus';
  import { INVENTORY_PAGE, type InventoryWalk } from '../lib/weightmap';

  let { walk, busy, error, onread, running = $bindable(false) }: {
    walk: InventoryWalk | null;
    busy: boolean;
    error: string | null | undefined;
    onread: (event: MouseEvent) => void;
    running?: boolean;
  } = $props();

  const total = $derived(walk?.pages[0]?.total ?? 0);
  const read = $derived(walk?.pages.reduce((n, page) => n + page.tensors.length, 0) ?? 0);
  const pages = $derived(Math.ceil(total / INVENTORY_PAGE));
  const left = $derived(pages - (walk?.pages.length ?? 0));
  const complete = $derived(!!walk?.pages.length && !walk.need && !walk.job);
  let note = $state('');
  let button: HTMLButtonElement | undefined = $state();
  let status: HTMLElement | undefined = $state();

  function toggle(event: MouseEvent) {
    // The second click of a double-click must not stop the read that it started.
    if (event.detail > 1) return;
    note = '';
    if (running) {
      running = false;
      note = `Stopped. ${read.toLocaleString()} of ${total.toLocaleString()} tensors are here.`;
    } else running = true;
  }
  $effect.pre(() => {
    if (!running) return;
    if (complete || error) {
      note = complete ? `All ${total.toLocaleString()} tensors were read.` : `Reading stopped after an error. ${read.toLocaleString()} of ${total.toLocaleString()} tensors are here.`;
      if (untrack(() => button === document.activeElement)) void focusAfterRemoval(() => {}, () => status);
      running = false;
    }
  });
  $effect(() => {
    if (!running || error || !walk?.need || walk.job || busy) return;
    untrack(() => onread(new MouseEvent('click')));
  });
</script>

{#if (walk?.need && !walk.error && left > 1) || running || note}
  <div class="row">
    {#if (walk?.need && !walk.error && left > 1) || running}
      <button bind:this={button} type="button" class="btn small" onclick={toggle}>{running ? 'Stop after this page' : `Read all remaining pages (${left} jobs)`}</button>
    {/if}
    <span bind:this={status} class="xs muted num" role="status" tabindex="-1">{running ? `Reading page ${Math.min(pages, (walk?.pages.length ?? 0) + 1)} of ${pages}. This stops if you leave the page.` : note}</span>
  </div>
{/if}
