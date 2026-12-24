<script lang="ts">
  // A disclosure for a record. The text goes into the page only while it is
  // open: a trace result can hold many megabytes.
  let { data, label, muted = false }: { data: unknown; label: string; muted?: boolean } = $props();
  let open = $state(false);
</script>

<details bind:open>
  <summary class="xs" class:muted>{label}</summary>
  <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users must be able to scroll a long record.) -->
  {#if open}<pre class="block" role="region" aria-label={label} tabindex="0">{JSON.stringify(data, null, 2)}</pre>{/if}
</details>

<style>
  summary {
    min-height: 24px;
    min-width: 24px;
  }
</style>
