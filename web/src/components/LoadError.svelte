<script lang="ts">
  // A failed read with its Retry action.
  let { text, retry }: { text: string; retry: () => void } = $props();
</script>

<div class="note bad" role="alert">
  <p class="break">{text}</p>
  <button type="button" class="btn small" onclick={retry}>Retry</button>
</div>

<style>
  .note {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--s-2) var(--s-3);
  }
  p {
    min-width: 0;
  }
</style>
