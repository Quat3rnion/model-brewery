<script lang="ts">
  import type { JobSummary } from '../../lib/types';
  import { weightFix } from '../../lib/worker-settings';
  let { job }: { job: JobSummary | null | undefined } = $props();
  const fix = $derived(job ? weightFix(job) : null);
</script>

{#if fix}<p class="small">{fix.text} <a href={fix.href}>{fix.label}</a></p>{/if}
