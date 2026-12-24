<script lang="ts">
  import { api } from '../lib/api';
  import { brewery } from '../lib/store.svelte';
  import { focusWhenRemoved, pageHeading } from '../lib/focus';
  import { isActive, isCancelling } from '../lib/format';
  import type { JobSummary } from '../lib/types';
  import Confirm from './Confirm.svelte';

  // next: focus target when the job ends while this control has focus.
  let { job, small = true, next = pageHeading }: { job: JobSummary; small?: boolean; next?: () => HTMLElement | null | undefined } = $props();
  const uid = $props.id();

  async function cancel() {
    await api.cancelJob(job.id);
    await brewery.refresh();
  }
</script>

{#if isCancelling(job)}
  <span class="xs muted" id="{uid}-wait" tabindex="-1" {@attach focusWhenRemoved(next)}>Waiting for the job to stop.</span>
{:else if isActive(job.state)}
  <Confirm {small} trigger="Cancel" triggerLabel="Cancel job {job.id}" name="Confirm cancellation" keep="Keep job"
    confirm="Confirm cancel" busyLabel="Cancelling…" action={cancel}
    next={() => document.getElementById(`${uid}-wait`) ?? next()}>The job stops. Its partial output is not used.</Confirm>
{/if}
