<script lang="ts">
  // Parent and child values of one check bundle, with the operator limits that
  // judge them. A value without a limit gets no verdict.
  import { limitText, metricLabel, metricRows, sampleReplies, signedValue } from '../../lib/scratch';
  import { fmt, type CheckBundle } from '../../lib/weightspace';
  import Badge from '../Badge.svelte';

  let { bundle }: { bundle: CheckBundle } = $props();
  const uid = $props.id();
  const rows = $derived(metricRows(bundle));
  const main = $derived(rows.filter((r) => r.main));
  const rest = $derived(rows.filter((r) => !r.main));
  const replies = $derived(sampleReplies(bundle));
</script>

{#snippet table(list: typeof rows, caption: string)}
  <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users must be able to scroll this table.) -->
  <div class="table-wrap" tabindex="0" role="region" aria-label={caption}>
    <table class="data num stackable">
      <caption class="sr-only">{caption}</caption>
      <thead><tr><th scope="col">Metric</th><th scope="col">Parent</th><th scope="col">Child</th><th scope="col">Change</th><th scope="col">Your limit</th></tr></thead>
      <tbody>
        {#each list as m (m.name)}
          <tr>
            <th scope="row" title={m.name}>{metricLabel(m.name)}</th>
            <td data-label="Parent" title={String(m.parent)}>{fmt(m.parent)}</td>
            <td data-label="Child" title={String(m.child)}>{fmt(m.child)}</td>
            <td data-label="Change" title={String(m.change)}>{signedValue(m.change)} <span class="xs muted meaning">{m.meaning}</span></td>
            <td data-label="Your limit">
              {#if m.limits.length}
                <span class="limit"><Badge tone={m.broken ? 'bad' : 'ok'} label={m.broken ? 'Broken' : 'Holds'} /> <span class="xs">{m.limits.map(limitText).join('; ')}</span></span>
              {:else}<span class="muted">None</span>{/if}
            </td>
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
{/snippet}

{#if rows.length}
  <div class="metrics">
    <h4 id="{uid}-h">Measured values, before and after</h4>
    {@render table(main, 'Measured values, parent and child')}
    {#if rest.length}
      <details class="disclosure">
        <summary><span class="small">{rest.length} more measured values</span></summary>
        {@render table(rest, 'More measured values, parent and child')}
      </details>
    {/if}
    {#if replies}
      <div class="replies" role="group" aria-label="Sample replies to one prompt">
        <div><h5>Parent reply</h5><p class="reply">{replies.parent}</p></div>
        <div><h5>Child reply</h5><p class="reply">{replies.child}</p></div>
      </div>
    {/if}
  </div>
{:else}
  <p class="small muted">No measured values. Load and behavior checks need a private GGUF file of the parent and the child.</p>
{/if}

<style>
  .metrics {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
    min-width: 0;
  }
  h4,
  h5 {
    font-size: var(--fs-sm);
    font-weight: 600;
  }
  h5 {
    margin: 0;
    color: var(--text-2);
  }
  th[scope='row'] {
    font-weight: 500;
    text-align: left;
  }
  .meaning {
    display: block;
    white-space: normal;
  }
  .limit {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px 8px;
  }
  .replies {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(220px, 100%), 1fr));
    gap: var(--s-2) var(--s-4);
  }
  .reply {
    max-height: 8em;
    overflow: auto;
    margin-top: var(--s-1);
    padding: var(--s-2);
    border-radius: var(--r-sm);
    background: var(--surface-2);
    font-size: var(--fs-sm);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
</style>
