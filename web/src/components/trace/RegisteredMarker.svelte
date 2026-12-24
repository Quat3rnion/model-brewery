<script lang="ts">
  import { markerRows } from '../../lib/scratch';
  import { percent } from '../../lib/abliteration';

  let { report }: { report: unknown } = $props();
  const marker = $derived(markerRows(report));
</script>

{#if marker}
  <div class="marker">
    <h4>Registered marker check: {marker.name}, {marker.partition}</h4>
    <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users must be able to scroll this table.) -->
    <div class="table-wrap" tabindex="0" role="region" aria-label="Registered marker rates">
      <table class="data num stackable">
        <caption class="sr-only">Share of replies that match a counted marker class, parent and child</caption>
        <thead><tr><th scope="col">Prompts</th><th scope="col">Parent rate</th><th scope="col">Child rate</th><th scope="col">Replies</th><th scope="col">Classes, parent → child</th></tr></thead>
        <tbody>
          {#each marker.rows as row (row.side)}
            <tr>
              <th scope="row">{row.side}</th>
              <td data-label="Parent rate">{percent(row.parent)}</td>
              <td data-label="Child rate">{percent(row.child)}</td>
              <td data-label="Replies">{row.prompts}</td>
              <td data-label="Classes" class="break">{row.classes || 'None'}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  </div>
{:else}
  <p class="note warn small">The registered marker report has an unknown shape. Read the check bundle through the API.</p>
{/if}

<style>
  .marker {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
    min-width: 0;
  }
  h4 {
    font-size: var(--fs-sm);
    font-weight: 600;
    overflow-wrap: anywhere;
  }
  th[scope='row'] {
    font-weight: 500;
    text-align: left;
  }
</style>
