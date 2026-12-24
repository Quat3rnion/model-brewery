<script lang="ts">
  import type { Snippet } from 'svelte';
  import { blockerText, groupReasons } from '../lib/blockers';
  import { brewery } from '../lib/store.svelte';
  import type { EligibilityEntry, Workflow } from '../lib/types';

  let { workflow, decision, children }: { workflow: Workflow; decision?: EligibilityEntry; children: Snippet } = $props();
  const entry = $derived(decision ?? brewery.state?.eligibility?.global[workflow]);
  const groups = $derived(groupReasons(entry?.reasons ?? [], brewery.state?.hosts ?? []));
  const id = $props.id();
</script>

{#snippet reasons(list: typeof groups)}
  <ul>
    {#each list as group (group.text)}
      <li>
        {#if group.hosts.length > 1}
          {blockerText(group)}
          <ul class="hosts" aria-label="Hosts with this reason">
            {#each group.hosts as host (host.id)}
              <li><a href={host.reason.fix_anchor} aria-label="{host.name}: {blockerText(host.reason)}">{host.name}</a></li>
            {/each}
          </ul>
        {:else}<a href={group.first.fix_anchor}>{blockerText(group.first)}</a>{/if}
      </li>
    {/each}
  </ul>
{/snippet}

{#if entry?.eligible === false}
  {@const open = groups.filter((group) => !group.unsupported)}
  {@const closed = groups.filter((group) => group.unsupported)}
  <section class="note warn stack" aria-labelledby={id}>
    <h3 id={id}>Setup required</h3>
    <p>No host can run this workflow.</p>
    {#if open.length}{@render reasons(open)}{/if}
    {#if closed.length}
      {#if open.length}
        <details>
          <summary>Hosts that cannot do this work ({closed.reduce((n, group) => n + Math.max(1, group.hosts.length), 0)})</summary>
          {@render reasons(closed)}
        </details>
      {:else}{@render reasons(closed)}{/if}
    {/if}
  </section>
{:else}
  {@render children()}
{/if}

<style>
  section { margin: var(--s-4); }
  ul { margin: 0; padding-inline-start: var(--s-5); }
  .hosts { display: flex; flex-wrap: wrap; gap: 0 var(--s-4); padding: 0; list-style: none; }
  li a { display: inline-block; min-height: 24px; min-width: 24px; }
  summary { min-height: 24px; cursor: pointer; }
</style>
