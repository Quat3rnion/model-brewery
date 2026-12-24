<script lang="ts">
  // Scratch revisions under each source. A chain of single children stays on
  // one level. Only a revision with two or more children starts a new level,
  // so a long edit session stays readable in a narrow panel.
  import { tick } from 'svelte';
  import { keyed } from '../../lib/keyed.svelte';
  import { methodLabel } from '../../lib/scratch';
  import { checkRows, lineageRuns, scratchState, type LineageNode, type LineageRun } from '../../lib/weightspace';
  import Badge from '../Badge.svelte';

  let { forest, selectedId, fresh, sourceName, onpick }: {
    forest: { source: string; nodes: LineageNode[] }[];
    selectedId: string | null;
    /** Revisions that appeared after the page loaded. */
    fresh: ReadonlySet<string>;
    sourceName: (id: string) => string;
    onpick: (event: MouseEvent, isSelected: boolean) => void;
  } = $props();

  /** Deeper forks do not get more indent. */
  const MAX_INDENT = 5;
  const trees = $derived(forest.map((tree) => ({
    source: tree.source,
    name: tree.nodes.every((n) => n.rev.provenance.compiled_program) ? 'Compiled programs' : sourceName(tree.source),
    runs: lineageRuns(tree.nodes),
  })));
  const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;

  let box: HTMLElement | undefined = $state();
  keyed(() => `${selectedId ?? ''}\u0000${forest.length > 0}`, () => {
    void tick().then(() => {
      const node = box?.querySelector<HTMLElement>('[aria-current="true"]');
      if (!box || !node) return;
      // Scroll the box only. scrollIntoView would also move the page.
      const outer = box.getBoundingClientRect(), inner = node.getBoundingClientRect();
      if (inner.top < outer.top || inner.bottom > outer.bottom) box.scrollTop += inner.top - outer.top - (outer.height - inner.height) / 2;
    });
  });
</script>

{#snippet item(n: LineageNode, from: string | null)}
  {@const st = scratchState(n.rev)}
  {@const checks = checkRows(n.rev.check_bundle, n.rev.kind === 'scratch_hgn')}
  {@const current = n.rev.id === selectedId}
  <a class="node" href="#/edits?rev={encodeURIComponent(n.rev.id)}" aria-current={current ? 'true' : undefined} onclick={(event) => onpick(event, current)}>
    <span class="line1">
      <span class="mono">{n.rev.id.slice(0, 8)}</span>
      <Badge tone={st.tone} label={st.label} />
      {#if fresh.has(n.rev.id)}<span class="new xs">New</span>{/if}
    </span>
    <span class="xs muted">
      {#if from}Child of <span class="mono">{from.slice(0, 8)}</span>.{/if}
      {#if n.rev.provenance.compiled_program}
        {n.rev.provenance.compiled_program.program}
      {:else if n.rev.provenance.method === 'copy'}
        Copy of the parent
      {:else if n.rev.provenance.method === 'direct'}
        {plural(n.rev.provenance.operations.length, 'edit')}, {plural(n.rev.delta.changed_tensors, 'tensor')}
      {:else}
        {methodLabel(n.rev.provenance.method)}, {plural(n.rev.delta.changed_tensors, 'tensor')}
      {/if}
      · {checks.length ? checks.map((c) => `${c.name} ${c.label.toLowerCase()}`).join(', ') : 'No checks'}
    </span>
  </a>
{/snippet}

{#snippet run(r: LineageRun, level: number, from: string | null)}
  <ol class="run" class:joined={r.nodes.length > 1 || r.branches.length > 0}>
    {#each r.nodes as n, i (n.rev.id)}
      <li>
        {@render item(n, i === 0 ? from : null)}
        {#if i === r.nodes.length - 1 && r.branches.length}
          <ul class="branches" class:indent={level < MAX_INDENT} aria-label="Children of {n.rev.id.slice(0, 8)}">
            {#each r.branches as b (b.nodes[0].rev.id)}<li>{@render run(b, level + 1, n.rev.id)}</li>{/each}
          </ul>
        {/if}
      </li>
    {/each}
  </ol>
{/snippet}

<div class="box" bind:this={box}>
  {#each trees as tree (tree.source)}
    <nav aria-label="Revisions of {tree.name}">
      <p class="src small"><span class="muted xs">Source</span> <span class="break">{tree.name}</span></p>
      <ul class="roots">
        {#each tree.runs as r (r.nodes[0].rev.id)}<li>{@render run(r, 0, null)}</li>{/each}
      </ul>
    </nav>
  {/each}
</div>

<style>
  .box {
    display: flex;
    flex-direction: column;
    gap: var(--s-3);
    max-height: 640px;
    overflow: auto;
    /* Room for the focus ring of the first and last node. */
    padding: 4px;
    margin: -4px;
  }
  .src {
    margin-bottom: var(--s-1);
  }
  ol,
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  .roots,
  .branches {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
  }
  /* One line joins the revisions of a chain. Two chains have two lines. */
  .run.joined {
    padding-left: 5px;
    border-left: 1px solid var(--line-strong);
  }
  .branches {
    margin-top: var(--s-1);
  }
  .branches.indent {
    padding-left: var(--s-3);
  }
  .node {
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding: 6px 8px;
    margin: 2px 0;
    border-radius: var(--r-md);
    border: 1px solid transparent;
    color: var(--text);
    text-decoration: none;
    overflow-wrap: anywhere;
  }
  .node:hover {
    background: var(--accent-soft);
  }
  .node:hover :global(.badge.muted) {
    color: var(--text-2);
  }
  /* Border and bar only: status badges keep their contrast on the plain surface. */
  .node[aria-current='true'] {
    border-color: var(--accent);
    box-shadow: inset 3px 0 0 var(--accent);
  }
  .line1 {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }
  .new {
    color: var(--info);
    font-weight: 600;
  }
</style>
