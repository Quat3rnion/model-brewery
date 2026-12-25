<script lang="ts">
  // Read-only heat map of a matrix, such as layer x token activation norms or
  // query x key attention. One focusable grid with aria-activedescendant:
  // arrows move, Home/End go to the row ends, Enter selects the cell. A
  // table with the same values is the text alternative. A matrix above
  // CELL_LIMIT is drawn on a canvas, and its table is shown in pages.
  import { theme } from '../../lib/theme.svelte';
  import { divergent, legend } from '../../lib/weightmap';
  import MatrixCanvas from './MatrixCanvas.svelte';
  import { CELL_LIMIT, fmt, type Matrix } from '../../lib/weightspace';

  let {
    matrix,
    label,
    rowName,
    colName,
    colLabel = (c: number) => String(c),
    selected = null,
    onselect,
  }: {
    matrix: Matrix;
    label: string;
    rowName: string;
    colName: string;
    colLabel?: (c: number) => string;
    selected?: { r: number; c: number } | null;
    onselect?: (cell: { r: number; c: number; row: number; col: number; value: number | null }) => void;
  } = $props();

  const uid = $props.id();
  const scheme = $derived(theme.resolved === 'light' ? 'light' : 'dark');
  let focus = $state<{ r: number; c: number } | null>(null);
  let gridEl: HTMLDivElement | undefined = $state();
  const nr = $derived(matrix.rows.length);
  const nc = $derived(matrix.cols.length);
  const large = $derived(nr * nc > CELL_LIMIT);
  // The values table exists only while it is open.
  let open = $state(false);
  const PAGE = 64;
  let rowPage = $state(0);
  let colPage = $state(0);
  const pages = (n: number) => Math.max(1, Math.ceil(n / PAGE));
  const from = $derived({ r: Math.min(rowPage, pages(nr) - 1) * PAGE, c: Math.min(colPage, pages(nc) - 1) * PAGE });
  const shownRows = $derived(matrix.rows.slice(from.r, from.r + PAGE));
  const shownCols = $derived(matrix.cols.slice(from.c, from.c + PAGE));
  const cellId = (r: number, c: number) => `${uid}-${r}-${c}`;
  const value = (r: number, c: number) => matrix.values[r]?.[c] ?? null;
  const describe = (r: number, c: number) => {
    const v = value(r, c);
    return `${rowName} ${matrix.rows[r]}, ${colName} ${colLabel(matrix.cols[c])}: ${v === null ? 'not captured' : fmt(v)}`;
  };

  function move(r: number, c: number) {
    focus = { r: Math.max(0, Math.min(nr - 1, r)), c: Math.max(0, Math.min(nc - 1, c)) };
    document.getElementById(cellId(focus.r, focus.c))?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
  function pick(r: number, c: number) {
    move(r, c);
    onselect?.({ r, c, row: matrix.rows[r], col: matrix.cols[c], value: value(r, c) });
  }
  function key(e: KeyboardEvent) {
    const cur = focus ?? { r: 0, c: 0 };
    const d: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
    if (e.key in d) {
      e.preventDefault();
      move(cur.r + d[e.key][0], cur.c + d[e.key][1]);
    } else if (e.key === 'Home' || e.key === 'End') {
      e.preventDefault();
      move(cur.r, e.key === 'Home' ? 0 : nc - 1);
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      pick(cur.r, cur.c);
    }
  }
</script>

{#if nr && nc}
  <div class="heat">
    {#if large}
      <MatrixCanvas {matrix} {label} {scheme} {describe} selected={selected ?? null} bind:focus onpick={pick} />
    {:else}
    <div class="wrap">
      <div
        bind:this={gridEl}
        class="grid"
        role="grid"
        tabindex="0"
        aria-label="{label}. Use the arrow keys to move and Enter to select."
        aria-rowcount={nr}
        aria-colcount={nc}
        aria-activedescendant={focus ? cellId(focus.r, focus.c) : undefined}
        style:grid-template-columns="auto repeat({nc}, minmax(16px, 26px))"
        onkeydown={key}
        onfocus={() => {
          if (!focus) focus = selected ?? { r: 0, c: 0 };
        }}
      >
        <div class="corner" aria-hidden="true">{rowName} \ {colName}</div>
        {#each matrix.cols as col, c (c)}
          <div class="ch" aria-hidden="true">{#if nc <= 16 || c % 4 === 0}{col}{/if}</div>
        {/each}
        {#each matrix.rows as row, r (r)}
          <div class="rh" aria-hidden="true">{row}</div>
          <div role="row" class="row">
            {#each matrix.cols as _, c (c)}
              {@const v = value(r, c)}
              <div
                id={cellId(r, c)}
                role="gridcell"
                tabindex="-1"
                class="cell"
                class:none={v === null}
                class:foc={focus?.r === r && focus?.c === c}
                class:sel={selected?.r === r && selected?.c === c}
                aria-selected={selected?.r === r && selected?.c === c}
                aria-label={describe(r, c)}
                title={describe(r, c)}
                style:background={v === null ? undefined : divergent(v, matrix.max, scheme)}
                onmousedown={(e) => e.preventDefault()}
                onpointerdown={(e) => {
                  if (e.button !== 0) return;
                  gridEl?.focus({ preventScroll: true });
                  pick(r, c);
                }}
              ></div>
            {/each}
          </div>
        {/each}
      </div>
    </div>
    {/if}
    <div class="scale xs muted">
      <span>0</span><span class="bar" style:background={legend(scheme)} aria-hidden="true"></span><span class="num">{fmt(matrix.max)}</span>
      <span>{large ? 'Empty' : 'Hatched'}: not captured.</span>
    </div>
    <details class="disclosure" bind:open>
      <summary><span class="small">Values as a table</span></summary>
      {#if open}
      {#each [['Rows', nr, from.r, (p: number) => (rowPage = p)], ['Columns', nc, from.c, (p: number) => (colPage = p)]] as const as [axis, n, start, go] (axis)}
        {#if n > PAGE}
          <div class="row pager xs">
            <button type="button" class="btn small" aria-disabled={start === 0} aria-label="Previous {axis.toLowerCase()}" onclick={() => start === 0 || go(start / PAGE - 1)}>Previous</button>
            <span class="num">{axis} {start + 1}–{Math.min(n, start + PAGE)} of {n}</span>
            <button type="button" class="btn small" aria-disabled={start + PAGE >= n} aria-label="Next {axis.toLowerCase()}" onclick={() => start + PAGE >= n || go(start / PAGE + 1)}>Next</button>
          </div>
        {/if}
      {/each}
      <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users must be able to scroll this table.) -->
      <div class="table-wrap" tabindex="0" role="region" aria-label="Values: {label}">
        <table class="data num">
          <caption class="sr-only">{label}</caption>
          <thead><tr><th scope="col">{rowName}</th>{#each shownCols as col (col)}<th scope="col">{colName} {colLabel(col)}</th>{/each}</tr></thead>
          <tbody>
            {#each shownRows as row, r (r)}
              <tr><th scope="row">{row}</th>{#each shownCols as _, c (c)}<td>{fmt(value(from.r + r, from.c + c))}</td>{/each}</tr>
            {/each}
          </tbody>
        </table>
      </div>
      {/if}
    </details>
  </div>
{:else}
  <p class="empty">No values to show.</p>
{/if}

<style>
  .heat {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
    min-width: 0;
  }
  .wrap {
    overflow: auto;
    max-width: 100%;
    max-height: 480px;
    padding: 4px;
  }
  .grid {
    display: grid;
    width: max-content;
    gap: 1px;
    padding: 4px;
    border-radius: var(--r-tile);
    background: var(--line-soft);
  }
  .grid:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .row {
    display: contents;
  }
  .corner,
  .ch,
  .rh {
    background: var(--surface);
    color: var(--muted);
    font-size: 10px;
    font-variant-numeric: tabular-nums;
    line-height: 1;
    white-space: nowrap;
  }
  .corner {
    padding: 2px 6px 4px 2px;
  }
  .ch {
    padding: 2px 0 4px;
  }
  .rh {
    padding: 0 6px 0 2px;
    display: flex;
    align-items: center;
    justify-content: flex-end;
  }
  .cell {
    aspect-ratio: 1;
    cursor: pointer;
    position: relative;
  }
  .cell.none {
    background: repeating-linear-gradient(45deg, var(--surface), var(--surface) 3px, var(--line-soft) 3px, var(--line-soft) 6px);
  }
  .cell.sel {
    box-shadow: inset 0 0 0 2px var(--accent);
    z-index: 1;
  }
  .cell.foc {
    outline: 2px solid var(--focus);
    outline-offset: 1px;
    z-index: 2;
  }
  .grid:not(:focus-visible) .cell.foc:not(.sel) {
    outline: none;
  }
  .pager {
    margin-bottom: var(--s-2);
  }
  .scale {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }
  .bar {
    width: 120px;
    height: 8px;
    border-radius: var(--r-sm);
    /* Only the neutral-to-positive half applies to values of 0 and above. */
    background-size: 200% 100% !important;
    background-position: right !important;
  }
  table.data th[scope='row'] {
    color: var(--text-2);
    font-weight: 500;
  }
</style>
