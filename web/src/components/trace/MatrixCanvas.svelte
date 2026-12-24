<script lang="ts">
  // Heat map of a large matrix: one canvas with a keyboard cursor. The line
  // under it reads the cell at the cursor.
  import { divergent } from '../../lib/weightmap';
  import type { Matrix } from '../../lib/weightspace';

  type Cell = { r: number; c: number };
  let { matrix, label, scheme, describe, selected, focus = $bindable(), onpick }: {
    matrix: Matrix; label: string; scheme: 'light' | 'dark'; describe: (r: number, c: number) => string;
    selected: Cell | null; focus: Cell | null; onpick: (r: number, c: number) => void;
  } = $props();

  const uid = $props.id();
  const LEVELS = 256;
  const nr = $derived(matrix.rows.length);
  const nc = $derived(matrix.cols.length);
  /** Pixels for each cell. The canvas stays below browser size limits. */
  const size = $derived(Math.max(1, Math.min(12, Math.floor(Math.min(1152 / nc, 2048 / nr)) || (nr * nc > 1 << 20 ? 1 : 2))));
  let canvas: HTMLCanvasElement | undefined = $state();

  $effect(() => {
    const context = canvas?.getContext('2d');
    if (!canvas || !context) return;
    // One pixel per cell first, then one scaled copy: no draw call for each cell.
    const palette = document.createElement('canvas');
    palette.width = LEVELS;
    palette.height = 1;
    const p = palette.getContext('2d')!;
    for (let i = 0; i < LEVELS; i++) {
      p.fillStyle = divergent((i / (LEVELS - 1)) * matrix.max, matrix.max, scheme);
      p.fillRect(i, 0, 1, 1);
    }
    const colors = p.getImageData(0, 0, LEVELS, 1).data;
    const cells = document.createElement('canvas');
    cells.width = nc;
    cells.height = nr;
    const cx = cells.getContext('2d')!;
    const image = cx.createImageData(nc, nr);
    for (let r = 0; r < nr; r++) for (let c = 0; c < nc; c++) {
      const v = matrix.values[r]?.[c];
      if (v === null || v === undefined) continue; // transparent: not captured
      const level = matrix.max > 0 ? Math.round(Math.max(0, Math.min(1, v / matrix.max)) * (LEVELS - 1)) : 0;
      image.data.set(colors.subarray(level * 4, level * 4 + 4), (r * nc + c) * 4);
    }
    cx.putImageData(image, 0, 0);
    canvas.width = nc * size;
    canvas.height = nr * size;
    context.imageSmoothingEnabled = false;
    context.drawImage(cells, 0, 0, nc * size, nr * size);
  });

  let wrap: HTMLDivElement | undefined = $state();
  function show(cell: Cell) {
    if (!wrap) return;
    const x = cell.c * size, y = cell.r * size, margin = 24;
    if (x < wrap.scrollLeft + margin) wrap.scrollLeft = x - margin;
    else if (x > wrap.scrollLeft + wrap.clientWidth - margin) wrap.scrollLeft = x - wrap.clientWidth + margin;
    if (y < wrap.scrollTop + margin) wrap.scrollTop = y - margin;
    else if (y > wrap.scrollTop + wrap.clientHeight - margin) wrap.scrollTop = y - wrap.clientHeight + margin;
  }
  function move(r: number, c: number) {
    focus = { r: Math.max(0, Math.min(nr - 1, r)), c: Math.max(0, Math.min(nc - 1, c)) };
    show(focus);
  }
  function key(e: KeyboardEvent) {
    const cur = focus ?? { r: 0, c: 0 };
    const jump = 16;
    const next: Record<string, [number, number]> = {
      ArrowUp: [cur.r - 1, cur.c], ArrowDown: [cur.r + 1, cur.c], ArrowLeft: [cur.r, cur.c - 1], ArrowRight: [cur.r, cur.c + 1],
      PageUp: [cur.r - jump, cur.c], PageDown: [cur.r + jump, cur.c], Home: [cur.r, 0], End: [cur.r, nc - 1],
    };
    if (e.key in next) move(...next[e.key]);
    else if (e.key === 'Enter' || e.key === ' ') onpick(cur.r, cur.c);
    else return;
    e.preventDefault();
  }
  function point(e: PointerEvent) {
    if (e.button !== 0 || !canvas) return;
    const box = canvas.getBoundingClientRect();
    move(Math.floor((e.clientY - box.top) / size), Math.floor((e.clientX - box.left) / size));
    if (focus) onpick(focus.r, focus.c);
  }
  const box = (cell: Cell) => `left:${cell.c * size}px;top:${cell.r * size}px;width:${size}px;height:${size}px`;
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions (An application region: arrow keys move the cursor, and the line below reads the cell.) -->
<div class="wrap" bind:this={wrap} role="application" tabindex="0" aria-label="{label}. {nr} by {nc} cells. Use the arrow keys to move and Enter to select." aria-describedby="{uid}-cell"
  onkeydown={key} onfocus={() => { focus ??= selected ?? { r: 0, c: 0 }; }}>
  <div class="map" style:width="{nc * size}px" style:height="{nr * size}px">
    <canvas bind:this={canvas} aria-hidden="true" onpointerdown={point}></canvas>
    {#if selected}<span class="mark sel" style={box(selected)} aria-hidden="true"></span>{/if}
    {#if focus}<span class="mark foc" style={box(focus)} aria-hidden="true"></span>{/if}
  </div>
</div>
<p class="xs num readout" id="{uid}-cell" aria-live="polite">{focus ? describe(focus.r, focus.c) : 'Select the map to read a cell.'}</p>

<style>
  .wrap {
    width: fit-content;
    overflow: auto;
    max-width: 100%;
    max-height: 480px;
    border: 1px solid var(--line-soft);
    border-radius: var(--r-tile);
  }
  .wrap:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .map {
    position: relative;
  }
  canvas {
    display: block;
    cursor: pointer;
  }
  .mark {
    position: absolute;
    pointer-events: none;
  }
  /* Outside the cell: a cell can be one pixel wide. */
  .sel {
    box-shadow: 0 0 0 2px var(--accent);
  }
  .foc {
    box-shadow: 0 0 0 2px var(--focus), 0 0 0 3px var(--bg);
  }
  .readout {
    min-height: 1.45em;
  }
</style>
