<script lang="ts">
  // Scatter of the child share of the decoder norm, child / (parent + child)
  // (x, 0 to 1), against the decoder cosine (y). Shape and colour both show the
  // class. Large point sets draw on a HiDPI canvas with hover hit-testing and an
  // accessible summary table instead of mounting thousands of SVG nodes.
  import { onDestroy } from 'svelte';
  import { CLASSES, CLASS_INFO, type FeatureClass, type ScatterPoint } from '../../lib/crosscoder';
  import { theme } from '../../lib/theme.svelte';
  import { fmt } from '../../lib/weightspace';

  let { points, label, describedby }: { points: readonly ScatterPoint[]; label: string; describedby?: string } = $props();

  const CANVAS_THRESHOLD = 500;
  let width = $state(640);
  const height = $derived(width < 480 ? 240 : 300);
  const m = { top: 12, right: 12, bottom: 40, left: 44 };
  const iw = $derived(Math.max(10, width - m.left - m.right));
  const ih = $derived(height - m.top - m.bottom);
  const sx = (x: number) => m.left + x * iw;
  const sy = (y: number) => m.top + ((1 - y) / 2) * ih;
  const xTicks = [0, 0.25, 0.5, 0.75, 1];
  const yTicks = [-1, -0.5, 0, 0.5, 1];
  const COLOR_VAR: Record<FeatureClass, string> = {
    parent_unique: '--warn', child_unique: '--info', changed: '--bad', shared: '--ok', dead: '--muted',
  };
  const COLOR: Record<FeatureClass, string> = {
    parent_unique: 'var(--warn)', child_unique: 'var(--info)', changed: 'var(--bad)', shared: 'var(--ok)', dead: 'var(--muted)',
  };

  // Single pass to group points by class: shared first so rarer classes stay on top.
  const grouped = $derived.by(() => {
    const by = new Map<FeatureClass, ScatterPoint[]>();
    for (const c of CLASSES) by.set(c, []);
    for (const p of points) by.get(p.cls)?.push(p);
    const ordered: ScatterPoint[] = [];
    for (let i = CLASSES.length - 1; i >= 0; i--) ordered.push(...(by.get(CLASSES[i]) ?? []));
    const present = CLASSES.filter((c) => (by.get(c)?.length ?? 0) > 0);
    return { by, ordered, present };
  });
  const ordered = $derived(grouped.ordered);
  const present = $derived(grouped.present);
  const useCanvas = $derived(points.length > CANVAS_THRESHOLD);

  const classSummary = $derived.by(() => {
    if (!useCanvas) return [];
    return present.map((c) => {
      const list = grouped.by.get(c) ?? [];
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const p of list) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
      }
      return { cls: c, count: list.length, minX, maxX, minY, maxY };
    });
  });

  let canvasEl: HTMLCanvasElement | undefined = $state();
  let hovered = $state<ScatterPoint | null>(null);
  let hoverFrame = 0;
  let hoverPos: { x: number; y: number } | null = null;

  function drawMark(ctx: CanvasRenderingContext2D, cls: FeatureClass, x: number, y: number, r: number) {
    const shape = CLASS_INFO[cls].shape;
    ctx.beginPath();
    if (shape === 'circle') {
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else if (shape === 'square') {
      ctx.rect(x - r, y - r, 2 * r, 2 * r);
      ctx.fill();
      ctx.stroke();
    } else if (shape === 'triangle') {
      ctx.moveTo(x, y - r * 1.2);
      ctx.lineTo(x + r * 1.1, y + r * 0.8);
      ctx.lineTo(x - r * 1.1, y + r * 0.8);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else if (shape === 'diamond') {
      ctx.moveTo(x, y - r * 1.3);
      ctx.lineTo(x + r * 1.3, y);
      ctx.lineTo(x, y + r * 1.3);
      ctx.lineTo(x - r * 1.3, y);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else {
      ctx.moveTo(x - r, y - r);
      ctx.lineTo(x + r, y + r);
      ctx.moveTo(x + r, y - r);
      ctx.lineTo(x - r, y + r);
      ctx.stroke();
    }
  }

  $effect(() => {
    if (!useCanvas || !canvasEl) return;
    // Re-draw when theme, dimensions, points, or hovered point change.
    void theme.resolved;
    const ctx = canvasEl.getContext('2d');
    if (!ctx) return;
    const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
    canvasEl.width = Math.round(width * dpr);
    canvasEl.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const style = getComputedStyle(canvasEl);
    const css = (name: string, fallback: string) => style.getPropertyValue(name).trim() || fallback;
    const lineColor = css('--line', '#444');
    const strongLine = css('--line-strong', '#777');
    const textColor = css('--text-2', '#aaa');
    const focusColor = css('--focus', '#fff');
    const fontFamily = css('--font-sans', 'sans-serif');
    const palette: Record<FeatureClass, string> = {
      parent_unique: css(COLOR_VAR.parent_unique, '#e3b55a'),
      child_unique: css(COLOR_VAR.child_unique, '#62d8f5'),
      changed: css(COLOR_VAR.changed, '#e06c75'),
      shared: css(COLOR_VAR.shared, '#63c78a'),
      dead: css(COLOR_VAR.dead, '#8b93a3'),
    };

    // Grid & axes
    ctx.font = `12px ${fontFamily}`;
    ctx.lineWidth = 1;
    for (const t of yTicks) {
      const y = sy(t);
      ctx.strokeStyle = t === 0 ? strongLine : lineColor;
      ctx.beginPath();
      ctx.moveTo(m.left, y);
      ctx.lineTo(m.left + iw, y);
      ctx.stroke();
      ctx.fillStyle = textColor;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(t), m.left - 6, y);
    }
    for (const t of xTicks) {
      const x = sx(t);
      ctx.strokeStyle = t === 0.5 ? strongLine : lineColor;
      ctx.beginPath();
      ctx.moveTo(x, m.top);
      ctx.lineTo(x, m.top + ih);
      ctx.stroke();
      ctx.fillStyle = textColor;
      ctx.textAlign = t === 0 ? 'left' : t === 1 ? 'right' : 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(String(t), x, m.top + ih + 4);
    }
    ctx.fillStyle = textColor;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('Child share of decoder norm, child / (parent + child)', m.left + iw / 2, height - 6);
    ctx.save();
    ctx.translate(11, m.top + ih / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Decoder cosine', 0, 0);
    ctx.restore();

    // Points
    for (const p of ordered) {
      const c = palette[p.cls];
      ctx.fillStyle = c;
      ctx.strokeStyle = c;
      ctx.globalAlpha = 0.75;
      ctx.lineWidth = CLASS_INFO[p.cls].shape === 'cross' ? 1.5 : 1;
      drawMark(ctx, p.cls, sx(p.x), sy(p.y), p.cls === 'shared' ? 2.5 : 3.5);
    }
    ctx.globalAlpha = 1;

    if (hovered) {
      ctx.strokeStyle = focusColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx(hovered.x), sy(hovered.y), 6, 0, Math.PI * 2);
      ctx.stroke();
    }
  });

  function hitTest() {
    hoverFrame = 0;
    if (!hoverPos || !canvasEl) return;
    const { x, y } = hoverPos;
    hoverPos = null;
    let best: ScatterPoint | null = null;
    let bestD2 = 64; // 8 px hit radius
    // Iterate in reverse draw order so rarer classes on top win ties.
    for (let i = ordered.length - 1; i >= 0; i--) {
      const p = ordered[i];
      const dx = sx(p.x) - x;
      const dy = sy(p.y) - y;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = p;
      }
    }
    hovered = best;
  }

  function onPointer(e: PointerEvent) {
    if (!canvasEl) return;
    const box = canvasEl.getBoundingClientRect();
    hoverPos = { x: e.clientX - box.left, y: e.clientY - box.top };
    if (!hoverFrame) hoverFrame = requestAnimationFrame(hitTest);
  }

  function clearHover() {
    hoverPos = null;
    if (hoverFrame) {
      cancelAnimationFrame(hoverFrame);
      hoverFrame = 0;
    }
    hovered = null;
  }
  onDestroy(clearHover);
</script>

{#snippet mark(cls: FeatureClass, x: number, y: number, r: number)}
  {@const shape = CLASS_INFO[cls].shape}
  {#if shape === 'circle'}<circle cx={x} cy={y} {r} />
  {:else if shape === 'square'}<rect x={x - r} y={y - r} width={2 * r} height={2 * r} />
  {:else if shape === 'triangle'}<polygon points="{x},{y - r * 1.2} {x + r * 1.1},{y + r * 0.8} {x - r * 1.1},{y + r * 0.8}" />
  {:else if shape === 'diamond'}<polygon points="{x},{y - r * 1.3} {x + r * 1.3},{y} {x},{y + r * 1.3} {x - r * 1.3},{y}" />
  {:else}<path d="M{x - r} {y - r}L{x + r} {y + r}M{x + r} {y - r}L{x - r} {y + r}" class="cross" />{/if}
{/snippet}

<figure class="plot">
  <div class="canvas" bind:clientWidth={width}>
    {#if useCanvas}
      <div role="img" aria-label={label} aria-describedby={describedby}>
        <canvas
          bind:this={canvasEl}
          aria-hidden="true"
          style:width="{width}px"
          style:height="{height}px"
          title={hovered ? `Feature ${hovered.feature}, ${CLASS_INFO[hovered.cls].label}: child share ${fmt(hovered.x)}, cosine ${fmt(hovered.y)}` : undefined}
          onpointermove={onPointer}
          onpointerdown={onPointer}
          onpointerleave={clearHover}
        ></canvas>
      </div>
    {:else}
      <svg {width} {height} role="img" aria-label={label} aria-describedby={describedby}>
        <g class="grid" aria-hidden="true">
          {#each yTicks as t (t)}
            <line x1={m.left} x2={m.left + iw} y1={sy(t)} y2={sy(t)} class:zero={t === 0} />
            <text x={m.left - 6} y={sy(t)} dy="0.32em" text-anchor="end">{t}</text>
          {/each}
          {#each xTicks as t (t)}
            <line x1={sx(t)} x2={sx(t)} y1={m.top} y2={m.top + ih} class:zero={t === 0.5} />
            <text x={sx(t)} y={m.top + ih + 14} text-anchor={t === 0 ? 'start' : t === 1 ? 'end' : 'middle'}>{t}</text>
          {/each}
          <text class="axis" x={m.left + iw / 2} y={height - 6} text-anchor="middle">Child share of decoder norm, child / (parent + child)</text>
          <text class="axis" transform="translate(11 {m.top + ih / 2}) rotate(-90)" text-anchor="middle">Decoder cosine</text>
        </g>
        <g aria-hidden="true">
          {#each ordered as p (p.feature)}
            <g class="pt" style:color={COLOR[p.cls]}>
              <title>Feature {p.feature}, {CLASS_INFO[p.cls].label}: child share {fmt(p.x)}, cosine {fmt(p.y)}</title>
              {@render mark(p.cls, sx(p.x), sy(p.y), p.cls === 'shared' ? 2.5 : 3.5)}
            </g>
          {/each}
        </g>
      </svg>
    {/if}
  </div>
  {#if useCanvas}
    <p class="xs muted readout" aria-live="polite">
      {#if hovered}Feature {hovered.feature}, {CLASS_INFO[hovered.cls].label}: child share <span class="num">{fmt(hovered.x)}</span>, cosine <span class="num">{fmt(hovered.y)}</span>.{:else}Point at or click the plot to inspect a feature. Use the class tables below for exact values.{/if}
    </p>
  {/if}
  <figcaption>
    <ul class="legend xs" aria-label="Plot legend">
      {#each present as c (c)}
        <li>
          <svg width="12" height="12" aria-hidden="true" style:color={COLOR[c]}><g class="pt">{@render mark(c, 6, 6, 4)}</g></svg>
          {CLASS_INFO[c].label}
        </li>
      {/each}
    </ul>
    {#if useCanvas && classSummary.length}
      <details class="disclosure summary-box">
        <summary class="xs">Plotted summary by class ({points.length.toLocaleString()} features)</summary>
        <div class="table-wrap">
          <table class="data num">
            <caption class="sr-only">Plotted feature count and coordinate ranges by class</caption>
            <thead><tr><th scope="col">Class</th><th scope="col">Plotted</th><th scope="col">Child share range</th><th scope="col">Cosine range</th></tr></thead>
            <tbody>
              {#each classSummary as row (row.cls)}
                <tr>
                  <th scope="row">{CLASS_INFO[row.cls].label}</th>
                  <td>{row.count.toLocaleString()}</td>
                  <td>{fmt(row.minX)}–{fmt(row.maxX)}</td>
                  <td>{fmt(row.minY)}–{fmt(row.maxY)}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </details>
    {/if}
  </figcaption>
</figure>

<style>
  .plot {
    margin: 0;
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
  }
  .canvas {
    width: 100%;
    min-width: 0;
  }
  svg,
  canvas {
    display: block;
    overflow: visible;
  }
  .readout {
    margin: 0;
    min-height: 1.4em;
  }
  .summary-box {
    margin-top: var(--s-2);
  }
  .grid line {
    stroke: var(--line);
    stroke-width: 1;
  }
  .grid line.zero {
    stroke: var(--line-strong);
  }
  .grid text {
    fill: var(--text-2);
    font-size: var(--fs-xs);
    font-variant-numeric: tabular-nums;
  }
  .grid text.axis {
    fill: var(--text-2);
  }
  .pt {
    fill: currentColor;
    fill-opacity: 0.75;
    stroke: currentColor;
    stroke-width: 1;
  }
  .pt :global(.cross) {
    fill: none;
    stroke-width: 1.5;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-1) var(--s-4);
    margin: 0;
    padding: 0;
    list-style: none;
    color: var(--text-2);
  }
  .legend li {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
</style>
