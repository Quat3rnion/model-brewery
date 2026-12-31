<script lang="ts">
  // Tensor map after Lanternfish TensorCloud: one cluster per layer, global
  // tensors first. Inside a cluster the tensors sit on a sunflower spiral in
  // file order; the dot area follows log2(element count) and the colour the
  // role from the name. One listbox with aria-activedescendant:
  // Left/Right step in file order, Up/Down jump to the previous or next layer,
  // Home/End, Enter or Space opens.
  import { theme } from '../../lib/theme.svelte';
  import { blockedReason, clusters, matches, ROLES, type Role, type TensorInfo } from '../../lib/weightmap';

  let { tensors, selected = $bindable(null), onopen }: { tensors: TensorInfo[]; selected?: string | null; onopen?: (t: TensorInfo) => void } = $props();

  const uid = $props.id();
  let query = $state('');
  let debouncedQuery = $state('');
  let roles = $state<Set<Role>>(new Set());
  let active = $state<string | null>(null);
  let list: HTMLDivElement | undefined = $state();

  $effect(() => {
    const next = query;
    if (!next) {
      debouncedQuery = '';
      return;
    }
    const timer = setTimeout(() => { debouncedQuery = next; }, 120);
    return () => clearTimeout(timer);
  });

  const ROLE_LABEL = new Map(ROLES.map((r) => [r.id, r.label]));
  const blockedMap = $derived(new Map(tensors.map((t) => [t.name, blockedReason(t)])));
  const blockedOf = (t: TensorInfo) => blockedMap.get(t.name) ?? null;

  const shown = $derived(tensors.filter((t) => matches(t, debouncedQuery, roles)));
  const groups = $derived(clusters(shown));
  const flat = $derived(groups.flatMap((g) => g.members));
  const blockedList = $derived(flat.filter((t) => !!blockedOf(t)));
  const present = $derived(new Set(tensors.map((t) => t.role)));
  const maxLog = $derived.by(() => {
    let max = 1;
    for (const t of tensors) {
      const v = Math.log2(t.elements + 1);
      if (v > max) max = v;
    }
    return max;
  });

  // Paginate the dot cloud for large models so thousands of DOM nodes are not mounted at once.
  const DOT_PAGE_LIMIT = 512;
  let mapPage = $state(0);
  const groupPages = $derived.by(() => {
    if (flat.length <= DOT_PAGE_LIMIT) return [groups];
    const out: typeof groups[] = [];
    let current: typeof groups = [];
    let count = 0;
    for (const g of groups) {
      if (current.length && count + g.members.length > DOT_PAGE_LIMIT) {
        out.push(current);
        current = [];
        count = 0;
      }
      current.push(g);
      count += g.members.length;
    }
    if (current.length) out.push(current);
    return out.length ? out : [[]];
  });
  const mapAt = $derived(Math.min(mapPage, groupPages.length - 1));
  const visibleGroups = $derived(groupPages[mapAt] ?? []);
  const visibleFlat = $derived(visibleGroups.flatMap((g) => g.members));

  // Lanternfish role colours; light theme uses darker tones for 3:1 on white.
  const COLORS: Record<'dark' | 'light', Record<Role, string>> = {
    dark: { attn: '#6e9bf2', expert: '#e3b55a', shared: '#f28fdc', router: '#62d8f5', ffn: '#a593f5', norm: '#8b93a3', embed: '#e0846f', output: '#c3d46a', other: '#b8bec9' },
    light: { attn: '#2f5fc4', expert: '#9a6a00', shared: '#b0307f', router: '#0e7f9b', ffn: '#6a4fd1', norm: '#6b7180', embed: '#b34a32', output: '#5f7300', other: '#6f7480' },
  };
  const colors = $derived(COLORS[theme.resolved === 'light' ? 'light' : 'dark']);

  const GOLDEN = Math.PI * (3 - Math.sqrt(5));
  // Neighbours stay at least 24 px apart, so each dot has a 24 px target.
  const SPACING = 16;
  function radius(t: TensorInfo) {
    return 3 + 6 * (Math.log2(t.elements + 1) / maxLog);
  }
  function layout(members: TensorInfo[]) {
    const pts = members.map((t, i) => {
      const r = SPACING * Math.sqrt(i + 0.5);
      return { t, x: r * Math.cos(i * GOLDEN), y: r * Math.sin(i * GOLDEN), r: radius(t), blocked: blockedOf(t) };
    });
    let maxExt = 18;
    for (const p of pts) {
      const e = Math.hypot(p.x, p.y) + p.r;
      if (e > maxExt) maxExt = e;
    }
    const ext = maxExt + 3;
    return { pts, size: ext * 2, ext };
  }

  const PAGE = 50;
  let page = $state(0);
  const pages = $derived(Math.max(1, Math.ceil(flat.length / PAGE)));
  const at = $derived(Math.min(page, pages - 1));
  $effect(() => { void [debouncedQuery, roles]; page = 0; mapPage = 0; });

  const optId = (t: TensorInfo) => `${uid}-t${t.order}`;
  const activeT = $derived(visibleFlat.find((t) => t.name === active) ?? null);

  function label(t: TensorInfo, why = blockedOf(t)) {
    return `${t.name}, ${t.shape.join(' × ')}, ${t.dtype}, ${ROLE_LABEL.get(t.role) ?? t.role}${why ? `. ${why}` : ''}`;
  }
  function open(t: TensorInfo) {
    active = t.name;
    if (blockedOf(t)) return;
    selected = t.name;
    onopen?.(t);
  }
  function move(to: TensorInfo | undefined) {
    if (!to) return;
    active = to.name;
    document.getElementById(optId(to))?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
  function key(e: KeyboardEvent) {
    if (!visibleFlat.length) return;
    const i = Math.max(0, visibleFlat.findIndex((t) => t.name === (active ?? selected)));
    const cur = visibleFlat[i];
    const gi = visibleGroups.findIndex((g) => g.members.includes(cur));
    const within = visibleGroups[gi]?.members.indexOf(cur) ?? 0;
    const jump = (d: number) => {
      const g = visibleGroups[gi + d];
      return g ? g.members[Math.min(within, g.members.length - 1)] : undefined;
    };
    const moves: Record<string, () => TensorInfo | undefined> = {
      ArrowRight: () => visibleFlat[i + 1],
      ArrowLeft: () => visibleFlat[i - 1],
      ArrowDown: () => jump(1),
      ArrowUp: () => jump(-1),
      Home: () => visibleFlat[0],
      End: () => visibleFlat.at(-1),
    };
    if (e.key in moves) {
      e.preventDefault();
      move(moves[e.key]());
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      open(cur);
    }
  }
  function toggleRole(r: Role) {
    const next = new Set(roles);
    if (next.has(r)) next.delete(r);
    else next.add(r);
    roles = next;
  }
</script>

<div class="map stack">
  <div class="tools">
    <div class="field q">
      <label for="{uid}-q">Filter tensors</label>
      <input id="{uid}-q" class="input" type="search" bind:value={query} autocomplete="off" spellcheck="false" placeholder="attn_q, L3, ffn" aria-describedby="{uid}-qh" />
      <span class="hint" id="{uid}-qh">All words must match. <span class="mono">L3</span> means layer 3.</span>
    </div>
    <div class="chips" role="group" aria-label="Roles">
      {#each ROLES.filter((r) => present.has(r.id)) as r (r.id)}
        <button type="button" class="chip" aria-pressed={roles.has(r.id)} onclick={() => toggleRole(r.id)}>
          <span class="sw" style:background={colors[r.id]} aria-hidden="true"></span>{r.label}
        </button>
      {/each}
    </div>
  </div>

  {#if flat.length === 0}
    <p class="empty">No tensor matches the filter.</p>
  {:else}
    <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
    <div
      class="clusters"
      role="listbox"
      tabindex="0"
      bind:this={list}
      aria-label="Tensors by layer, {flat.length} shown"
      aria-activedescendant={activeT ? optId(activeT) : undefined}
      onkeydown={key}
      onmousedown={(e) => e.preventDefault()}
      onfocus={() => {
        if (!active || !visibleFlat.some((t) => t.name === active)) active = visibleFlat.find((t) => t.name === selected)?.name ?? visibleFlat[0]?.name ?? null;
      }}
    >
      {#each visibleGroups as g (g.layer ?? 'global')}
        {@const l = layout(g.members)}
        <div class="cluster" role="group" aria-label={g.layer === null ? 'Global tensors' : `Layer ${g.layer}`}>
          <span class="cl xs muted" aria-hidden="true">{g.layer === null ? 'Global' : `L${g.layer}`}</span>
          <div class="plot" style:width="{l.size}px" style:height="{l.size}px">
            {#each l.pts as p (p.t.name)}
              {@const blocked = !!p.blocked}
              {@const dotLabel = label(p.t, p.blocked)}
              <div
                id={optId(p.t)}
                role="option"
                tabindex="-1"
                class="dot"
                class:sel={selected === p.t.name}
                class:act={active === p.t.name}
                class:blocked
                aria-selected={selected === p.t.name}
                aria-disabled={blocked || undefined}
                aria-label={dotLabel}
                title={dotLabel}
                style:left="{l.ext + p.x - p.r}px"
                style:top="{l.ext + p.y - p.r}px"
                style:width="{p.r * 2}px"
                style:height="{p.r * 2}px"
                style:background={colors[p.t.role]}
                onclick={() => {
                  list?.focus({ preventScroll: true });
                  open(p.t);
                }}
                onkeydown={() => {}}
              ></div>
            {/each}
          </div>
        </div>
      {/each}
    </div>
    {#if groupPages.length > 1}
      <nav class="row" aria-label="Tensor map pages">
        <button type="button" class="btn small" aria-disabled={mapAt === 0} onclick={() => { if (mapAt > 0) mapPage = mapAt - 1; }}>Previous map page</button>
        <span class="xs muted num">Map page {mapAt + 1} of {groupPages.length} ({visibleFlat.length.toLocaleString()} of {flat.length.toLocaleString()} tensors shown)</span>
        <button type="button" class="btn small" aria-disabled={mapAt === groupPages.length - 1} onclick={() => { if (mapAt < groupPages.length - 1) mapPage = mapAt + 1; }}>Next map page</button>
      </nav>
    {/if}
    {#if blockedList.length}
      <details class="disclosure"><summary>Read-only tensors ({blockedList.length})</summary>
        <ul>{#each blockedList as t (t.name)}<li class="small break"><span class="mono">{t.name}</span> ({t.dtype}): {blockedOf(t)}</li>{/each}</ul>
      </details>
    {/if}
    <p class="now xs" aria-live="polite">
      {#if activeT}
        {@const activeWhy = blockedOf(activeT)}
        <span class="mono break">{activeT.name}</span>
        <span class="muted">· {activeT.shape.join(' × ')} · {activeT.dtype} · {activeT.elements.toLocaleString()} values{#if activeWhy} · {activeWhy}{/if}</span>
      {:else}
        <span class="muted">Click a dot, or focus the map and use the arrow keys. Enter opens the tensor. The table has the same tensors by name.</span>
      {/if}
    </p>
    <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users must be able to scroll this table.) -->
    <div class="table-wrap names" role="region" aria-label="Tensor table, scroll area" tabindex="0">
      <table class="data stackable">
        <caption class="sr-only">Tensors by name</caption>
        <thead><tr><th scope="col">Tensor</th><th scope="col">Role</th><th scope="col">Shape</th><th scope="col">Type</th></tr></thead>
        <tbody>
          {#each flat.slice(at * PAGE, (at + 1) * PAGE) as t (t.name)}
            {@const why = blockedOf(t)}
            <tr class:cur={selected === t.name}>
              <td class="name">
                {#if why}<span class="mono xs break">{t.name}</span><span class="xs muted">{why}</span>
                {:else}<button type="button" class="open mono xs" aria-current={selected === t.name ? 'true' : undefined} onclick={() => open(t)}>{t.name}</button>{/if}
              </td>
              <td class="xs" data-label="Role">{t.layer === null ? '' : `L${t.layer} · `}{ROLE_LABEL.get(t.role) ?? t.role}</td>
              <td class="mono xs num" data-label="Shape">{t.shape.join(' × ')}</td>
              <td class="mono xs" data-label="Type">{t.dtype}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
    {#if pages > 1}
      <nav class="row" aria-label="Tensor table pages">
        <button type="button" class="btn small" aria-disabled={at === 0} onclick={() => { if (at > 0) page = at - 1; }}>Previous</button>
        <span class="xs muted num">{(at * PAGE + 1).toLocaleString()}–{Math.min(flat.length, (at + 1) * PAGE).toLocaleString()} of {flat.length.toLocaleString()}</span>
        <button type="button" class="btn small" aria-disabled={at === pages - 1} onclick={() => { if (at < pages - 1) page = at + 1; }}>Next</button>
      </nav>
    {/if}
  {/if}
</div>

<style>
  .map {
    gap: var(--s-3);
  }
  .tools {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    gap: var(--s-3);
  }
  .q {
    flex: 1 1 220px;
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding-bottom: 20px;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    min-height: 28px;
    padding: 0 10px;
    border: 1px solid var(--line-strong);
    border-radius: var(--r-pill);
    background: var(--surface);
    color: var(--text-2);
    font: inherit;
    font-size: var(--fs-xs);
    cursor: pointer;
  }
  .chip:hover {
    color: var(--text);
  }
  .chip[aria-pressed='true'] {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--text);
    font-weight: 600;
  }
  .sw {
    width: 9px;
    height: 9px;
    border-radius: 50%;
  }
  .clusters {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-3);
    padding: var(--s-3);
    max-height: 340px;
    overflow: auto;
    background: var(--bg);
    border: 1px solid var(--line-soft);
    border-radius: var(--r-tile);
  }
  .clusters:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .cluster {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 2px;
    padding: 4px;
    border-radius: var(--r-tile);
    background: var(--surface);
    border: 1px solid var(--line-soft);
  }
  .cl {
    font-variant-numeric: tabular-nums;
  }
  .plot {
    position: relative;
  }
  .dot {
    position: absolute;
    border-radius: 50%;
    cursor: pointer;
    box-shadow: 0 0 0 1px var(--surface);
  }
  .dot::before {
    content: '';
    position: absolute;
    inset: calc((100% - 24px) / 2);
    border-radius: 50%;
  }
  .dot:hover {
    box-shadow: 0 0 0 2px var(--text-2);
    z-index: 1;
  }
  .dot.blocked {
    opacity: 0.35;
    cursor: not-allowed;
  }
  .dot.act {
    box-shadow: 0 0 0 2px var(--focus);
    z-index: 2;
  }
  .dot.sel {
    box-shadow: 0 0 0 2px var(--surface), 0 0 0 4px var(--accent);
    z-index: 3;
  }
  .names {
    max-height: 260px;
    overflow: auto;
    border: 1px solid var(--line-soft);
    border-radius: var(--r-tile);
  }
  .names tr.cur {
    background: var(--accent-soft);
  }
  .name {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    min-width: 12rem;
  }
  .open {
    min-height: 24px;
    padding: 0;
    border: none;
    background: none;
    color: var(--accent);
    text-align: left;
    text-decoration: underline;
    overflow-wrap: anywhere;
    cursor: pointer;
  }
  .now {
    margin: 0;
    min-height: 1.5em;
  }
</style>
