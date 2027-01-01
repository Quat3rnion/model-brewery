<script lang="ts">
  // Visual weight editor: tensor map -> tile of real stored values -> cells.
  // Reads go through weight_inspect jobs: one inventory page per 128 tensors
  // and one job per 2-D tile, never one per cell. Earlier reads with equal
  // options are reused. Every read and proposal carries the source fingerprint
  // from the inventory, so a changed file is refused.
  import WeightFix from '../worker/WeightFix.svelte';
  import { untrack } from 'svelte';
  import { SvelteMap } from 'svelte/reactivity';
  import InventoryReadAll from '../InventoryReadAll.svelte';
  import TensorMap from './TensorMap.svelte';
  import HeatGrid from './HeatGrid.svelte';
  import Submit from '../Submit.svelte';
  import SubmitStatus from '../SubmitStatus.svelte';
  import JobState from '../JobState.svelte';
  import { brewery } from '../../lib/store.svelte';
  import { InventoryWalker } from '../../lib/inventory-walk.svelte';
  import { acceptedJobSummary, guardReadLink, jobRequestKey, Submitter } from '../../lib/submit.svelte';
  import type { PlainAttempt } from '../../lib/submission-key';
  import { route } from '../../lib/route.svelte';
  import { theme } from '../../lib/theme.svelte';
  import { isSafeSource, hostName, isActive, shortHash } from '../../lib/format';
  import { MAX_COORDINATES, MAX_EDITS, coord, exact, percent, relChange, signed, tuneJob, parseIndex, parseValue, parseMaxUpdate } from '../../lib/weights';
  import { editKey, planChanges, type CellChange, type DraftEdit } from '../../lib/weight-draft';
  import type { DraftHistory } from '../../lib/weight-history.svelte';
  import {
    isDtype, isPacked, type Neighbors,
    findRead,
    readIndex,
    inventoryJob,
    keyOf,
    legend,
    niceRanges,
    plan as planOf,
    readTile,
    roundTo,
    short,
    step,
    tileJob,
    tileRequest,
    type InventoryPage,
    type TensorInfo,
    type Tile,
  } from '../../lib/weightmap';
  import type { JobDetail, JobSummary, Model } from '../../lib/types';
  import { focusAfterRemoval } from '../../lib/focus';

  let {
    source,
    stateJobs,
    canVisual,
    canChange,
    canTune,
    calibrationId,
    heldOutId,
    tuneReason,
    mode = $bindable('manual'),
    onproposal,
    pending,
    history,
    onundo,
    readAttempts,
    acceptedReads,
    restarts,
  }: {
    source: Model;
    /** Jobs of the source, also those that are older than the snapshot. */
    stateJobs: JobSummary[];
    canVisual: boolean;
    canChange: boolean;
    canTune: boolean;
    calibrationId: string;
    heldOutId: string;
    tuneReason: string | null;
    mode?: 'manual' | 'auto';
    onproposal: (jobId: string) => void;
    pending: SvelteMap<string, DraftEdit>;
    history: DraftHistory;
    onundo: () => void;
    readAttempts: PlainAttempt;
    acceptedReads: SvelteMap<string, JobSummary>;
    restarts: SvelteMap<string, Set<string>>;
  } = $props();

  const submitted = $derived([...acceptedReads.values()]
    .filter(job => job.host === source.host && job.input_ids[0] === source.id).reverse());
  const walker = new InventoryWalker();
  // Polls replace the job list. Keep the previous array while the reads of this
  // source are the same, so the inventory and tile overview are not built again.
  let lastJobs: JobSummary[] = [];
  const jobs = $derived.by(() => {
    const next = sourceReads();
    if (next.length !== lastJobs.length || next.some((job, i) => job !== lastJobs[i])) lastJobs = next;
    return lastJobs;
  });
  const sourceReads = (): JobSummary[] => walker.collectJobs(
    stateJobs,
    submitted.map(job => brewery.details[job.id] ?? job),
    { filter: job => job.kind === 'weight_inspect' && job.input_ids[0] === source.id },
  );
  const models = $derived(brewery.state?.models ?? []);

  // Ignore old reports only when the user asks the worker to read again.
  let ignored = $state<Set<string>>(new Set());
  const packedHost = $derived(!isSafeSource(source.kind) && brewery.state?.hosts.find(h => h.id === source.host)?.capabilities?.weight_packed === true);
  const usable = $derived(jobs.filter((j) => !ignored.has(j.id) && !restarts.get(source.id)?.has(j.id)));
  const sourceHost = $derived(hostName(brewery.state?.hosts ?? [], source.host));
  const tileLauncher = 'weights.visual.tile';
  const inventoryLauncher = 'weights.visual.inventory';
  const readLauncher = (job: ReturnType<typeof inventoryJob>) => job.options?.mode === 'tile' ? tileLauncher : inventoryLauncher;
  const reads = new Submitter(readLauncher, untrack(() => readAttempts));
  let readKey = $state('');
  let acceptedReadMode = $state<'inventory' | 'tile'>();
  let inventoryLink: HTMLAnchorElement | undefined = $state();
  let tileLink: HTMLAnchorElement | undefined = $state();
  let receiptError = $state<string | null>(null);

  function read(job: ReturnType<typeof inventoryJob>, event: MouseEvent, replace?: (id: string) => void, restart = false) {
    const key = jobRequestKey(readLauncher(job), job);
    void reads.submit(job, event, false, () => {
      readKey = key;
      receiptError = null;
    }, (created, focus) => {
      const id = created.id;
      const summary = acceptedJobSummary(created, job);
      if (!findRead([summary], job.input_ids[0], job.options!, job.host)) {
        receiptError = 'The read job does not match this request.';
        return;
      }
      acceptedReadMode = job.options?.mode === 'tile' ? 'tile' : 'inventory';
      function record(summary: JobSummary) {
        if (summary.id !== id || !findRead([summary], job.input_ids[0], job.options!, job.host)) return;
        walker.visit.remember(id);
        acceptedReads.delete(key);
        acceptedReads.set(key, summary);
      }
      if (!('duplicate_of' in created)) replace?.(id);
      record(summary);
      void focus?.(() => job.options?.mode === 'tile' ? tileLink : inventoryLink);
      if (!('state' in created)) void brewery.loadJob(id).then(detail => {
        if (acceptedReads.get(key)?.id === id) record(detail);
      }).catch(() => {});
    }, restart);
  }
  function ignoreReads(keep: string, match: (job: JobSummary) => boolean) {
    const next = new Set(ignored);
    for (const j of jobs) if (j.kind === 'weight_inspect' && j.input_ids[0] === source.id && !isActive(j.state) && match(j)) next.add(j.id);
    next.delete(keep);
    ignored = next;
  }

  // ---- Inventory, page by page. ----
  const inv = $derived(walker.walk(source, usable, { packed: packedHost, format: isSafeSource(source.kind) ? source.kind : undefined }));
  let previousPages = $state.raw<InventoryPage[]>([]);
  const shownPages = $derived(inv.pages.length ? inv.pages : previousPages);
  const sha = $derived(shownPages[0]?.source_sha256 ?? null);
  const total = $derived(shownPages[0]?.total ?? 0);
  const tensors = $derived(shownPages.flatMap((p) => p.tensors.map(t => isPacked(t.dtype) && (!packedHost || (source.kind === 'hgn') !== (t.dtype === 'Q8G64')) ? {...t, reason: t.reason ?? 'Packed editing is not enabled for this source and worker.'} : t)));
  const invRequests = $derived(walker.requests(source, inv, packedHost));
  const inventoryRequest = $derived(invRequests.need);
  const firstPage = $derived(invRequests.firstPage);
  const restartInventory = $derived(!inventoryRequest || (inv.need?.offset === 0 && shownPages.length > 0));
  const canRestart = $derived(walker.canRestart(inv, canVisual));
  const inventoryError = $derived(readKey === jobRequestKey(inventoryLauncher, inventoryRequest ?? firstPage) ||
    (canRestart && readKey === jobRequestKey(inventoryLauncher, firstPage))
    ? reads.error ?? receiptError ?? inv.error : inv.error);
  const lastInventoryRead = $derived(submitted.find(j => j.options?.mode === 'inventory' && usable.some(row => row.id === j.id)));
  const inventoryJobFound = $derived(inv.job ?? usable.find(j => j.id === lastInventoryRead?.id));
  const inventoryDetailError = $derived(walker.detailError(inv.job?.id));
  $effect(() => {
    if (canVisual) walker.want(inv.job, brewery.dataVersion);
  });
  let readingAll = $state(false);
  function readInventoryPage(event: MouseEvent, restart = false) {
    if (!canVisual || (restart ? !canRestart : inv.job && !inv.error)) return;
    const request = restart ? firstPage : inventoryRequest ?? firstPage;
    const sourceId = request.input_ids[0];
    read(request, event, restart ? id => {
      previousPages = [];
      walker.markRestart(restarts, sourceId, [...stateJobs, ...acceptedReads.values()], sourceId, id);
    } : restartInventory ? id => {
      previousPages = shownPages;
      ignoreReads(id, j => j.options?.mode === 'inventory');
    } : undefined, restart);
  }

  // ---- Current tensor and tile. ----
  let tensorName = $state<string | null>(null);
  const tensor = $derived.by(() => {
    const t = tensors.find((t) => t.name === tensorName);
    return t && !t.reason && (isDtype(t.dtype) || isPacked(t.dtype)) ? { ...t, dtype: t.dtype } : null;
  });
  const float = $derived(tensor && isDtype(tensor.dtype) ? tensor.dtype : null);
  const p = $derived(tensor ? planOf(tensor.shape) : null);
  let lead = $state<number[]>([]);
  let tr = $state(0);
  let tc = $state(0);
  let selected = $state<Set<string>>(new Set());
  let focusKey = $state<string | null>(null);

  function openTensor(t: TensorInfo) {
    if (t.name === tensorName) return;
    tensorName = t.name;
    lead = t.shape.length > 2 ? t.shape.slice(0, -2).map(() => 0) : [];
    tr = 0;
    tc = 0;
    known.clear();
    levels.clear();
    selected = new Set();
    focusKey = null;
    goText = '';
    goNote = null;
    queueMicrotask(() => document.getElementById('vw-tile-h')?.scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }));
  }
  // The parent passes a new object on every poll; react to the ID only.
  const sourceId = $derived(source.id);
  let lastSource: string | null = null;
  $effect(() => {
    // A new source starts over.
    if (sourceId === lastSource) return;
    lastSource = sourceId;
    tensorName = null;
    known.clear();
    levels.clear();
    selected = new Set();
    focusKey = null;
    removed = null;
  });

  const req = $derived(p ? tileRequest(p, { lead, tr, tc }) : null);
  const tileRead = $derived(tensor && req && sha ? tileJob(source.id, source.host, sha, tensor.name, req, !float) : null);
  const tileOptions = $derived(tileRead?.options);
  const tileJobFound = $derived(tileOptions ? findRead(usable, source.id, tileOptions) : null);
  const tile = $derived.by((): Tile | string | null => {
    if (!tensor || !req || !sha || !tileJobFound) return null;
    if (tileJobFound.state !== 'succeeded') return isActive(tileJobFound.state) ? null : (tileJobFound.error ?? 'The tile could not be read.');
    const d = brewery.details[tileJobFound.id];
    if (d && !float && (d.result as {packed?:unknown} | null)?.packed !== true) return 'The worker did not confirm packed inspection.';
    return d ? readTile(d.result, { tensor: tensor.name, origin: req.origin, shape: req.shape, sha, dtype: tensor.dtype, full: tensor.shape }) : null;
  });
  const tileOk = $derived(typeof tile === 'object' ? tile : null);
  const tileError = $derived((tileRead && readKey === jobRequestKey(tileLauncher, tileRead) ? reads.error ?? receiptError : null) ??
    (typeof tile === 'string' ? tile : null));
  const otherTileActive = $derived(jobs.some((j) => j.kind === 'weight_inspect' && j.input_ids[0] === source.id && (j.options as Record<string, unknown> | undefined)?.mode === 'tile' && isActive(j.state)));
  $effect(() => {
    if (canVisual) walker.want(tileJobFound, brewery.dataVersion);
  });
  function readCurrentTile(event: MouseEvent) {
    const request = tileRead;
    const options = request?.options;
    if (!canVisual || !request || !options || otherTileActive || (tileJobFound && !tileError)) return;
    void read(request, event, tileJobFound ? id => ignoreReads(id, j => !!findRead([j], source.id, options)) : undefined);
  }

  // Stored values seen in loaded tiles, for edits across tiles.
  const levels = new SvelteMap<string, Neighbors>();
  const known = new SvelteMap<string, number>();
  $effect(() => {
    const t = tileOk;
    if (!t) return;
    for (let i = 0; i < t.values.length; i++)
      for (let j = 0; j < t.values[i].length; j++) {
        const idx = t.shape.length === 1 ? [t.origin[0] + j] : [...t.origin.slice(0, -2), t.origin.at(-2)! + i, t.origin.at(-1)! + j];
        if (t.steps) levels.set(`${t.tensor}|${keyOf(idx)}`, t.steps[i][j]);
        known.set(`${t.tensor}|${keyOf(idx)}`, t.values[i][j]);
      }
  });

  // Tile status for the overview: scope detail lookups to this slice's tile job IDs
  // so unrelated job details arriving in brewery.details do not recompute the grid.
  const tileSlots = $derived.by(() => {
    if (!p || !tensor || !sha || p.gridRows * p.gridCols > 1024) return null;
    const find = readIndex(usable, source.id);
    const out: { tr: number; tc: number; rq: { origin: number[]; shape: number[] }; jobId: string | null; state: 'none' | 'active' | 'read' | 'failed' }[] = [];
    for (let r = 0; r < p.gridRows; r++)
      for (let c = 0; c < p.gridCols; c++) {
        const rq = tileRequest(p, { lead, tr: r, tc: c });
        const j = find(tileJob(source.id, source.host, sha, tensor.name, rq, !float).options!);
        out.push({
          tr: r,
          tc: c,
          rq,
          jobId: j?.state === 'succeeded' ? j.id : null,
          state: !j ? 'none' : j.state === 'succeeded' ? 'read' : isActive(j.state) ? 'active' : 'failed',
        });
      }
    return out;
  });
  let lastTileDetails: Record<string, JobDetail | undefined> = {};
  let lastTileDetailKeys: string[] = [];
  const tileDetails = $derived.by(() => {
    const all = brewery.details;
    const ids = tileSlots ? tileSlots.filter((s) => s.jobId).map((s) => s.jobId!) : [];
    let same = ids.length === lastTileDetailKeys.length;
    if (same) {
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (lastTileDetailKeys[i] !== id || lastTileDetails[id] !== all[id]) { same = false; break; }
      }
    }
    if (!same) {
      const next: Record<string, JobDetail | undefined> = {};
      for (const id of ids) next[id] = all[id];
      lastTileDetails = next;
      lastTileDetailKeys = ids;
    }
    return lastTileDetails;
  });
  const tiles = $derived.by(() => {
    if (!tileSlots || !tensor || !sha) return null;
    return tileSlots.map((slot) => {
      const d = slot.jobId ? tileDetails[slot.jobId] : undefined;
      const t = d ? readTile(d.result, { tensor: tensor.name, origin: slot.rq.origin, shape: slot.rq.shape, sha, dtype: tensor.dtype, full: tensor.shape }) : null;
      return { tr: slot.tr, tc: slot.tc, state: slot.state, absMax: t && typeof t === 'object' ? t.absMax : null };
    });
  });
  const tilesMax = $derived.by(() => {
    let max = 0;
    for (const t of tiles ?? []) if ((t.absMax ?? 0) > max) max = t.absMax!;
    return max;
  });
  // ---- Move between tiles. ----
  /** A longer list of ranges is slow to open and to search. Use the coordinate field. */
  const MAX_RANGES = 256;
  let goText = $state('');
  let goNote = $state<{ error: boolean; text: string } | null>(null);
  function openTile(r: number, c: number) {
    tr = r;
    tc = c;
    goNote = null;
  }
  function goTo(event: SubmitEvent) {
    event.preventDefault();
    if (!p || !tensor) return;
    const parsed = parseIndex(goText, tensor.shape.length);
    const over = parsed.ok ? parsed.value.findIndex((n, d) => n >= tensor.shape[d]) : -1;
    if (!parsed.ok || over >= 0) {
      goNote = { error: true, text: parsed.ok ? `Dimension ${over} goes from 0 to ${(tensor.shape[over] - 1).toLocaleString()}.` : parsed.error };
      return;
    }
    const index = parsed.value;
    if (p.rank > 2) lead = index.slice(0, -2);
    openTile(p.rank === 1 ? 0 : Math.floor(index.at(-2)! / p.tileRows), Math.floor(index.at(-1)! / p.tileCols));
    focusKey = keyOf(index);
    goNote = { error: false, text: `The tile with ${coord(index)} is open.` };
  }
  let overview: HTMLElement | undefined = $state();
  $effect(() => {
    // Keep the current tile in the overview scroll area. Do not scroll the page.
    void [tr, tc, tiles];
    const cur = overview?.querySelector<HTMLElement>('.cur');
    if (overview && cur) overview.scrollTo({ left: cur.offsetLeft - overview.clientWidth / 2, top: cur.offsetTop - overview.clientHeight / 2 });
  });
  const range = (start: number, size: number, n: number) => `${start * size}–${Math.min(n, (start + 1) * size) - 1}`;

  // ---- Pending manual edits (all tensors), keyed tensor|index. ----
  let lastSha: string | null = null;
  /** Edits removed because the worker read another file. Their stored values are not valid any more. */
  let removed = $state.raw<{ from: string; to: string; edits: DraftEdit[] } | null>(null);
  $effect(() => {
    if (sha && lastSha !== sha) {
      if (lastSha) {
        const dropped = [...pending].filter(([, edit]) => edit.observed);
        for (const [key] of dropped) pending.delete(key);
        if (dropped.length) removed = { from: lastSha, to: sha, edits: dropped.map(([, edit]) => edit) };
        notice = null;
        history.clear(); known.clear(); levels.clear(); selected = new Set(); focusKey = null;
      }
      lastSha = sha;
    }
  });
  const pendingHere = $derived(new Map([...pending.values()].filter((e) => e.tensor === tensorName && e.observed).map((e) => [keyOf(e.index), e.value])));
  let notice = $state<string | null>(null);

  function selectedCells(): { key: string; index: number[]; before: number }[] {
    if (!tensor) return [];
    const out = [];
    for (const k of selected) {
      const before = known.get(`${tensor.name}|${k}`);
      if (before !== undefined) out.push({ key: k, index: k.split(',').map(Number), before });
    }
    return out;
  }
  const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`;
  /** Change the cells as one step, or change nothing when the proposal has no room for all of them. */
  function change(label: string, cells: CellChange[], refused: (n: number) => string, group?: object) {
    if (!canChange || mode !== 'manual' || !tensor || !sha) return;
    const { name, dtype } = tensor;
    const observed = { sha, packed: isPacked(dtype) };
    const plan = planChanges(pending, name, cells);
    if (!plan.fits) {
      notice = `Nothing was changed. This action adds ${plural(plan.added, 'edit')}, and the proposal has room for ${plan.room} of ${MAX_EDITS}. Select fewer cells.`;
      return;
    }
    history.record(label, () => {
      for (const { index, before, after, typed } of plan.changes) {
        const id = editKey({ tensor: name, index });
        if (after === before) pending.delete(id);
        else pending.set(id, { tensor: name, index, op: 'set', value: after, observed: { before, ...observed },
          ...(typed !== undefined && typed !== after ? { requested: typed } : {}) });
      }
    }, group);
    notice = [
      plan.range ? refused(plan.range) : '',
      plan.text ? `${plural(plan.text, 'cell')} did not change, because the proposal has a text edit for ${plan.text === 1 ? 'it' : 'them'}.` : '',
    ].filter(Boolean).join(' ') || null;
  }
  /** `typed` gives the exact number that the operator asked for, before it is rounded to the tensor type. */
  function apply(label: string, fn: (before: number, current: number) => number | null, typed?: (before: number) => number, group?: object) {
    if (!tensor) return;
    const { name, dtype } = tensor;
    change(label, selectedCells().map((c) => {
      const current = pending.get(`${name}|${c.key}`);
      return { index: c.index, before: c.before, after: fn(c.before, current?.observed ? current.value : c.before), typed: typed?.(c.before) };
    }), (n) => `${plural(n, 'cell')} did not change, because ${dtype} cannot store the value.`, group);
  }
  function selectTile() {
    const t = tileOk;
    if (!t) return;
    const next = new Set(selected);
    for (let i = 0; i < t.values.length; i++)
      for (let j = 0; j < t.values[i].length; j++) {
        const idx = t.shape.length === 1 ? [t.origin[0] + j] : [...t.origin.slice(0, -2), t.origin.at(-2)! + i, t.origin.at(-1)! + j];
        if (selectable(idx)) next.add(keyOf(idx));
      }
    selected = next;
  }
  function neighbor(direction: keyof Neighbors) {
    if (!tensor || !tileOk?.steps) return;
    const { name } = tensor;
    const word = direction === 'lower' ? 'lower' : 'higher';
    change(`${word} level`, selectedCells().map((c) => ({ index: c.index, before: c.before, after: levels.get(`${name}|${c.key}`)?.[direction] ?? null })),
      (n) => `${plural(n, 'cell')} did not change, because there is no ${word} level.`);
  }
  function nudge(n: number) {
    const dtype = float;
    if (dtype) apply(`nudge by ${n > 0 ? '+' : '−'}${Math.abs(n)}`, (_, cur) => step(dtype, cur, n));
    else if (Math.abs(n) === 1) neighbor(n > 0 ? 'upper' : 'lower');
  }
  const reset = () => apply('reset', (before) => before);

  const sel = $derived(selectedCells());
  // Say before the action that the selection does not fit in the proposal.
  const newCells = $derived(tensor ? sel.filter((c) => !pending.has(`${tensor.name}|${c.key}`)).length : 0);
  const room = $derived(MAX_EDITS - pending.size);
  const overRoom = $derived(mode === 'manual' && newCells > room);
  const canEdit = $derived(sel.length > 0 && !overRoom);
  const outside = $derived.by(() => {
    if (!req) return 0;
    const { origin, shape } = req;
    return [...selected].filter((k) => k.split(',').some((v, d) => Number(v) < origin[d] || Number(v) >= origin[d] + shape[d])).length;
  });
  const focusBefore = $derived(tensor && focusKey ? known.get(`${tensor.name}|${focusKey}`) : undefined);
  const focusAfter = $derived(focusKey ? pendingHere.get(focusKey) : undefined);

  // Slider: shift from the stored value, applied to every selected cell.
  const ranges = $derived(niceRanges(tileOk?.absMax ?? 0));
  let rangeIdx = $state(1);
  const R = $derived(ranges[Math.min(rangeIdx, ranges.length - 1)]);
  let slide = $state(0);
  $effect(() => {
    // Follow the focused cell when the selection changes.
    void selected;
    slide = focusBefore !== undefined && focusAfter !== undefined ? focusAfter - focusBefore : 0;
  });
  // One slider move is one step for Undo.
  let move = {};
  function onSlide(v: number) {
    slide = v;
    apply('shift from stored value', (before) => roundTo(float!, before + v), undefined, move);
  }
  let exactText = $state('');
  const exactParsed = $derived(parseValue(exactText));

  // ---- Submit. ----
  const MAX_STEPS = 60;
  let maxIdx = $state(30);
  const maxFromSlider = (i: number) => Number((10 ** (-6 + (i / MAX_STEPS) * 6)).toPrecision(2));
  let maxText = $state('');
  const nearCap = $derived.by(() => {
    if (!tensor || float) return 0;
    let cap = 0;
    for (const c of sel) {
      const neighbors = levels.get(`${tensor.name}|${c.key}`);
      if (neighbors) for (const v of [neighbors.lower, neighbors.upper]) if (v !== null) cap = Math.max(cap, Math.abs(v - c.before));
    }
    return cap;
  });
  const maxUpdate = $derived(maxText.trim() ? parseMaxUpdate(maxText) : ({ ok: true, value: maxFromSlider(maxIdx) } as const));
  const tuneSub = new Submitter('weights.visual.tune');
  const sameHost = (id: string) => models.find((m) => m.id === id)?.host === source.host;
  const tuneBlockers = $derived.by(() => {
    const out: string[] = [];
    if (!canTune) out.push(tuneReason ?? 'Automatic tuning is not enabled on this worker.');
    if (!tensor) out.push('Open a tensor.');
    else if (!float && !tileOk?.steps) out.push('Read verified packed levels first.');
    else if (tensor.shape.length !== 2) out.push('Tuning needs a rank-2 tensor.');
    if (!selected.size) out.push('Select weights in the tile.');
    else if (!float && nearCap === 0) out.push('The selected cells have no other decoded level.');
    else if (selected.size > MAX_COORDINATES) out.push(`Select at most ${MAX_COORDINATES} weights (${selected.size} selected).`);
    if (!maxUpdate.ok) out.push(maxUpdate.error);
    if (!calibrationId) out.push('Select a calibration split.');
    if (!heldOutId) out.push('Select a held-out split.');
    else if (heldOutId === calibrationId) out.push('Use a different entry for the held-out split.');
    if ((calibrationId && !sameHost(calibrationId)) || (heldOutId && !sameHost(heldOutId))) out.push(`Both splits must be on ${hostName(brewery.state?.hosts ?? [], source.host)}.`);
    return out;
  });
  const tuneRequest = $derived.by(() => {
    if (!tensor || !sha || !maxUpdate.ok) return null;
    const indices = [...selected].map((k) => k.split(',').map(Number) as [number, number]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const job = tuneJob(source.id, source.host, calibrationId, heldOutId, tensor.name, indices, maxUpdate.value);
    job.options = { ...job.options, source_sha256: sha, ...(!float ? {packed:true} : {}) };
    return job;
  });
  async function tune(event: MouseEvent) {
    if (!tuneRequest || tuneBlockers.length) return;
    const visit = route.capture();
    const created = await tuneSub.submit(tuneRequest, event);
    if (created && !tuneSub.replayed && visit.canPresent()) onproposal(created.id);
  }

  const selectable = $derived((index: number[]) => canChange && (mode === 'manual' || index.length === 2));
  const scheme = $derived(theme.resolved === 'light' ? 'light' : 'dark');
</script>

{#if !canVisual}
  <p class="note warn small">The visual editor needs <code>weight_inspect</code> and <code>weight_visual</code> on {hostName(brewery.state?.hosts ?? [], source.host)}. Check these capabilities in <a href="#/settings/infrastructure?host={encodeURIComponent(source.host)}">worker settings</a>.{#if source.kind === 'gguf'} You can also use text entry below.{/if}</p>
{:else}
  {#snippet axis(id: string, label: string, at: number, count: number, size: number, total: number, open: (i: number) => void)}
    <div class="field">
      {#if count <= MAX_RANGES}<label for={id}>{label}</label>{:else}<span class="lab">{label}</span>{/if}
      <span class="step-row">
        <!-- Not "disabled" at the end of the tensor: the button keeps the keyboard focus. -->
        <button type="button" class="btn arrow" aria-label="Previous {label.toLowerCase().slice(0, -1)} range" aria-disabled={at === 0} onclick={() => { if (at > 0) open(at - 1); }}>
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M10 3 5 8l5 5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" /></svg>
        </button>
        {#if count <= MAX_RANGES}
          <select {id} class="input" value={at} onchange={(e) => open(Number(e.currentTarget.value))}>
            {#each Array.from({ length: count }, (_, i) => i) as i (i)}<option value={i}>{range(i, size, total)}</option>{/each}
          </select>
        {:else}
          <output {id} class="num small">{range(at, size, total)} of {total.toLocaleString()}</output>
        {/if}
        <button type="button" class="btn arrow" aria-label="Next {label.toLowerCase().slice(0, -1)} range" aria-disabled={at === count - 1} onclick={() => { if (at < count - 1) open(at + 1); }}>
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="m6 3 5 5-5 5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" /></svg>
        </button>
      </span>
    </div>
  {/snippet}
  <div class="ve stack">
    <!-- 1. Tensors -->
    <section class="step" aria-labelledby="vw-map-h">
      <div class="row between">
        <h3 class="h" id="vw-map-h">1. Tensor</h3>
        <div class="row xs muted">
          {#if sha}<span>Source <span class="mono" title={sha}>{shortHash(sha)}</span> · {tensors.length} of {total} tensors</span>{/if}
        </div>
      </div>
      {#if inventoryJobFound}
        <div class="row" role="status">
          <a bind:this={inventoryLink} href="#/jobs/{encodeURIComponent(inventoryJobFound.id)}" onclick={(event) => guardReadLink(event, inventoryLauncher)}>Tensor list read job</a>
          <JobState job={inventoryJobFound} />
        </div>
      {/if}
      {#if !inv.job || inv.error}
        <div class="row">
          <button type="button" class="btn small" onclick={(event) => readInventoryPage(event)} disabled={reads.busy || readingAll}>
            {restartInventory ? 'Read tensor list again' : inv.pages.length ? 'Read next tensors' : 'Read tensor list'}
          </button>
          {#if canRestart}<button type="button" class="btn small" onclick={(event) => readInventoryPage(event, true)} disabled={reads.busy || readingAll}>Read from page 1</button>{/if}
          <span class="hint">This queues a <code>weight_inspect</code> job on {sourceHost}.</span>
        </div>
      {/if}
      <InventoryReadAll walk={inv} busy={reads.busy} error={inventoryError || inventoryDetailError} bind:running={readingAll} onread={(event) => readInventoryPage(event)} />
      {#if source.sha256 && sha && source.sha256 !== sha}
        <p class="note warn small">The Library hash ({shortHash(source.sha256)}) differs from the file the worker read ({shortHash(sha)}). Edits use the file the worker read.</p>
      {/if}
      {#if removed}
        <div class="note warn small removed" role="status">
          <p>The source file changed from {shortHash(removed.from)} to {shortHash(removed.to)}. {removed.edits.length} visual {removed.edits.length === 1 ? 'edit was' : 'edits were'} removed, because the stored values are not valid for the new file.</p>
          <details>
            <summary>Removed edits as text</summary>
            <pre class="mono xs">{removed.edits.map(e => `${e.tensor} ${e.index.join(',')} ${e.op} ${e.requested ?? e.value}`).join('\n')}</pre>
          </details>
          <div><button type="button" class="btn small" onclick={() => (removed = null)}>Dismiss</button></div>
        </div>
      {/if}
      {#if inventoryError}<p class="note bad" role="alert">{inventoryError}</p><WeightFix job={inventoryJobFound} />{/if}
      {#if inventoryDetailError}<p class="note bad" role="alert">{inventoryDetailError} The workbench will retry the job details.</p>{/if}
      {#if reads.replayed && acceptedReadMode === 'inventory'}
        <SubmitStatus s={reads} />
      {/if}
      {#if tensors.length}
        <TensorMap {tensors} selected={tensorName} onopen={openTensor} />
      {:else if inv.job && !inv.error}
        <p class="muted small" role="status">Waiting for the tensor list.</p>
      {:else if !inventoryRequest && !inventoryError}
        <p class="muted small">No tensors were found.</p>
      {/if}
    </section>

    <!-- 2. Tile -->
    {#if tensor && p}
      <section class="step" aria-labelledby="vw-tile-h">
        <div class="row between">
          <h3 class="h" id="vw-tile-h" tabindex="-1">2. Values <span class="mono break tn">{tensor.name}</span></h3>
          <span class="xs muted">{tensor.shape.join(' × ')} · {tensor.dtype} · {tensor.elements.toLocaleString()} values</span>
        </div>

        <div class="nav">
          {#each p.lead as size, d (d)}
            <div class="field">
              <label for="vw-lead-{d}">{p.rank === 3 && d === 0 ? 'Slice (dim 0)' : `Dim ${d}`}</label>
              {#if size <= 1024}
                <select id="vw-lead-{d}" class="input" value={lead[d]} onchange={(e) => { lead[d] = Number(e.currentTarget.value); }}>
                  {#each Array.from({ length: size }, (_, i) => i) as i (i)}<option value={i}>{i}</option>{/each}
                </select>
              {:else}
                <input id="vw-lead-{d}" class="input" type="number" min="0" max={size - 1} value={lead[d]} onchange={(e) => { lead[d] = Math.max(0, Math.min(size - 1, Math.trunc(Number(e.currentTarget.value)) || 0)); }} />
              {/if}
            </div>
          {/each}
          {#if p.gridRows > 1}{@render axis('vw-tr', 'Rows', tr, p.gridRows, p.tileRows, p.rows, (i) => openTile(i, tc))}{/if}
          {#if p.gridCols > 1}{@render axis('vw-tc', p.rank === 1 ? 'Elements' : 'Columns', tc, p.gridCols, p.tileCols, p.cols, (i) => openTile(tr, i))}{/if}
          {#if p.gridRows * p.gridCols > 1 || p.lead.some((n) => n > 1)}
            <form class="field go" onsubmit={goTo} novalidate>
              <label for="vw-go">Go to coordinate</label>
              <span class="step-row">
                <input id="vw-go" class="input mono" bind:value={goText} oninput={() => (goNote = null)} inputmode="numeric" autocomplete="off" spellcheck="false"
                  placeholder={tensor.shape.map((n) => n - 1).join(', ')} aria-invalid={goNote?.error ? 'true' : undefined} aria-describedby="vw-go-note" />
                <button type="submit" class="btn">Go</button>
              </span>
            </form>
          {/if}
        </div>
        <p class="xs {goNote?.error ? 'ferr' : 'muted'}" id="vw-go-note" role="status">{goNote?.text ?? ''}{#if !goNote && p.gridRows * p.gridCols > 1024}This tensor has {(p.gridRows * p.gridCols).toLocaleString()} tiles. Go to a coordinate, or move one tile at a time.{/if}</p>
          {#if tiles && tiles.length > 1}
            <div class="overview" bind:this={overview} aria-hidden="true" tabindex="-1" style:grid-template-columns="repeat({p.gridCols}, 16px)" title="Tiles of this slice. Filled tiles were read; the shade is their largest absolute value.">
              {#each tiles as t (`${t.tr}-${t.tc}`)}
                <button
                  type="button"
                  tabindex="-1"
                  aria-label="Tile {t.tr + 1}, {t.tc + 1}"
                  class="ot {t.state}"
                  class:cur={t.tr === tr && t.tc === tc}
                  style:--fill={t.absMax !== null && tilesMax > 0 ? `${Math.round(25 + 75 * (t.absMax / tilesMax))}%` : '0%'}
                  onclick={() => openTile(t.tr, t.tc)}
                ></button>
              {/each}
            </div>
          {/if}

        {#if tileJobFound}
          <div class="row" role="status">
            <a bind:this={tileLink} href="#/jobs/{encodeURIComponent(tileJobFound.id)}" onclick={(event) => guardReadLink(event, tileLauncher)}>Tile read job</a>
            <JobState job={tileJobFound} />
          </div>
        {/if}
        {#if tileError}<p class="note bad" role="alert">{tileError}</p><WeightFix job={tileJobFound} />{/if}
        {#if reads.replayed && acceptedReadMode === 'tile'}
          <SubmitStatus s={reads} />
        {/if}
        {#if !tileJobFound || tileError}
          <div class="row">
            <button type="button" class="btn small" onclick={readCurrentTile} disabled={reads.busy || otherTileActive}>{tileError ? 'Read tile again' : 'Read tile'}</button>
            <span class="hint">This queues a <code>weight_inspect</code> job on {sourceHost}.</span>
          </div>
          {#if otherTileActive}<p class="hint" role="status">Wait for the previous tile read to finish.</p>{/if}
        {/if}
        {#if tileOk}
          <div class="tile">
            <HeatGrid
              tile={tileOk}
              pending={pendingHere}
              bind:selected
              bind:focusKey
              {selectable}
              onnudge={nudge}
              onreset={reset}
              {onundo}
              label="Stored values of {tensor.name}{canChange ? (mode === 'manual' ? ', select cells to edit' : ', select weights to tune') : ', read-only'}"
            />
            <div class="scale xs" aria-label="Colour scale from {short(-tileOk.absMax)} to {short(tileOk.absMax)}, this tile only">
              <span class="num">{short(-tileOk.absMax)}</span>
              <span class="bar" style:background={legend(scheme)}></span>
              <span class="num">{short(tileOk.absMax)}</span>
              <span class="muted">this tile only · <span class="mark" aria-hidden="true"></span> edited</span>
            </div>
          </div>
        {/if}
      </section>

      <!-- 3. Edit or tune -->
      {#if canChange}<section class="step" aria-labelledby="vw-edit-h">
        <div class="row between">
          <h3 class="h" id="vw-edit-h" tabindex="-1">3. {mode === 'manual' ? 'Change values' : 'Tune selected weights'}</h3>
          <div class="row">
            {#if mode === 'manual' && history.last}<button type="button" class="btn small" aria-label="Undo: {history.last}" title="Undo: {history.last}" onclick={() => focusAfterRemoval(onundo, () => document.getElementById('vw-edit-h'))}>Undo</button>{/if}
            <button type="button" class="btn ghost small" disabled={!tileOk} onclick={selectTile}>Select whole tile</button>
            <button type="button" class="btn ghost small" disabled={!selected.size} onclick={() => (selected = new Set())}>Clear selection</button>
          </div>
        </div>
        <p class="xs muted" aria-live="polite">
          {selected.size} {selected.size === 1 ? 'cell' : 'cells'} selected{#if outside}, {outside === selected.size ? 'all' : outside.toLocaleString()} outside this tile{/if}{#if focusKey && focusBefore !== undefined}{' · '}focus <span class="mono">{coord(focusKey.split(',').map(Number))}</span> stored <span class="mono">{exact(focusBefore)}</span>{#if focusAfter !== undefined}{' → '}<span class="mono">{exact(focusAfter)}</span>{/if}{/if}.
          Click or drag to select; Shift and Ctrl add; on a touch screen, tap to add or remove. In the grid, + and − nudge, Delete resets.
        </p>

        {#if mode === 'manual'}
          {#if overRoom}<p class="note warn small" id="vw-room" role="status">These cells need {plural(newCells, 'new edit')}, and the proposal has room for {room} of {MAX_EDITS}. Select fewer cells.</p>{/if}
          {#if !float}
            <p class="small">Each button requests the next decoded value above or below the original. The block scale stays fixed.</p>
            <div class="row" role="group" aria-label="Packed code levels">
              {#each ['lower','upper'] as direction}
                {@const dir = direction as keyof Neighbors}
                {@const target = focusKey && levels.get(`${tensor.name}|${focusKey}`)?.[dir]}
                <button type="button" class="btn small" disabled={!tileOk?.steps || overRoom || !sel.some(c => levels.get(`${tensor.name}|${c.key}`)?.[dir] != null)} onclick={() => neighbor(dir)}>{dir === 'lower' ? 'Lower' : 'Higher'} level{#if sel.length === 1 && typeof target === 'number'}: {exact(target)}{/if}</button>
              {/each}
              <button type="button" class="btn ghost small" disabled={!sel.length} onclick={reset}>Reset</button>
            </div>
          {:else}
          <div class="ctl">
            <div class="group" role="group" aria-label="Nudge selected cells by stored steps">
              <span class="glabel xs muted">Nudge</span>
              <div class="row nudges">
                <button type="button" class="btn small" disabled={!canEdit} onclick={() => nudge(-10)} aria-label="Lower by 10 stored steps">−10</button>
                <button type="button" class="btn small" disabled={!canEdit} onclick={() => nudge(-1)} aria-label="Lower by 1 stored step">−1</button>
                <button type="button" class="btn small" disabled={!canEdit} onclick={() => nudge(1)} aria-label="Raise by 1 stored step">+1</button>
                <button type="button" class="btn small" disabled={!canEdit} onclick={() => nudge(10)} aria-label="Raise by 10 stored steps">+10</button>
                <button type="button" class="btn ghost small" disabled={!sel.length} onclick={reset}>Reset</button>
              </div>
              <span class="xs muted">One step is the next value that {tensor.dtype} can store.</span>
            </div>
            <div class="group slider">
              <label class="glabel xs muted" for="vw-slide">Shift from stored value</label>
              <input
                id="vw-slide"
                type="range"
                min={-R}
                max={R}
                step={R / 100}
                value={slide}
                disabled={!canEdit}
                aria-valuetext="{signed(Number(slide.toPrecision(3)))}"
                oninput={(e) => onSlide(Number(e.currentTarget.value))}
                onchange={() => (move = {})}
              />
              <div class="row between xs">
                <span class="num mono">{signed(Number(slide.toPrecision(3)))}{#if focusBefore} <span class="muted">({percent(relChange(focusBefore, focusBefore + slide))})</span>{/if}</span>
                <span class="segmented" role="radiogroup" aria-label="Slider range">
                  {#each ranges as r, i (i)}
                    <label class:on={rangeIdx === i}><input type="radio" name="vw-range" value={i} bind:group={rangeIdx} />±{short(r)}</label>
                  {/each}
                </span>
              </div>
            </div>
          </div>
          <details class="disclosure">
            <summary>Exact value</summary>
            <div class="row pad">
              <label class="sr-only" for="vw-exact">Exact value or change</label>
              <input id="vw-exact" class="input mono" bind:value={exactText} inputmode="decimal" autocomplete="off" spellcheck="false" placeholder="0.125" aria-invalid={!!exactText.trim() && !exactParsed.ok} />
              <button type="button" class="btn small" disabled={!canEdit || !exactParsed.ok} onclick={() => exactParsed.ok && apply('set to value', () => roundTo(float!, exactParsed.value), () => exactParsed.ok ? exactParsed.value : NaN)}>Set to value</button>
              <button type="button" class="btn small" disabled={!canEdit || !exactParsed.ok} onclick={() => exactParsed.ok && apply('add to stored value', (before) => roundTo(float!, before + exactParsed.value), (before) => exactParsed.ok ? before + exactParsed.value : NaN)}>Add to stored value</button>
              {#if exactText.trim() && !exactParsed.ok}<span class="xs ferr">{exactParsed.error}</span>{/if}
            </div>
          </details>
          {/if}
          {#if notice}<p class="note warn small" role="status">{notice}</p>{/if}
        {:else}
          {#if tensor.shape.length !== 2}<p class="note warn small">Automatic tuning works on rank-2 tensors only. Open a matrix such as <span class="mono">ffn_down.weight</span>.</p>{/if}
          {#if !float}<div class="row"><button type="button" class="btn small" disabled={!nearCap} onclick={() => maxText = String(nearCap)}>Use adjacent-level limit</button><span class="xs muted">{nearCap ? `Largest adjacent change in this selection: ${exact(nearCap)}.` : 'Select cells with another decoded level.'}</span></div>{/if}
          <div class="grid-2">
            <div class="group slider">
              <label class="glabel xs muted" for="vw-max">Largest change per weight</label>
              <input id="vw-max" type="range" min="0" max={MAX_STEPS} step="1" bind:value={maxIdx} disabled={!!maxText.trim()} aria-valuetext={String(maxFromSlider(maxIdx))} />
              <span class="xs num mono">{maxUpdate.ok ? exact(maxUpdate.value) : '—'}</span>
            </div>
            <div class="field">
              <label for="vw-max-x">Exact limit (optional)</label>
              <input id="vw-max-x" class="input mono" bind:value={maxText} inputmode="decimal" autocomplete="off" spellcheck="false" placeholder={String(maxFromSlider(maxIdx))} aria-invalid={!maxUpdate.ok} />
            </div>
          </div>
        {/if}
      </section>
      {/if}
    {/if}

    {#if canChange && mode === 'auto' && tensor}
      <section class="step">
        <SubmitStatus s={tuneSub} />
        <Submit blockers={tuneBlockers} busy={tuneSub.busy} onclick={tune}>Tune {selected.size || ''} selected {selected.size === 1 ? 'weight' : 'weights'}</Submit>
      </section>
    {/if}
  </div>
{/if}

<style>
  .ve {
    gap: var(--s-5);
  }
  .step {
    display: flex;
    flex-direction: column;
    gap: var(--s-3);
    min-width: 0;
  }
  .step + .step {
    padding-top: var(--s-4);
    border-top: 1px solid var(--line-soft);
  }
  .h {
    margin: 0;
    font-size: var(--fs-md);
    font-weight: 600;
  }
  .h:focus {
    outline: none;
  }
  /* Keep headings clear of the sticky top bar when scrolled into view. */
  .step {
    scroll-margin-top: 72px;
  }
  .h {
    scroll-margin-top: 72px;
  }
  .removed {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
  }
  .removed pre {
    max-height: 12em;
    overflow: auto;
    margin: var(--s-2) 0 0;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
  .tn {
    font-weight: 500;
    font-size: var(--fs-sm);
    margin-left: 6px;
  }
  .between {
    justify-content: space-between;
  }
  .nav {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    gap: var(--s-3);
  }
  .nav select,
  .nav input {
    min-width: 7rem;
  }
  .step-row {
    display: flex;
    align-items: center;
    gap: var(--s-1);
  }
  .lab {
    font-size: var(--fs-sm);
    font-weight: 500;
    color: var(--text-2);
  }
  .arrow {
    min-width: 36px;
    padding: 0;
  }
  output {
    padding: 0 var(--s-2);
    white-space: nowrap;
  }
  .go .input {
    width: 11rem;
  }
  /* A wide tensor has more tiles than the page has room for: scroll here. */
  .overview {
    display: grid;
    gap: 2px;
    width: max-content;
    max-width: 100%;
    max-height: 160px;
    overflow: auto;
    position: relative;
    padding: 4px;
    border: 1px solid var(--line-soft);
    border-radius: var(--r-sm);
  }
  .ot {
    width: 16px;
    height: 16px;
    padding: 0;
    border: 1px solid var(--line);
    border-radius: 2px;
    cursor: pointer;
    background: repeating-linear-gradient(45deg, transparent, transparent 2px, var(--line-soft) 2px, var(--line-soft) 4px);
  }
  .ot.read {
    background: color-mix(in srgb, var(--accent) var(--fill), var(--surface));
  }
  .ot.active {
    border-color: var(--info);
  }
  .ot.failed {
    border-color: var(--bad);
  }
  .ot.cur {
    outline: 2px solid var(--text);
    outline-offset: 1px;
  }
  .tile {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
    min-width: 0;
  }
  .scale {
    display: flex;
    align-items: center;
    gap: var(--s-2);
    flex-wrap: wrap;
  }
  .bar {
    width: 140px;
    height: 8px;
    border-radius: var(--r-pill);
  }
  .mark {
    display: inline-block;
    border-style: solid;
    border-width: 0 7px 7px 0;
    border-color: transparent var(--text) transparent transparent;
    vertical-align: middle;
  }
  .ctl {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr);
    gap: var(--s-4) var(--s-5);
    align-items: start;
  }
  .group {
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
  }
  .glabel {
    font-weight: 600;
  }
  .nudges .btn {
    min-width: 2.75rem;
  }
  .slider input[type='range'] {
    width: 100%;
    accent-color: var(--accent);
  }
  .pad {
    padding-top: var(--s-3);
  }
  .pad .input {
    width: 12rem;
  }
  .ferr {
    color: var(--bad);
  }
  @media (max-width: 640px) {
    .ctl {
      grid-template-columns: minmax(0, 1fr);
    }
  }
</style>
