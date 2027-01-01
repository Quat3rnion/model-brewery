<script lang="ts">
  // Edit sessions: scratch revisions that agents or operators make, as a
  // lineage tree with provenance, checks, diffs and the operator approval.
  // The list polls GET /api/scratch so an agent's edit loop shows live.
  import { api, errorText } from '../lib/api';
  import { brewery } from '../lib/store.svelte';
  import { DetailFocus } from '../lib/detail.svelte';
  import { focusWhenRemoved } from '../lib/focus';
  import { hashParam, route } from '../lib/route.svelte';
  import { formatBytes, formatTime, modelLabel, newestFirst, shortHash } from '../lib/format';
  import { JobHistory } from '../lib/job-history.svelte';
  import OlderJobs from '../components/OlderJobs.svelte';
  import { feed } from '../lib/feed';
  import { keyed } from '../lib/keyed.svelte';
  import { Poller } from '../lib/poller';
  import { obj } from '../lib/reports';
  import { reuse } from '../lib/reuse';
  import { discardBlock, editFields, formatSteps, methodLabel, parseScratchList, publishedLineage } from '../lib/scratch';
  import {
    approvalState,
    scratchState,
    checkRows,
    flatten,
    fmt,
    lineage,
    traceDiffQuery,
    type ScratchRevision,
  } from '../lib/weightspace';
  import Badge from '../components/Badge.svelte';
  import JobLink from '../components/JobLink.svelte';
  import CheckMetrics from '../components/trace/CheckMetrics.svelte';
  import RegisteredMarker from '../components/trace/RegisteredMarker.svelte';
  import RunChecks from '../components/trace/RunChecks.svelte';
  import RotationSearch from '../components/trace/RotationSearch.svelte';
  import JudgeAnswers from '../components/trace/JudgeAnswers.svelte';
  import RotateNeurons from '../components/trace/RotateNeurons.svelte';
  import RotationLists from '../components/trace/RotationLists.svelte';
  import LoraExportPanel from '../components/trace/LoraExportPanel.svelte';
  import type { RotationList } from '../lib/contract.gen';
  import DiscardFiles from '../components/trace/DiscardFiles.svelte';
  import DiscardRevision from '../components/trace/DiscardRevision.svelte';
  import LineageTree from '../components/trace/LineageTree.svelte';
  import ApproveScratch from '../components/trace/ApproveScratch.svelte';
  import TokenLossDiff from '../components/trace/TokenLossDiff.svelte';
  import WeightHealth from '../components/spectra/WeightHealth.svelte';
  import OpenCrosscoder from '../components/crosscoder/OpenCrosscoder.svelte';
  import BehaviorChecks from '../components/abliteration/BehaviorChecks.svelte';

  const POLL_MS = 3000;
  const models = $derived(brewery.state?.models ?? []);
  const traceHistory = new JobHistory(() => [{ kind: 'trace', state: 'succeeded' }]);
  const traces = $derived(newestFirst(traceHistory.jobs.filter((j) => j.kind === 'trace' && j.state === 'succeeded')));

  let list = $state.raw<ScratchRevision[] | null>(null);
  let unreadable = $state<string[]>([]);
  let listError = $state<string | null>(null);
  let updated = $state<Date | null>(null);
  let seen = new Set<string>();
  let fresh = $state.raw<Set<string>>(new Set());
  /** What changed in the list. Screen readers read it, so it must not change on each poll. */
  let news = $state('');

  const poll = new Poller<unknown>({
    load: feed.follow('scratch', (signal) => api.scratch(signal)),
    done: (raw) => {
      if (raw === null) {
        updated = new Date();
        return;
      }
      const read = parseScratchList(raw);
      const next = read.rows;
      // Mark revisions that appeared after the first load, so new agent steps stand out.
      if (list !== null) {
        const added = next.filter((r) => !seen.has(r.id)).map((r) => r.id);
        const waited = new Set(list.filter((r) => r.state === 'publish_requested').map((r) => r.id));
        const asked = next.filter((r) => r.state === 'publish_requested' && !waited.has(r.id)).map((r) => r.id);
        const names = (ids: string[]) => ids.map((id) => id.slice(0, 8)).join(', ');
        const text = [added.length && `New: ${names(added)}.`, asked.length && `Waits for approval: ${names(asked)}.`].filter(Boolean).join(' ');
        if (text) news = text;
        if (added.length) fresh = new Set([...fresh, ...added]);
      }
      seen = new Set(next.map((r) => r.id));
      list = reuse(list, next);
      unreadable = read.unreadable;
      listError = null;
      updated = new Date();
    },
    failed: (e) => { listError = errorText(e); },
    every: () => POLL_MS,
  });
  $effect(() => {
    poll.start();
    return () => poll.stop();
  });

  const forest = $derived(lineage(list ?? []));
  const all = $derived(forest.flatMap((t) => flatten(t.nodes)));
  const allRevisions = $derived(all.map((n) => n.rev));
  const chained = $derived(all.some((n) => n.children.length));
  const pending = $derived(all.filter((n) => n.rev.state === 'publish_requested').length);

  const selectedId = $derived(hashParam(route.hash, 'rev'));
  const stepHistory = new JobHistory(() => selectedId
    ? ['scratch_gguf', 'scratch_checks', 'scratch_hgn_checks'].map((kind) => ({ kind, input_id: selectedId })) : []);
  const jobs = $derived(stepHistory.jobs);
  let heading: HTMLElement | undefined = $state();
  const detailFocus = new DetailFocus(() => selectedId, () => heading);
  const selected = $derived(all.find((n) => n.rev.id === selectedId)?.rev ?? null);
  const byId = $derived(new Map(all.map((n) => [n.rev.id, n.rev])));
  const sourceName = (id: string) => {
    const m = models.find((x) => x.id === id);
    return m ? modelLabel(m) : id;
  };
  const nameOf = (id: string) => (byId.has(id) ? `scratch ${id.slice(0, 8)}` : sourceName(id));
  const published = $derived(publishedLineage(list ?? []));
  // The controller measures a revision only with a private GGUF file of both sides.
  // A copy has the weights of its parent. For Heretic it can use a copy of the source.
  const measurable = $derived(!!selected?.gguf && (selected.sha256 === selected.provenance.parent_sha256
    || !!byId.get(selected.provenance.parent_id)?.gguf || !!selected.provenance.heretic));
  const parentLabel = (r: ScratchRevision) => (byId.has(r.provenance.parent_id) ? `scratch ${r.provenance.parent_id.slice(0, 8)}` : sourceName(r.provenance.parent_id));

  // ---- Rotation lists ----
  // The panel of this page changes them, so there is no poll.
  let rotations = $state.raw<RotationList[] | null>(null);
  let rotationError = $state<string | null>(null);
  async function loadRotations() {
    try {
      rotations = (await api.rotationLists()).rotation_lists;
      rotationError = null;
    } catch (e) {
      rotationError = errorText(e);
    }
  }
  void loadRotations();

  /** A scored list to show in Rotate neurons. */
  let picked = $state.raw<{ id: string } | null>(null);
  async function review(id: string) {
    await loadRotations();
    picked = { id };
  }

  // ---- Diffs of the selected revision against its parent (GET only) ----
  // Each result keeps the revision and check bundle it is for. A reply that
  // arrives after the selection changed is dropped.
  const DIFF_PAGE = 100;
  type DiffKind = 'tensors' | 'behavior';
  let diffs = $state.raw<{ key: string; rows: Partial<Record<DiffKind, Record<string, unknown>[]>> }>({ key: '', rows: {} });
  let diffBusy = $state<'' | DiffKind>('');
  let diffError = $state<string | null>(null);
  let tensorLimit = $state(DIFF_PAGE);
  let diffRequest: AbortController | undefined;
  const diffKey = $derived(selected ? `${selected.id}\u0000${selected.sha256}\u0000${selected.check_bundle?.id ?? ''}` : '');
  keyed(() => diffKey, (key) => {
    diffs = { key, rows: {} };
    diffBusy = '';
    diffError = null;
    tensorLimit = DIFF_PAGE;
    return () => diffRequest?.abort();
  });
  async function runDiff(kind: DiffKind) {
    if (!selected || diffBusy) return;
    const key = diffKey;
    const a = selected.provenance.parent_id, b = selected.id;
    const request = new AbortController();
    diffRequest = request;
    diffBusy = kind;
    diffError = null;
    try {
      const reply = obj(await api.diff(kind, new URLSearchParams({ a, b }).toString(), request.signal));
      if (key !== diffKey) return;
      if (reply?.a !== a || reply.b !== b) throw new Error('The controller returned a comparison of other revisions.');
      const rows = kind === 'tensors' ? reply.tensors : reply.metrics;
      diffs = { key, rows: { ...diffs.rows, [kind]: Array.isArray(rows) ? rows.map(obj).filter((row) => !!row) : [] } };
    } catch (e) {
      if (key === diffKey) diffError = errorText(e);
    } finally {
      if (key === diffKey) diffBusy = '';
    }
  }
  const tensorRows = $derived(diffs.key === diffKey ? diffs.rows.tensors : undefined);
  const shownTensorRows = $derived(tensorRows ? tensorRows.slice(0, tensorLimit) : undefined);
  const metricRows = $derived(diffs.key === diffKey ? diffs.rows.behavior : undefined);
  const FLAG: Record<string, { label: string; tone: 'ok' | 'bad' | 'warn' | 'info' | 'muted' }> = {
    unchanged: { label: 'Unchanged', tone: 'muted' },
    missing: { label: 'Missing', tone: 'warn' },
    within_threshold: { label: 'Within threshold', tone: 'muted' },
    improved: { label: 'Improved', tone: 'ok' },
    regressed: { label: 'Regressed', tone: 'bad' },
    changed: { label: 'Changed', tone: 'info' },
  };

  // ---- Trace diff ----
  let ta = $state('');
  let tb = $state('');
  /** Counted from 1, as in Trace. The controller counts from 0. */
  let tPrompt = $state(1);
  let tLayer = $state('');
  let traceDiff = $state.raw<Record<string, unknown> | null>(null);
  let traceBusy = $state(false);
  let traceError = $state<string | null>(null);
  let activationLimit = $state(DIFF_PAGE);
  let logitLimit = $state(DIFF_PAGE);
  const traceBlock = $derived(!ta || !tb ? 'Select two traces.' : ta === tb ? 'Select two different traces.' : !Number.isInteger(tPrompt) || tPrompt < 1 || tPrompt > 4 ? 'The prompt must be 1 to 4.' : tLayer.trim() && !/^\d{1,4}$/.test(tLayer.trim()) ? 'The layer must be a whole number.' : '');
  let traceRequest: AbortController | undefined;
  keyed(() => JSON.stringify([ta, tb, tPrompt, tLayer.trim()]), () => {
    // A result is for the exact inputs that produced it.
    traceDiff = null;
    traceError = null;
    traceBusy = false;
    activationLimit = DIFF_PAGE;
    logitLimit = DIFF_PAGE;
    return () => traceRequest?.abort();
  });
  async function runTraceDiff() {
    if (traceBusy) return;
    const request = new AbortController();
    traceRequest = request;
    traceBusy = true;
    traceError = null;
    traceDiff = null;
    const [a, b] = [ta, tb];
    try {
      const reply = obj(await api.diff('traces', traceDiffQuery(a, b, tPrompt - 1, tLayer), request.signal));
      if (request.signal.aborted) return;
      if (reply?.a !== a || reply.b !== b) throw new Error('The controller returned a comparison of other traces.');
      traceDiff = reply;
    } catch (e) {
      if (!request.signal.aborted) traceError = errorText(e);
    } finally {
      if (!request.signal.aborted) traceBusy = false;
    }
  }
  const activations = $derived((traceDiff?.activations as Record<string, unknown>[] | undefined) ?? []);
  const shownActivations = $derived(activations.slice(0, activationLimit));
  const logitShifts = $derived([...((traceDiff?.logit_lens as Record<string, unknown>[] | undefined) ?? []), ...((traceDiff?.model_logits as Record<string, unknown>[] | undefined) ?? [])]);
  const shownLogitShifts = $derived(logitShifts.slice(0, logitLimit));

  // ---- Approval and discard ----
  /** The revision in the approval dialog. The dialog stays open when the revision changes under it. */
  let reviewing = $state.raw<ScratchRevision | null>(null);
  let discarded = $state.raw<ScratchRevision | null>(null);
  let noteElement: HTMLElement | undefined = $state();
  let discardedElement: HTMLElement | undefined = $state();
  /** Focus target when a control of the revision goes away. */
  const afterAction = () => noteElement ?? discardedElement ?? heading;
  function wasDiscarded(r: ScratchRevision) {
    discarded = r;
    list = (list ?? []).filter((x) => x.id !== r.id);
    void poll.refresh();
  }
  function approved(r: ScratchRevision) {
    list = (list ?? []).map((x) => (x.id === r.id ? r : x));
    approvedNote = r.library_model_id ? `Approved. Library entry ${r.library_model_id}. It is not release-qualified and not deployed.` : 'Approved.';
    void brewery.refresh();
  }
  let approvedNote = $state<string | null>(null);
  keyed(() => selectedId, () => { approvedNote = null; });
  const traceLabel = (id: string) => {
    const j = traces.find((x) => x.id === id);
    return j ? `${id.slice(0, 8)} · ${sourceName(j.input_ids[0])} · ${formatTime(j.created_at)}` : id;
  };
  const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;
  const vec = (v: unknown) => (Array.isArray(v) ? `[${v.join(', ')}]` : '—');
</script>

<div class="stack">
  <div class="head">
    <h1 tabindex="-1">Edit sessions</h1>
    <p class="muted small">
      Scratch revisions are SafeTensors models. An edit makes a child with a reversible delta. A compiled program has no parent. Only an operator can approve a publish request here. A scratch revision is not release-qualified.
    </p>
  </div>

  <!-- The clock is outside the live region: it changes on each poll. -->
  <div class="xs muted status">
    {#if updated}<p>Updates every {POLL_MS / 1000} seconds. Last update {updated.toLocaleTimeString()}.{#if pending}{` ${pending} publish ${pending === 1 ? 'request waits' : 'requests wait'} for approval.`}{/if}</p>
    {:else if !listError}<p>Loading…</p>{/if}
    <p aria-live="polite" class:sr-only={!listError}>{#if listError}<span class="err">Could not read scratch revisions: {listError}</span>{:else}{news}{/if}</p>
  </div>
  {#if unreadable.length}
    <p class="note warn small break">{plural(unreadable.length, 'scratch revision')} cannot be shown, because the record has an unknown shape: {unreadable.join(', ')}.</p>
  {/if}

  <div class="layout">
    <section class="panel tree-panel" aria-labelledby="ed-tree-h">
      <header><h2 id="ed-tree-h">Lineage</h2><span class="xs muted">{all.length} revisions</span></header>
      <div class="body">
        {#if list && !forest.length}
          <p class="empty">No scratch revisions. An agent or the API creates them from a SafeTensors model.</p>
        {/if}
        {#if chained}<p class="xs muted tree-hint">Each revision is a child of the one above it. A new level starts where a revision has two or more children.</p>{/if}
        <LineageTree {forest} {selectedId} {fresh} {sourceName} onpick={detailFocus.pick} />
      </div>
    </section>

    <section class="panel detail" aria-labelledby="ed-rev-h">
      {#if !selected}
        <header><h2 id="ed-rev-h" tabindex="-1" bind:this={heading}>Revision</h2></header>
        {#if discarded && discarded.id === selectedId}
          <div class="body">
            <p class="note info small" role="status" tabindex="-1" bind:this={discardedElement}>
              You discarded revision <span class="mono">{discarded.id.slice(0, 8)}</span>.
              {#if byId.has(discarded.provenance.parent_id)}<a href="#/edits?rev={encodeURIComponent(discarded.provenance.parent_id)}">Open its parent</a>{:else}Select another revision in the lineage.{/if}
            </p>
          </div>
        {:else}
          <p class="empty">{selectedId && list ? 'This revision is not in the list. An operator or an agent discarded it, or the link is wrong.' : 'Select a revision in the lineage.'}</p>
        {/if}
      {:else}
        {@const st = scratchState(selected)}
        {@const removed = selected.files_discarded_at_ms !== undefined}
        {@const p = selected.provenance}
        {@const program = p.compiled_program}
        {@const steps = formatSteps(selected)}
        {@const fields = editFields(selected, nameOf)}
        {@const conversion = newestFirst(jobs.filter((j) => j.kind === 'scratch_gguf' && j.input_ids[0] === selectedId))[0]}
        {@const workerChecks = newestFirst(jobs.filter((j) => (j.kind === 'scratch_checks' && j.input_ids[3] === selectedId)
          || (j.kind === 'scratch_hgn_checks' && j.input_ids[1] === selectedId)))[0]}
        <header>
          <h2 id="ed-rev-h" tabindex="-1" bind:this={heading}>Revision <span class="mono">{selected.id.slice(0, 8)}</span></h2>
          <div class="row"><Badge tone={st.tone} label={st.label} /><Badge tone="warn" label="Not release-qualified" /></div>
        </header>
        <div class="body stack">
          {#if approvedNote}<p class="note info small break" role="status" tabindex="-1" bind:this={noteElement}>{approvedNote}</p>{/if}
          {#if steps.note}<p class="note small">{steps.note}</p>{/if}
          <dl class="kv small">
            <dt>ID</dt><dd class="mono break">{selected.id}</dd>
            <dt>SHA-256</dt><dd class="mono break">{selected.sha256}</dd>
            {#if program}
              <dt>Parent</dt><dd>None</dd>
              <dt>Method</dt><dd>Compile program</dd>
              <dt>Program</dt><dd class="mono">{program.program}</dd>
              <dt>Config SHA-256</dt><dd class="mono break">{program.config_sha256}</dd>
            {:else}
              <dt>Parent</dt><dd class="break">{#if byId.has(p.parent_id)}<a href="#/edits?rev={encodeURIComponent(p.parent_id)}">{parentLabel(selected)}</a>{:else}{parentLabel(selected)}{/if} <span class="mono xs muted" title={p.parent_sha256}>{shortHash(p.parent_sha256)}</span></dd>
              <dt>Method</dt><dd>{methodLabel(p.method)}</dd>
            {/if}
            <dt>Worker</dt><dd class="mono">{p.worker}</dd>
            <dt>Tool</dt><dd class="mono break">{p.tool} {p.tool_version}</dd>
            <dt>Runtime</dt><dd class="mono break">{p.runtime_version}</dd>
            <dt>Created</dt><dd class="num">{formatTime(p.created_at_ms)}</dd>
            {#if selected.library_model_id}<dt>Library entry</dt><dd class="mono break">{selected.library_model_id}</dd>{/if}
          </dl>

          {#if fields.length}
            <div>
              <h3>Edit</h3>
              <dl class="kv small">
                {#each fields as f, i (i)}<dt>{f.label}</dt><dd class="break" class:mono={f.mono}>{f.value}</dd>{/each}
              </dl>
            </div>
          {/if}

          <div>
            <h3>Delta</h3>
            {#if program}
              <p class="small muted">No delta. This program has no parent.</p>
            {:else}
              <p class="small num break">{plural(selected.delta.changed_tensors, 'tensor')}, {formatBytes(selected.delta.changed_bytes)} changed, delta file {formatBytes(selected.delta.delta_bytes)} <span class="mono xs muted" title={selected.delta.delta_sha256}>{shortHash(selected.delta.delta_sha256)}</span></p>
            {/if}
          </div>

          <div>
            <h3>Checks</h3>
            {#if stepHistory.error}<OlderJobs history={stepHistory} what="jobs of this revision" />{/if}
            {#if !steps.checks}
              <p class="small muted">This format has no checks.</p>
            {:else if program}
              <p class="small muted">GGUF does not support this program.</p>
            {:else if selected.kind === 'scratch_hgn'}
              <p class="small muted">These checks read the stored HGN files on the source worker.</p>
            {:else if selected.gguf}
              <p class="small">Private GGUF: Ready <span class="mono xs muted" title={selected.gguf.sha256}>{shortHash(selected.gguf.sha256)}</span> · <JobLink id={selected.gguf.job_id} label="Conversion job" /></p>
            {:else if conversion}
              <p class="small">Private GGUF: <JobLink id={conversion.id} label={conversion.state} /></p>
            {:else}
              <p class="small muted">Private GGUF: Not converted</p>
            {/if}
            {#if workerChecks && workerChecks.id !== selected.check_bundle?.measured_job_id}
              <p class="small">Worker check job: <JobLink id={workerChecks.id} label={workerChecks.state} /></p>
            {/if}
            {#if !selected.check_bundle}
              {#if steps.checks}<p class="small muted">No check bundle.{selected.kind === 'scratch_hgn' ? ' An agent or the API runs these checks.' : ' An agent or an operator runs checks before a publish request.'}</p>{/if}
            {:else}
              {@const b = selected.check_bundle}
              <ul class="checklist">
                {#each checkRows(b, selected.kind === 'scratch_hgn') as c (c.name)}
                  <li><Badge tone={c.tone} label="{c.name}: {c.label}" />{#if c.reason}<span class="xs muted">{c.reason}</span>{/if}</li>
                {/each}
              </ul>
              {#if b.revision_sha256 === selected.sha256}
                {#if selected.kind === 'scratch'}<CheckMetrics bundle={b} />{/if}
                {#if b.registered_marker}<RegisteredMarker report={b.registered_marker} />{/if}
              {/if}
              {#if b.program_cases !== undefined}
                <p class="small">Exact program outputs: {b.program_cases}</p>
              {/if}
              <p class="xs muted">
                Bundle <span class="mono">{b.id.slice(0, 8)}</span>, {formatTime(b.created_at_ms)}.{#if b.revision_sha256 !== selected.sha256}{' '}<strong class="err">The bundle is for another hash.</strong>{/if}{#if b.acknowledged_at_ms}{` Acknowledged ${formatTime(b.acknowledged_at_ms)}.`}{/if}
              </p>
              {#if b.measured_job_id}
                <p class="small"><JobLink id={b.measured_job_id} label="Worker measurements" /></p>
              {/if}
              {#if b.job_refs.length}
                <p class="xs">Referenced jobs (not verified against this revision): {#each b.job_refs as j, i (j.job_id)}{i ? ', ' : ''}<JobLink id={j.job_id} label="{j.kind} ({j.role})" />{/each}</p>
              {/if}
              {#if b.behavior_direction && b.revision_sha256 === selected.sha256}
                <BehaviorChecks report={b.behavior_direction} />
              {/if}
              {#if b.hgn_stored && b.revision_sha256 === selected.sha256}
                {@const stored = b.hgn_stored}
                <details class="small">
                  <summary>Decoded writers ({Object.keys(stored.tensors).length})</summary>
                  <p class="xs muted">Limits: 10% component left, 10% relative error, and 5% shift for each random control. Each edited group needs a measurable drop. Parent component floor: 1e-6. Seed: {stored.seed}.</p>
                  <ul class="ops">
                    {#each Object.entries(stored.tensors) as [name, t] (name)}
                      <li>
                        <span class="mono">{name}</span>: {t.status === 'no_component' ? 'No measurable parent component' : t.status === 'passed' ? 'Passed' : 'Failed'};
                        {#if t.status !== 'no_component'}
                          {fmt(100 * t.leftover)}% left;
                          {#if t.max_expert_leftover !== undefined}worst expert {fmt(100 * t.max_expert_leftover)}% left;{/if}
                        {/if}
                        relative error {fmt(t.rel_error)};
                        controls {t.control_shifts.map((v) => `${fmt(100 * v)}%`).join(', ')}.
                      </li>
                    {/each}
                  </ul>
                </details>
                <details class="small">
                  <summary>CPU forward scores ({stored.prompts.length})</summary>
                  <ol class="ops">
                    {#each stored.prompts as prompt, i (i)}
                      <li>
                        {prompt.tokens} tokens; KL (parent to child) {fmt(prompt.kl_parent_child)};
                        top-1 {prompt.top1_agrees ? 'agrees' : 'differs'};
                        mean and max absolute logit delta {fmt(prompt.mean_abs_logit_delta)} and {fmt(prompt.max_abs_logit_delta)};
                        parent top-1 logit delta {fmt(prompt.parent_top1_logit_delta)}.
                      </li>
                    {/each}
                  </ol>
                </details>
              {/if}
            {/if}
          </div>

          {#if selected.state === 'scratch' && selected.kind === 'scratch'}
            {#key selected.id}<RunChecks rev={selected} {measurable} onchecked={() => void poll.refresh()} />{/key}
          {/if}

          {#if selected.state === 'scratch' && (selected.kind === 'scratch' || selected.kind === 'scratch_indexed_hf')}
            <!-- An indexed revision has its GGUF files on its editor: the controller names what is missing. -->
            {#key selected.id}<JudgeAnswers rev={selected} measurable={selected.kind === 'scratch_indexed_hf' || measurable} lists={rotations ?? []} onreview={(id) => void review(id)} />{/key}
            {#key selected.id}<RotationSearch rev={selected} onchanged={() => void poll.refresh()} />{/key}
          {/if}

          {#if selected.state === 'publish_requested'}
            {@const gate = approvalState(selected)}
            <div class="approval">
              <h3>Publish request</h3>
              <p class="small">An agent asks to publish this exact hash. Approval is an operator action. Agents cannot approve through MCP.</p>
              <div class="row">
                {#if !gate.can}<span class="xs muted" id="ed-gate">{gate.reason}</span>{/if}
                <button type="button" class="btn primary" disabled={!gate.can} aria-describedby={gate.can ? undefined : 'ed-gate'}
                  onclick={() => { reviewing = selected; }} {@attach focusWhenRemoved(afterAction)}>Approve publication…</button>
                {#key selected.id}<DiscardRevision rev={selected} block={discardBlock(selected, list ?? [])} ondiscarded={wasDiscarded} next={afterAction} />{/key}
              </div>
              <p class="xs muted">You cannot send a request back. To decline it, discard the revision.</p>
            </div>
          {/if}

          {#if removed && selected.files_removed_by}
            <p class="note info small">Files removed by campaign {selected.files_removed_by.slice(0, 8)} on {formatTime(selected.files_discarded_at_ms)}. The record stays. You cannot edit, check, judge or convert it.</p>
          {:else if removed}
            <p class="note info small">The files of this revision were removed on {formatTime(selected.files_discarded_at_ms)}. The record stays. You cannot edit, check or compare it.</p>
          {:else if published.has(selected.id)}
            {#key selected.id}<DiscardFiles rev={selected} ondiscarded={() => poll.refresh()} next={() => heading} />{/key}
          {/if}

          {#if steps.compare && !removed}
          <div class="diffs">
            <h3>Compare with the parent</h3>
            <div class="row">
              <button type="button" class="btn small" aria-disabled={diffBusy !== ''} aria-busy={diffBusy === 'tensors'} onclick={() => runDiff('tensors')}>{diffBusy === 'tensors' ? 'Reading…' : 'Tensor diff'}</button>
              <button type="button" class="btn small" disabled={p.method === 'copy'} aria-disabled={diffBusy !== ''} aria-busy={diffBusy === 'behavior'} onclick={() => runDiff('behavior')}>{diffBusy === 'behavior' ? 'Reading…' : 'Behavior diff'}</button>
            </div>
            {#key selected.check_bundle?.id}
              <TokenLossDiff parent={p.parent_id} child={selected.id} available={!!selected.check_bundle?.token_loss} />
            {/key}
            {#if diffError}<p class="note bad small" role="alert">{diffError}</p>{/if}
            {#if tensorRows}
              <p class="small muted">Tensor diff of <span class="mono">{selected.id.slice(0, 8)}</span> ({shortHash(selected.sha256)}) against {parentLabel(selected)}</p>
              {#if !tensorRows.length}
                <p class="empty">No tensor changed.</p>
              {:else}
                <div class="table-wrap">
                  <table class="data num stackable">
                    <caption class="sr-only">Changed tensors against the parent</caption>
                    <thead><tr><th scope="col">Tensor</th><th scope="col">Changed</th><th scope="col">Region</th><th scope="col">L2</th><th scope="col">L∞</th><th scope="col">Relative</th><th scope="col">Sample rank</th></tr></thead>
                    <tbody>
                      {#each shownTensorRows ?? [] as t (String(t.name))}
                        {@const bounds = obj(t.bounds)}
                        {@const lr = obj(t.low_rank)}
                        <tr>
                          <th scope="row" class="mono break">{String(t.name)} <span class="xs muted">{String(t.dtype)} {vec(t.shape)}</span></th>
                          <td data-label="Changed">{String(t.changed_elements)}</td>
                          <td data-label="Region" class="mono">{vec(bounds?.start)}–{vec(bounds?.end)}</td>
                          <td data-label="L2" title={String(t.l2)}>{fmt(t.l2)}</td>
                          <td data-label="L∞" title={String(t.linf)}>{fmt(t.linf)}</td>
                          <td data-label="Relative" title={String(t.relative_frobenius)}>{fmt(t.relative_frobenius)}</td>
                          <td data-label="Sample rank">{lr ? `${String(lr.sample_rank)} (${vec(lr.sample_shape)})` : '—'}</td>
                        </tr>
                      {/each}
                    </tbody>
                  </table>
                </div>
                {#if tensorRows.length > tensorLimit}
                  <div class="row">
                    <button type="button" class="btn small" onclick={() => { tensorLimit += DIFF_PAGE; }}>Show more ({(tensorRows.length - tensorLimit).toLocaleString()} remaining)</button>
                    <span class="xs muted num">Showing {shownTensorRows?.length.toLocaleString()} of {tensorRows.length.toLocaleString()} tensors.</span>
                  </div>
                {/if}
              {/if}
            {/if}
            {#if metricRows}
              <p class="small muted">Behavior diff of <span class="mono">{selected.id.slice(0, 8)}</span> ({shortHash(selected.sha256)}) against {parentLabel(selected)}</p>
              {#if !metricRows.length}
                <p class="empty">No behavior metrics.</p>
              {:else}
                <div class="table-wrap">
                  <table class="data num stackable">
                    <caption class="sr-only">Behavior metrics, parent and child</caption>
                    <thead><tr><th scope="col">Metric</th><th scope="col">Parent</th><th scope="col">Child</th><th scope="col">Change</th><th scope="col">Result</th></tr></thead>
                    <tbody>
                      {#each metricRows as m (String(m.name))}
                        {@const f = FLAG[String(m.flag)] ?? { label: String(m.flag), tone: 'muted' as const }}
                        <tr>
                          <th scope="row" class="mono break">{String(m.name)}</th>
                          <td data-label="Parent">{fmt(m.parent)}</td>
                          <td data-label="Child">{fmt(m.child)}</td>
                          <td data-label="Change">{fmt(m.delta)}</td>
                          <td data-label="Result"><Badge tone={f.tone} label={f.label} /></td>
                        </tr>
                      {/each}
                    </tbody>
                  </table>
                </div>
              {/if}
            {/if}
          </div>
          <OpenCrosscoder rev={selected.id} />
          {/if}
          {#if !removed}
            {#key selected.id}<RotateNeurons rev={selected} lists={rotations ?? []} {picked} onrotated={() => void poll.refresh()} />{/key}
            {#if formatSteps(selected).exportLora}
              {#key selected.id}<LoraExportPanel rev={selected} onexported={() => void poll.refresh()} />{/key}
            {/if}
          {/if}
          {#if selected.state === 'scratch' && !published.has(selected.id)}
            <div class="discard">
              <h3>Discard</h3>
              {#key selected.id}<DiscardRevision rev={selected} block={discardBlock(selected, list ?? [])} ondiscarded={wasDiscarded} next={afterAction} />{/key}
            </div>
          {/if}
        </div>
      {/if}
    </section>
  </div>

  {#if selected && selected.files_discarded_at_ms === undefined && formatSteps(selected).spectra}<WeightHealth rev={selected} revisions={allRevisions} />{/if}

  <RotationLists lists={rotations} {models} error={rotationError} onchanged={loadRotations} />

  <section class="panel" aria-labelledby="ed-td-h">
    <header><h2 id="ed-td-h">Trace diff</h2></header>
    <div class="body stack">
      <p class="small muted">Compare two finished traces with the same prompts, capture and tokens, for example the parent and the edited model. A is the baseline.</p>
      <div class="grid-2">
        <div class="field">
          <label for="ed-ta">Trace A</label>
          <select id="ed-ta" class="input" bind:value={ta}>
            <option value="">Select a trace</option>
            {#each traces as j (j.id)}<option value={j.id}>{traceLabel(j.id)}</option>{/each}
          </select>
        </div>
        <div class="field">
          <label for="ed-tb">Trace B</label>
          <select id="ed-tb" class="input" bind:value={tb}>
            <option value="">Select a trace</option>
            {#each traces as j (j.id)}<option value={j.id}>{traceLabel(j.id)}</option>{/each}
          </select>
        </div>
      </div>
      <OlderJobs history={traceHistory} what="traces" />
      <div class="grid-3">
        <div class="field">
          <label for="ed-tp">Prompt</label>
          <input id="ed-tp" class="input num" type="number" min="1" max="4" step="1" bind:value={tPrompt} inputmode="numeric" />
        </div>
        <div class="field">
          <label for="ed-tl">Layer <span class="muted">(optional)</span></label>
          <input id="ed-tl" class="input num" bind:value={tLayer} inputmode="numeric" autocomplete="off" aria-describedby="ed-tl-h" />
          <span class="hint" id="ed-tl-h">Use a layer if the full diff is too large.</span>
        </div>
      </div>
      <div class="row">
        <button type="button" class="btn primary" disabled={!!traceBlock} aria-disabled={traceBusy} aria-busy={traceBusy} aria-describedby={traceBlock ? 'ed-td-why' : undefined} onclick={runTraceDiff}>{traceBusy ? 'Comparing…' : 'Compare traces'}</button>
        {#if traceBlock}<span class="xs muted" id="ed-td-why">{traceBlock}</span>{/if}
      </div>
      {#if traceError}<p class="note bad small" role="alert">{traceError}</p>{/if}
      {#if traceDiff}
        <p class="xs muted break"><Badge tone="warn" label="Not release-qualified" /> A: {traceLabel(ta)}. B: {traceLabel(tb)}. Prompt {tPrompt}. {activations.length} activation rows, {logitShifts.length} logit rows.</p>
        {#if activations.length}
          <div class="table-wrap tall">
            <table class="data num stackable">
              <caption class="sr-only">Activation shifts from A to B</caption>
              <thead><tr><th scope="col">Layer</th><th scope="col">Role</th><th scope="col">Position</th><th scope="col">L2</th><th scope="col">L∞</th><th scope="col">Cosine</th></tr></thead>
              <tbody>
                {#each shownActivations as a, i (i)}
                  <tr>
                    <th scope="row">{String(a.layer)}</th>
                    <td data-label="Role" class="mono">{String(a.role)}</td>
                    <td data-label="Position">{String(a.position)}</td>
                    <td data-label="L2">{a.missing_a || a.missing_b ? `Missing in ${a.missing_a ? 'A' : 'B'}` : fmt(a.l2)}</td>
                    <td data-label="L∞">{fmt(a.linf)}</td>
                    <td data-label="Cosine">{fmt(a.cosine)}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
          {#if activations.length > activationLimit}
            <div class="row">
              <button type="button" class="btn small" onclick={() => { activationLimit += DIFF_PAGE; }}>Show more activation rows ({(activations.length - activationLimit).toLocaleString()} remaining)</button>
              <span class="xs muted num">Showing {shownActivations.length.toLocaleString()} of {activations.length.toLocaleString()} rows.</span>
            </div>
          {/if}
        {/if}
        {#if logitShifts.length}
          <div class="table-wrap tall">
            <table class="data num stackable">
              <caption class="sr-only">Top-k logit shifts from A to B</caption>
              <thead><tr><th scope="col">Layer</th><th scope="col">Position</th><th scope="col">Entered top-k</th><th scope="col">Left top-k</th><th scope="col">Shared</th><th scope="col">KL on shared</th></tr></thead>
              <tbody>
                {#each shownLogitShifts as l, i (i)}
                  <tr>
                    <th scope="row">{l.layer === null ? 'Model' : String(l.layer)}</th>
                    <td data-label="Position">{String(l.position)}</td>
                    <td data-label="Entered top-k" class="mono">{vec(l.entered)}</td>
                    <td data-label="Left top-k" class="mono">{vec(l.exited)}</td>
                    <td data-label="Shared">{String(l.shared_count)}</td>
                    <td data-label="KL on shared">{fmt(l.kl_a_to_b_shared)}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
          {#if logitShifts.length > logitLimit}
            <div class="row">
              <button type="button" class="btn small" onclick={() => { logitLimit += DIFF_PAGE; }}>Show more logit rows ({(logitShifts.length - logitLimit).toLocaleString()} remaining)</button>
              <span class="xs muted num">Showing {shownLogitShifts.length.toLocaleString()} of {logitShifts.length.toLocaleString()} rows.</span>
            </div>
          {/if}
          <p class="xs muted">KL is on the shared top-k token IDs only, not on the full vocabulary.</p>
        {/if}
      {/if}
    </div>
  </section>
</div>

{#if reviewing}
  <ApproveScratch rev={reviewing} live={byId.get(reviewing.id) ?? null} name={nameOf} onapproved={approved} onclose={() => { reviewing = null; }} next={afterAction} />
{/if}

<style>
  .head {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .err {
    color: var(--bad);
  }
  .layout {
    display: grid;
    grid-template-columns: minmax(260px, 1fr) minmax(0, 2fr);
    gap: var(--s-4);
    align-items: start;
  }
  @media (max-width: 960px) {
    .layout {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  h3 {
    font-size: var(--fs-md);
    font-weight: 600;
    margin-bottom: var(--s-1);
  }
  .kv {
    display: grid;
    grid-template-columns: minmax(96px, max-content) minmax(0, 1fr);
    gap: 4px var(--s-3);
    margin: 0;
  }
  .kv dt {
    color: var(--text-2);
  }
  .kv dd {
    margin: 0;
    min-width: 0;
  }
  .ops {
    margin: 0;
    padding-left: 1.4em;
    overflow-wrap: anywhere;
  }
  .checklist {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin: 0 0 var(--s-1);
    padding: 0;
    list-style: none;
  }
  .checklist li {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px var(--s-2);
  }
  .approval {
    padding: var(--s-3);
    border: 1px solid var(--warn-line);
    border-radius: var(--r-tile);
    background: linear-gradient(var(--warn-bg), var(--warn-bg)), var(--surface);
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
  }
  .status {
    margin-top: calc(-1 * var(--s-2));
  }
  .tree-hint {
    margin-bottom: var(--s-2);
  }
  h2:focus {
    outline: none;
  }
  .diffs {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
  }
  .tall {
    max-height: 420px;
  }
</style>
