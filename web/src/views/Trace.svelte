<script lang="ts">
  import { untrack } from 'svelte';
  import { api } from '../lib/api';
  import { brewery } from '../lib/store.svelte';
  import { hashParam, route } from '../lib/route.svelte';
  import { Submitter } from '../lib/submit.svelte';
  import { capability, formatBytes, formatTime, modelLabel, newestFirst } from '../lib/format';
  import { obj } from '../lib/reports';
  import { traceDraft } from '../lib/form-drafts.svelte';
  import { jobPrefill } from '../lib/job-prefill.svelte';
  import type { EligibilityEntry } from '../lib/types';
  import {
    MAX_PATCHES,
    MAX_PROMPTS,
    PATCH_ROLES,
    ROLE_LABELS,
    TRACE_ROLES,
    buildTraceJob,
    estimateTraceBytes,
    needsFullDump,
    parseIndexList,
    type PatchForm,
    type TraceRole,
  } from '../lib/weightspace';
  import ModelSelect from '../components/ModelSelect.svelte';
  import HostSelect from '../components/HostSelect.svelte';
  import WorkflowGate from '../components/WorkflowGate.svelte';
  import Submit from '../components/Submit.svelte';
  import SubmitStatus from '../components/SubmitStatus.svelte';
  import Advanced from '../components/Advanced.svelte';
  import JobState from '../components/JobState.svelte';
  import JobProgress from '../components/JobProgress.svelte';
  import CancelButton from '../components/CancelButton.svelte';
  import JobLink from '../components/JobLink.svelte';
  import SaeLibrary from '../components/trace/SaeLibrary.svelte';
  import TraceResults from '../components/trace/TraceResults.svelte';
  import LoadError from '../components/LoadError.svelte';
  import { JobHistory } from '../lib/job-history.svelte';
  import OlderJobs from '../components/OlderJobs.svelte';
  import { JobReader } from '../lib/job-reader.svelte';
  import { keyed } from '../lib/keyed.svelte';
  import { focusWhenRemoved } from '../lib/focus';

  const HGN_KINDS = ['hgn', 'hgn-v2'];
  const TRACE_KINDS = ['gguf', ...HGN_KINDS];
  const HGN_ROLES: TraceRole[] = ['l_out', 'final_norm'];
  const MIB = 1 << 20;
  const models = $derived(brewery.state?.models ?? []);
  const hosts = $derived(brewery.state?.hosts ?? []);
  const history = new JobHistory(() => [{ kind: 'trace' }]);
  const traces = $derived(newestFirst(history.jobs.filter((j) => j.kind === 'trace')));
  const RUNS = 20;
  let runLimit = $state(RUNS);
  const shownRuns = $derived(traces.slice(0, runLimit));
  let runCount = 0;
  const firstNewRun = () => document.getElementById(`${uid}-run-${Math.min(runCount, shownRuns.length - 1)}`);
  function olderRuns() {
    runCount = shownRuns.length;
    runLimit += RUNS;
    if (traces.length < runLimit && history.hasMore) void history.more();
  }

  // ---- Byte cap from Settings (GET only) ----
  let caps = $state({ default_byte_cap: 2 * MIB, max_byte_cap: 16 * MIB });
  $effect(() => {
    const ac = new AbortController();
    api
      .settings(ac.signal)
      .then((s) => {
        const t = obj(obj(s)?.trace);
        if (t && typeof t.default_byte_cap === 'number' && typeof t.max_byte_cap === 'number') caps = { default_byte_cap: t.default_byte_cap, max_byte_cap: t.max_byte_cap };
      })
      .catch(() => {});
    return () => ac.abort();
  });

  // ---- Saved interventions (W2). The list is optional: a failed read hides it. ----
  type Artifact = { id: string; name: string; model_id: string; latest_version: number };
  let artifacts = $state<Artifact[]>([]);
  $effect(() => {
    const ac = new AbortController();
    api
      .interventions(ac.signal)
      .then((list) => (artifacts = Array.isArray(list) ? (list as Artifact[]).filter((a) => a && typeof a.id === 'string') : []))
      .catch(() => (artifacts = []));
    return () => ac.abort();
  });

  // ---- Form (persisted in traceDraft across route switches) ----
  const draft = traceDraft;
  $effect(() => () => draft.flushSubmitted());
  $effect(() => {
    if (jobPrefill.pending?.target !== 'trace') return;
    const p = untrack(() => jobPrefill.take('trace'));
    if (!p) return;
    untrack(() => {
      draft.reset();
      if (p.model !== undefined) draft.model = p.model;
      if (p.host !== undefined) draft.host = p.host;
      if (p.prompts && p.prompts.length) draft.prompts = [...p.prompts];
      if (p.layers !== undefined) draft.layers = p.layers;
      if (p.roles && p.roles.length) draft.roles = [...p.roles];
      if (p.positions !== undefined) draft.positions = p.positions;
      if (p.topK !== undefined) draft.topK = p.topK;
      if (p.capMiB !== undefined) draft.capMiB = p.capMiB;
      if (p.fullDump !== undefined) draft.fullDump = p.fullDump;
      if (p.artifactId !== undefined) draft.artifactId = p.artifactId;
      if (p.artifactVersion !== undefined) draft.artifactVersion = p.artifactVersion;
      if (p.patches !== undefined) draft.patches = p.patches.map((x) => ({ ...x }));
      if (p.ablate !== undefined) draft.ablate = p.ablate;
      if (p.ablationLayer !== undefined) draft.ablationLayer = p.ablationLayer;
      if (p.ablationExpert !== undefined) draft.ablationExpert = p.ablationExpert;
      if (p.ablationPositions !== undefined) draft.ablationPositions = p.ablationPositions;
    });
  });

  const traceDecision = $derived.by((): EligibilityEntry | undefined => {
    if (!brewery.state || !hosts.length) return undefined;
    if (hosts.some((h) => h.capabilities?.trace !== false)) return { eligible: true, reasons: [] };
    return {
      eligible: false,
      reasons: hosts.map((h) => h.capability_reasons?.trace ?? {
        text: `${h.name ?? h.id}: ${h.reasons?.trace ?? 'Trace is not configured on this worker.'}`,
        fix_anchor: `#/settings/infrastructure?host=${encodeURIComponent(h.id)}&section=policy`,
      }),
    };
  });

  const hgn = $derived(HGN_KINDS.includes(models.find((m) => m.id === draft.model)?.kind ?? ''));
  const captureRoles = $derived(hgn ? draft.roles.filter((r) => HGN_ROLES.includes(r)) : draft.roles.filter((r) => r !== 'final_norm'));

  const modelArtifacts = $derived(artifacts.filter((a) => a.model_id === draft.model));
  const artifact = $derived(modelArtifacts.find((a) => a.id === draft.artifactId) ?? null);
  $effect(() => {
    if (draft.artifactId && !artifact) draft.artifactId = '';
  });
  $effect(() => {
    if (artifact && (draft.artifactVersion < 1 || draft.artifactVersion > artifact.latest_version)) draft.artifactVersion = artifact.latest_version;
  });
  const patchHistory = new JobHistory(() => draft.model ? [{ kind: 'trace', input_id: draft.model, state: 'succeeded' }] : []);
  const patchSources = $derived(newestFirst(patchHistory.jobs.filter((j) => j.kind === 'trace' && j.state === 'succeeded' && j.input_ids[0] === draft.model)));

  const parsedLayers = $derived(parseIndexList(draft.layers, 4096, true));
  const parsedPositions = $derived(parseIndexList(draft.positions, 4096));
  const effectiveHost = $derived(draft.host || models.find((m) => m.id === draft.model)?.host || '');

  const built = $derived(
    buildTraceJob({
      model: draft.model,
      host: draft.host,
      prompts: draft.prompts,
      layers: draft.layers,
      roles: captureRoles,
      positions: draft.positions,
      topK: draft.topK,
      byteCapMiB: draft.capMiB,
      maxByteCap: caps.max_byte_cap,
      fullDump: draft.fullDump,
      artifact: !hgn && artifact ? { id: artifact.id, version: draft.artifactVersion } : null,
      patches: hgn ? [] : draft.patches,
      ablation: !hgn && draft.ablate ? { layer: draft.ablationLayer, expert: draft.ablationExpert, positions: draft.ablationPositions } : undefined,
    }),
  );
  const blockers = $derived.by(() => {
    const out = [...built.blockers];
    if (effectiveHost) {
      const c = capability(hosts.find((h) => h.id === effectiveHost), 'trace');
      if (!c.allowed && c.reason) out.push(c.reason);
    }
    return out;
  });

  const nl = $derived(parsedLayers.ok ? parsedLayers.value.length : 0);
  const np = $derived(parsedPositions.ok ? parsedPositions.value.length : 0);
  const cap = $derived(draft.capMiB !== null && Number.isFinite(draft.capMiB) ? Math.round(draft.capMiB * MIB) : caps.default_byte_cap);
  const estimate = $derived(
    estimateTraceBytes({
      prompts: draft.prompts.length,
      layers: nl,
      positions: np,
      roles: captureRoles,
      topK: Number.isInteger(draft.topK) ? draft.topK : 0,
      hidden: hgn ? 4 * 2560 : draft.hidden,
      heads: draft.heads,
      keys: parsedPositions.ok && np ? parsedPositions.value[np - 1] + 1 : 1,
    }),
  );
  const ratio = $derived(cap > 0 ? estimate.bytes / cap : 0);
  const large = $derived(needsFullDump(nl, np, captureRoles.length));

  function toggleRole(r: TraceRole, on: boolean) {
    draft.submitted = false;
    draft.roles = on ? [...draft.roles, r] : draft.roles.filter((x) => x !== r);
  }
  function addPatch() {
    draft.submitted = false;
    draft.patches = [...draft.patches, { source: patchSources[0]?.id ?? '', prompt: 1, layer: parsedLayers.ok && parsedLayers.value.length ? String(parsedLayers.value[0]) : '0', role: 'l_out', positions: '0' }];
  }

  const advChanged = $derived(
    [
      draft.capMiB !== null ? `cap ${draft.capMiB} MiB` : '',
      draft.fullDump ? 'full dump' : '',
      artifact ? `intervention ${artifact.name} v${draft.artifactVersion}` : '',
      draft.patches.length ? `${draft.patches.length} ${draft.patches.length === 1 ? 'patch' : 'patches'}` : '',
    ].filter(Boolean),
  );

  const s = new Submitter('trace.queue');
  function submit(event: MouseEvent) {
    if (!built.job || blockers.length) return;
    const { canPresent } = route.capture();
    void s.submit(built.job, event, false, undefined, (job) => {
      draft.markSubmitted();
      if (canPresent()) location.hash = `#/trace?job=${encodeURIComponent(job.id)}`;
    });
  }

  // ---- Selected run (#/trace?job=<id>) ----
  const selectedId = $derived(hashParam(route.hash, 'job'));
  // Without an ID, open the newest run and keep it. A run that an agent queues
  // later must not replace the result that the operator reads.
  keyed(() => (selectedId === null ? traces[0]?.id ?? null : null), (id) => {
    if (id && route.view === 'trace') route.replaceQuery(`#/trace?job=${encodeURIComponent(id)}`);
  });
  $effect(() => brewery.want([selectedId]));
  const selected = $derived(brewery.jobs.find((j) => j.id === selectedId && j.kind === 'trace') ?? null);
  const lookup = $derived(!selectedId || !brewery.hasOlder || brewery.missing.has(selectedId) ? null
    : brewery.lookupErrors[selectedId] ? `Trace ${selectedId} could not be read: ${brewery.lookupErrors[selectedId]} The page tries again.`
    : brewery.jobs.some((j) => j.id === selectedId) ? null : `Reading trace ${selectedId}…`);
  const reader = new JobReader(() => selected?.state === 'succeeded' ? selected : null);
  const detail = $derived(reader.finished);
  /** Prompt texts of the selected run, in the order of the prompt numbers. */
  const promptTexts = $derived.by(() => {
    const many = detail?.options?.prompts;
    if (Array.isArray(many)) return many.map(String);
    return typeof detail?.prompt_text === 'string' ? [detail.prompt_text] : [];
  });
  const uid = $props.id();
</script>

<div class="stack">
  <div class="head">
    <h1 tabindex="-1">Trace</h1>
    <p class="muted small">
      Capture activations and logits for one GGUF or supported HGN model on the CPU. Traces do not generate text or change the model. Results are not release-qualified.
    </p>
  </div>

  <section class="panel" aria-labelledby="tr-new-h">
    <header><h2 id="tr-new-h">New trace</h2></header>
    <WorkflowGate workflow="compare" decision={traceDecision}>
    <div class="body stack" oninput={() => { draft.submitted = false; }} onchange={() => { draft.submitted = false; }}>
      <div class="grid-2">
        <ModelSelect bind:value={draft.model} kinds={TRACE_KINDS} label="Model" hint="A single-file GGUF or Qwen3.8 Flash Next v2 HGN in the Library." />
        <HostSelect bind:value={draft.host} kind="trace" label="Run on" optional optionalLabel="Host of the model" />
      </div>

      <fieldset class="group">
        <legend class="small">Prompts</legend>
        {#each draft.prompts as _, i (i)}
          <div class="field">
            <div class="prompt-head">
              <label for="{uid}-p{i}">Prompt {i + 1}</label>
              {#if draft.prompts.length > 1}
                <button type="button" class="btn ghost small" aria-label="Remove prompt {i + 1}" onclick={() => { draft.submitted = false; draft.prompts = draft.prompts.filter((__, k) => k !== i); }}>Remove</button>
              {/if}
            </div>
            <textarea id="{uid}-p{i}" class="input" rows="2" bind:value={draft.prompts[i]}></textarea>
          </div>
        {/each}
        <div class="row">
          <button type="button" class="btn small" disabled={draft.prompts.length >= MAX_PROMPTS} onclick={() => { draft.submitted = false; draft.prompts = [...draft.prompts, '']; }}>Add prompt</button>
          <span class="xs muted">1 to {MAX_PROMPTS} raw prompts with no chat template. {hgn ? 'Use at most 2048 tokens per prompt. HGN adds no special tokens.' : 'Positions include special tokens such as BOS.'}</span>
        </div>
      </fieldset>

      <fieldset class="group">
        <legend class="small">Capture</legend>
        <div class="grid-3">
          <div class="field">
            <label for="{uid}-layers">Layers</label>
            <input id="{uid}-layers" class="input mono" bind:value={draft.layers} autocomplete="off" spellcheck="false" aria-invalid={!parsedLayers.ok || undefined} aria-describedby="{uid}-layers-h" />
            <span class="hint" id="{uid}-layers-h">{parsedLayers.ok ? `${nl} layers. Example: 0-3, 8.` : parsedLayers.error}</span>
          </div>
          <div class="field">
            <label for="{uid}-pos">Token positions</label>
            <input id="{uid}-pos" class="input mono" bind:value={draft.positions} autocomplete="off" spellcheck="false" aria-invalid={!parsedPositions.ok || undefined} aria-describedby="{uid}-pos-h" />
            <span class="hint" id="{uid}-pos-h">{parsedPositions.ok ? `${np} positions, zero-based.` : parsedPositions.error}</span>
          </div>
          <div class="field">
            <label for="{uid}-topk">Top-k logits</label>
            <input id="{uid}-topk" class="input num" type="number" min="0" max="100" step="1" bind:value={draft.topK} inputmode="numeric" aria-describedby="{uid}-topk-h" />
            <span class="hint" id="{uid}-topk-h">0 to 100. Above 0 adds model logits and a logit lens for dense Llama and Qwen2.</span>
          </div>
        </div>
        {#if !hgn}
        <label><input type="checkbox" bind:checked={draft.ablate} /> Zero one MoE expert</label>
        {/if}
        {#if !hgn && draft.ablate}
          <div class="grid-3">
            <label class="field">Ablation layer<input class="input" type="number" min="0" max="4095" bind:value={draft.ablationLayer} /></label>
            <label class="field">Expert ID<input class="input" type="number" min="0" max="4095" bind:value={draft.ablationExpert} /></label>
            <label class="field">Ablation positions<input class="input" bind:value={draft.ablationPositions} /></label>
          </div>
          <p class="hint">Use the same model and prompt as the baseline. A position that does not select this expert does not change.</p>
        {/if}
        <div class="checks" role="group" aria-label="Roles">
          {#each (hgn ? HGN_ROLES : TRACE_ROLES) as r (r)}
            <label><input type="checkbox" checked={draft.roles.includes(r)} onchange={(e) => toggleRole(r, e.currentTarget.checked)} /> {ROLE_LABELS[r]}</label>
          {/each}
        </div>

        <div class="estimate">
          <div class="grid-3">
            {#if !hgn}
              <div class="field">
                <label for="{uid}-hidden">Hidden size <span class="muted">(estimate only)</span></label>
                <input id="{uid}-hidden" class="input num" type="number" min="1" step="1" bind:value={draft.hidden} inputmode="numeric" placeholder="896…" />
              </div>
              <div class="field">
                <label for="{uid}-heads">Attention heads <span class="muted">(estimate only)</span></label>
                <input id="{uid}-heads" class="input num" type="number" min="1" step="1" bind:value={draft.heads} inputmode="numeric" placeholder="14…" />
              </div>
            {/if}
            <div class="field">
              <span>Size estimate</span>
              <div class="meter" role="meter" aria-label="Estimated export size of the byte cap" aria-valuemin="0" aria-valuemax="100" aria-valuenow={Math.min(100, Math.round(ratio * 100))} aria-valuetext="{formatBytes(estimate.bytes)} of {formatBytes(cap)}">
                <div class="fill" class:over={ratio > 1} style:width="{Math.min(100, ratio * 100)}%"></div>
              </div>
              <span class="hint num">
                {estimate.complete ? '' : 'At least '}{formatBytes(estimate.bytes)} of {formatBytes(cap)} cap{draft.capMiB === null ? ' (Settings default)' : ''}.
              </span>
            </div>
          </div>
          {#if ratio > 1}
            <p class="note warn small">The estimate is above the byte cap. The worker stops the trace if the export does not fit. Select fewer layers, positions or roles, or increase the cap.</p>
          {:else if !estimate.complete}
            <p class="xs muted">Enter the hidden size{draft.roles.includes('kq_soft_max') ? ' and the head count' : ''} for a full estimate. The worker checks the real size against the cap.</p>
          {/if}
          {#if large}
            <div class="note warn small stack">
              <p>This selection is large (above 64 layers, 128 positions, or 2048 selections). Confirm full dump to send it. It does not increase the byte cap.</p>
              <div class="checks"><label><input type="checkbox" bind:checked={draft.fullDump} /> Full dump</label></div>
            </div>
          {/if}
        </div>
      </fieldset>

      <Advanced changed={advChanged}>
        <div class="stack">
          <div class="grid-2">
            <div class="field">
              <label for="{uid}-cap">Byte cap in MiB <span class="muted">(optional)</span></label>
              <input id="{uid}-cap" class="input num" type="number" min="0.001" max={caps.max_byte_cap / MIB} step="any" bind:value={draft.capMiB} inputmode="decimal" aria-describedby="{uid}-cap-h" />
              <span class="hint" id="{uid}-cap-h">Total for all prompts. Default {formatBytes(caps.default_byte_cap)}, at most {formatBytes(caps.max_byte_cap)} (Settings).</span>
            </div>
            {#if !large}
              <div class="checks">
                <label><input type="checkbox" bind:checked={draft.fullDump} /> Full dump</label>
                <span class="xs muted">Needed above 64 layers, 128 positions or 2048 selections. It does not increase the cap.</span>
              </div>
            {/if}
          </div>

          <fieldset class="group">
            <legend class="small">Interventions</legend>
            {#if !draft.model}
              <p class="xs muted">Select a model to see its saved interventions and source traces.</p>
            {:else if hgn}
              <p class="xs muted">To project a fitted HGN direction, use <code>start_trace</code> with <code>options.hgn_projection</code> in MCP or REST.</p>
            {:else}
              <div class="grid-2">
                <div class="field">
                  <label for="{uid}-art">Saved intervention</label>
                  <select id="{uid}-art" class="input" bind:value={draft.artifactId} disabled={!modelArtifacts.length}>
                    <option value="">{modelArtifacts.length ? 'None' : 'None for this model'}</option>
                    {#each modelArtifacts as a (a.id)}<option value={a.id}>{a.name}</option>{/each}
                  </select>
                </div>
                {#if artifact}
                  <div class="field">
                    <label for="{uid}-artv">Version</label>
                    <select id="{uid}-artv" class="input" bind:value={draft.artifactVersion}>
                      {#each Array.from({ length: artifact.latest_version }, (_, i) => artifact.latest_version - i) as v (v)}<option value={v}>{v}{v === artifact.latest_version ? ' (latest)' : ''}</option>{/each}
                    </select>
                  </div>
                {/if}
              </div>

              {#each draft.patches as p, i (i)}
                <div class="patch" role="group" aria-label="Activation patch {i + 1}">
                  <div class="field">
                    <label for="{uid}-ps{i}">Source trace</label>
                    <select id="{uid}-ps{i}" class="input" bind:value={p.source}>
                      <option value="">Select a trace</option>
                      {#each patchSources as j (j.id)}<option value={j.id}>{j.id.slice(0, 8)} · {formatTime(j.created_at)}</option>{/each}
                    </select>
                  </div>
                  <div class="field">
                    <label for="{uid}-pp{i}">Source prompt</label>
                    <input id="{uid}-pp{i}" class="input num" type="number" min="1" max={MAX_PROMPTS} step="1" bind:value={p.prompt} inputmode="numeric" />
                  </div>
                  <div class="field">
                    <label for="{uid}-pl{i}">Layer</label>
                    <input id="{uid}-pl{i}" class="input mono" bind:value={p.layer} autocomplete="off" />
                  </div>
                  <div class="field">
                    <label for="{uid}-pr{i}">Role</label>
                    <select id="{uid}-pr{i}" class="input" bind:value={p.role}>
                      {#each PATCH_ROLES as r (r)}<option value={r}>{r}</option>{/each}
                    </select>
                  </div>
                  <div class="field">
                    <label for="{uid}-pq{i}">Positions</label>
                    <input id="{uid}-pq{i}" class="input mono" bind:value={p.positions} autocomplete="off" />
                  </div>
                  <button type="button" class="btn ghost small" aria-label="Remove patch {i + 1}" onclick={() => { draft.submitted = false; draft.patches = draft.patches.filter((__, k) => k !== i); }}>Remove</button>
                </div>
              {/each}
              <div class="row">
                <button type="button" class="btn small" disabled={draft.patches.length >= MAX_PATCHES || !patchSources.length} onclick={addPatch}>Add activation patch</button>
                <span class="xs muted">{patchSources.length ? 'A patch replaces rows with the rows of a finished trace of the same model.' : 'Patches need a finished trace of this model.'}</span>
              </div>
              <OlderJobs history={patchHistory} what="traces of this model" />
            {/if}
          </fieldset>
        </div>
      </Advanced>

      <Submit {blockers} busy={s.busy} onclick={submit}>Queue trace</Submit>
      <SubmitStatus {s} />
    </div>
    </WorkflowGate>
  </section>

  <section class="panel" aria-labelledby="tr-runs-h">
    <header><h2 id="tr-runs-h">Trace runs</h2><span class="xs muted">{traces.length}{history.hasMore ? ' newest' : ''}</span></header>
    {#if !traces.length}
      {#if history.error}<LoadError text="Older traces could not be read: {history.error}" retry={history.more} />
      {:else}<p class="empty">{history.busy ? 'Reading older traces…' : 'No traces yet. Queue one above.'}</p>{/if}
    {:else}
      <div class="table-wrap runs">
        <table class="data stackable">
          <thead><tr><th scope="col">Run</th><th scope="col">Model</th><th scope="col">State</th><th scope="col">Queued</th></tr></thead>
          <tbody>
            {#each shownRuns as j, i (j.id)}
              <tr class:current={j.id === selected?.id}>
                <td data-label="Run"><a class="mono" id="{uid}-run-{i}" href="#/trace?job={encodeURIComponent(j.id)}" aria-current={j.id === selected?.id ? 'true' : undefined}>{j.id.slice(0, 8)}</a></td>
                <td data-label="Model" class="break">{modelLabel(models.find((m) => m.id === j.input_ids[0])) || j.input_ids[0]}</td>
                <td data-label="State"><JobState job={j} /></td>
                <td data-label="Queued" class="num">{formatTime(j.created_at)}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
      {#if history.error}<LoadError text="Older traces could not be read: {history.error}" retry={history.more} />
      {:else if traces.length > runLimit || history.hasMore}
        <div class="more"><button type="button" class="btn small" aria-disabled={history.busy} aria-busy={history.busy}
          onclick={() => { if (!history.busy) olderRuns(); }} {@attach focusWhenRemoved(firstNewRun)}>{history.busy ? 'Reading older traces…' : 'Show older traces'}</button></div>
      {/if}
    {/if}
  </section>

  {#if lookup}
    <p class="note small break" role="status">{lookup}</p>
  {:else if selectedId && brewery.state && !selected}
    <p class="note small">Trace <span class="mono break">{selectedId}</span> is not in the list of runs. <JobLink id={selectedId} label="Open the job" /></p>
  {/if}
  {#if selected}
    <section class="panel" aria-labelledby="tr-sel-h">
      <header>
        <h2 id="tr-sel-h">Trace <span class="mono">{selected.id.slice(0, 8)}</span></h2>
        <div class="row"><JobState job={selected} /><JobLink id={selected.id} label="Job details" /></div>
      </header>
      <div class="body stack">
        {#if selected.state === 'queued'}
          <p class="small">Waiting in the queue. It starts when the jobs before it end.</p>
          <div><CancelButton job={selected} small={false} /></div>
        {:else if selected.state === 'running'}
          <JobProgress job={selected} label="Trace progress" />
          <div><CancelButton job={selected} small={false} /></div>
        {:else if selected.state === 'succeeded'}
          {#if detail}<TraceResults jobId={selected.id} result={detail.result} prompts={promptTexts} modelName={modelLabel(models.find((m) => m.id === selected?.input_ids[0])) || undefined} hasSae={!!detail.options?.sae} />
          {:else if reader.error}<LoadError text="The trace could not be loaded: {reader.error}" retry={reader.retry} />
          {:else}<p class="muted small">Loading…</p>{/if}
        {:else}
          <p class="note bad" role="alert">The trace did not finish ({selected.state}). {selected.error ?? ''}</p>
        {/if}
      </div>
    </section>
  {/if}

  <SaeLibrary modelName={(id) => modelLabel(models.find((m) => m.id === id)) || id} />
</div>

<style>
  .head {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .group {
    display: flex;
    flex-direction: column;
    gap: var(--s-3);
    border: 1px solid var(--line);
    border-radius: var(--r-md);
    padding: var(--s-2) var(--s-3) var(--s-3);
    margin: 0;
    min-width: 0;
  }
  .group legend {
    padding: 0 4px;
    color: var(--text-2);
    font-weight: 500;
  }
  .prompt-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--s-2);
    font-size: var(--fs-sm);
    font-weight: 500;
    color: var(--text-2);
  }
  .checks {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s-2) var(--s-4);
    font-size: var(--fs-sm);
  }
  .checks label {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-height: 32px;
    cursor: pointer;
  }
  .estimate {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
    padding-top: var(--s-3);
    border-top: 1px solid var(--line-soft);
  }
  .meter {
    height: 10px;
    margin-top: 12px;
    border-radius: var(--r-pill);
    background: var(--surface-2);
    border: 1px solid var(--line-strong);
    overflow: hidden;
  }
  .meter .fill {
    height: 100%;
    background: var(--accent);
  }
  .meter .fill.over {
    background: var(--warn);
  }
  .patch {
    display: grid;
    grid-template-columns: minmax(10rem, 2fr) repeat(4, minmax(5rem, 1fr)) auto;
    gap: var(--s-2);
    align-items: end;
    padding: var(--s-2) 0;
    border-top: 1px solid var(--line-soft);
  }
  @media (max-width: 760px) {
    .patch {
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    }
  }
  .runs {
    max-height: 320px;
  }
  .more {
    padding: var(--s-2) var(--s-4);
  }
  /* A bar, not a tint: status badges keep their contrast on the plain surface. */
  tr.current > td:first-child {
    box-shadow: inset 3px 0 0 var(--accent);
  }
</style>
