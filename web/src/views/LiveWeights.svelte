<script lang="ts">
  // Stage 1 Live Self-Edit view. Attaches to a running Halogen container or
  // launches an isolated session under resource-queue, runs bounded self-editing
  // with coherence auto-rollback and paired random-control validation, and
  // exports winning diffs to a new path. All results are not release-qualified.
  import { onMount } from 'svelte';
  import Badge from '../components/Badge.svelte';
  import Confirm from '../components/Confirm.svelte';
  import HostSelect from '../components/HostSelect.svelte';
  import LoadError from '../components/LoadError.svelte';
  import Submit from '../components/Submit.svelte';
  import { api, errorText } from '../lib/api';
  import type {
    EvaluationSetSummary,
    LiveExportResponse,
    LiveLoraExportResponse,
    LiveSelfEditRunRecord,
    LiveSessionDetail,
    LiveSessionRecord,
    LoraDType,
    LoraFormat,
  } from '../lib/contract.gen';
  import { feed } from '../lib/feed';
  import { formatTime, shortHash } from '../lib/format';
  import { keyed } from '../lib/keyed.svelte';
  import {
    DEFAULT_NEIGHBOR_CASES,
    DEFAULT_TARGET_CASES,
    NOT_RELEASE_QUALIFIED,
    RUN_STATUS,
    SESSION_STATUS,
    buildEditTimeline,
    cacheBlocker,
    exportPathProblem,
    extractScorecard,
    formatDurationSeconds,
    formatLeaseRemaining,
    formatPValue,
    formatQuantError,
    formatSigned,
    formatStabilityScale,
    randomControlsError,
    validateCustomBattery,
    validateRegisteredBattery,
    type LiveAskReply,
    type LiveCheckRestoreReply,
    type LiveContainerInfo,
    type LiveRestoreReply,
    type LiveTensorInfo,
    type LiveTensorReadReply,
  } from '../lib/live-weights';
  import { Poller } from '../lib/poller';
  import { hashParam, route } from '../lib/route.svelte';
  import { brewery } from '../lib/store.svelte';

  const SESSION_POLL_MS = 2_000;
  const RUN_POLL_MS = 1_500;

  // ---- Sessions & selection ----
  let sessions = $state.raw<LiveSessionRecord[]>([]);
  let sessionsLoaded = $state(false);
  let sessionsError = $state<string | null>(null);
  let selectedId = $state<string | null>(hashParam(route.hash, 'session'));
  let selectedRunId = $state<string | null>(hashParam(route.hash, 'run'));
  let sessionDetail = $state.raw<LiveSessionDetail | null>(null);
  let sessionError = $state<string | null>(null);
  let runDetail = $state.raw<LiveSelfEditRunRecord | null>(null);
  let runError = $state<string | null>(null);
  let evalSets = $state.raw<EvaluationSetSummary[]>([]);
  let announcement = $state('');

  const session = $derived(
    sessionDetail?.session.id === selectedId
      ? sessionDetail.session
      : sessions.find((s) => s.id === selectedId) ?? null,
  );
  const sessionActive = $derived(!!session && SESSION_STATUS[session.status].active);
  const sessionRun = $derived(
    session && runDetail && runDetail.session_id === session.id ? runDetail : null,
  );
  const runActive = $derived(sessionRun?.status === 'running');
  const activeCacheBlocker = $derived(cacheBlocker(session));
  const timeline = $derived(
    buildEditTimeline(
      sessionDetail?.session.id === selectedId ? sessionDetail.edits : [],
      (sessionRun?.steps ?? []) as Record<string, unknown>[],
    ),
  );
  const scorecard = $derived(extractScorecard(sessionRun));

  function resetSessionState() {
    sessionError = null;
    runError = null;
    startError = null;
    restoreCheck = null;
    restoreCheckError = null;
    restoreResult = null;
    sessionActionError = null;
    exportResult = null;
    exportError = null;
    tensors = [];
    tensorsError = null;
    readTensorName = '';
    readReply = null;
    readError = null;
    askReply = null;
    askError = null;
  }

  function updateQuery(nextSession: string | null, nextRun: string | null) {
    const params = new URLSearchParams();
    if (nextSession) params.set('session', nextSession);
    if (nextRun) params.set('run', nextRun);
    const qs = params.toString();
    route.replaceQuery(qs ? `#/live?${qs}` : '#/live');
  }

  function selectSession(id: string | null, nextRun: string | null = null) {
    selectedId = id;
    selectedRunId = nextRun;
    if (!nextRun || runDetail?.id !== nextRun || (id && runDetail.session_id !== id)) {
      runDetail = null;
    }
    resetSessionState();
    updateQuery(id, nextRun);
  }

  const listPoller = new Poller<{ sessions: LiveSessionRecord[] } | null>({
    load: feed.follow('live', (signal) => api.liveSessions(signal)),
    done: (res) => {
      if (res) {
        sessions = Array.isArray(res.sessions) ? res.sessions : [];
        if (!selectedId && sessions.length > 0) {
          selectSession(sessions[0].id);
        }
      }
      sessionsLoaded = true;
      sessionsError = null;
    },
    failed: (err) => {
      sessionsLoaded = true;
      sessionsError = errorText(err);
    },
    every: () => (sessions.some((s) => SESSION_STATUS[s.status].active) ? SESSION_POLL_MS : 6_000),
  });

  onMount(() => {
    listPoller.start();
    const ac = new AbortController();
    api
      .evaluationSets(ac.signal)
      .then((res) => {
        evalSets = Array.isArray(res.sets) ? res.sets : [];
      })
      .catch(() => undefined);
    return () => {
      ac.abort();
      listPoller.stop();
    };
  });

  keyed(
    () => hashParam(route.hash, 'session'),
    (id) => {
      if (id && id !== selectedId) {
        const nextRun = hashParam(route.hash, 'run');
        selectedId = id;
        selectedRunId = nextRun;
        if (!nextRun || runDetail?.id !== nextRun || runDetail.session_id !== id) {
          runDetail = null;
        }
        resetSessionState();
      }
    },
  );
  keyed(
    () => hashParam(route.hash, 'run'),
    (id) => {
      if (id && id !== selectedRunId) selectedRunId = id;
    },
  );

  let detailPoller: Poller<LiveSessionDetail | null> | null = null;
  keyed(
    () => selectedId,
    (id) => {
      sessionDetail = null;
      sessionError = null;
      if (!id) return;
      const poller = new Poller<LiveSessionDetail | null>({
        load: feed.follow('live', (signal) => api.liveSession(id, signal)),
        done: (next) => {
          if (!next || selectedId !== id) return;
          sessionDetail = next;
          sessionError = null;
          sessions = sessions.some((s) => s.id === next.session.id)
            ? sessions.map((s) => (s.id === next.session.id ? next.session : s))
            : [next.session, ...sessions];
          if (!selectedRunId && next.runs.length > 0) {
            selectedRunId = next.runs[0].id;
            updateQuery(id, next.runs[0].id);
          }
        },
        failed: (err) => {
          if (selectedId === id) sessionError = errorText(err);
        },
        every: () => (sessionActive || !sessionDetail ? SESSION_POLL_MS : null),
      });
      detailPoller = poller;
      poller.start();
      return () => {
        if (detailPoller === poller) detailPoller = null;
        poller.stop();
      };
    },
  );

  let runPoller: Poller<LiveSelfEditRunRecord | null> | null = null;
  keyed(
    () => selectedRunId,
    (runId) => {
      if (runDetail?.id !== runId) runDetail = null;
      runError = null;
      if (!runId) return;
      let mismatched = false;
      const poller = new Poller<LiveSelfEditRunRecord | null>({
        load: feed.follow('live', (signal) => api.liveSelfEditRun(runId, signal)),
        done: (next) => {
          if (!next || selectedRunId !== runId) return;
          if (selectedId && next.session_id !== selectedId) {
            mismatched = true;
            runDetail = null;
            runError = 'The selected run belongs to a different live session.';
            poller.stop();
            return;
          }
          mismatched = false;
          if (runDetail?.status === 'running' && next.status !== 'running') {
            announcement = `Self-edit run ended: ${RUN_STATUS[next.status].label}.`;
          }
          runDetail = next;
          runError = null;
        },
        failed: (err) => {
          if (selectedRunId === runId) runError = errorText(err);
        },
        every: () => (!mismatched && (runActive || !runDetail) ? RUN_POLL_MS : null),
      });
      runPoller = poller;
      poller.start();
      return () => {
        if (runPoller === poller) runPoller = null;
        poller.stop();
      };
    },
  );

  // ---- Section 1: Session attach / isolated launch ----
  let sessionMode = $state<'attach' | 'isolated'>('attach');
  let hostId = $state('');
  let containers = $state.raw<LiveContainerInfo[]>([]);
  let containersLoaded = $state(false);
  let containersBusy = $state(false);
  let containersError = $state<string | null>(null);
  let selectedContainerId = $state('');
  let createBusy = $state(false);
  let createError = $state<string | null>(null);

  let isolatedFormat = $state<'hgn' | 'loom'>('loom');
  let isolatedPath = $state('');
  let isolatedPreset = $state('');
  let isolatedImage = $state('');
  let isolatedLeaseMin = $state('30');

  let restoreCheck = $state.raw<LiveCheckRestoreReply | null>(null);
  let restoreCheckBusy = $state(false);
  let restoreCheckError = $state<string | null>(null);
  let restoreResult = $state.raw<LiveRestoreReply | null>(null);
  let sessionActionError = $state<string | null>(null);

  const hosts = $derived(brewery.state?.hosts ?? []);
  const effectiveHost = $derived(hostId || hosts[0]?.id || '');

  async function discoverContainers() {
    if (containersBusy) return;
    containersBusy = true;
    containersError = null;
    try {
      const res = await api.liveContainers(effectiveHost || undefined);
      containers = Array.isArray(res.containers) ? res.containers : [];
      containersLoaded = true;
      if (containers.length && !containers.some((c) => c.id === selectedContainerId)) {
        selectedContainerId = containers[0].id;
      }
    } catch (err) {
      containersError = errorText(err);
    } finally {
      containersBusy = false;
    }
  }

  const attachBlockers = $derived.by(() => {
    const out: string[] = [];
    if (!selectedContainerId) out.push('Discover and select a Halogen container.');
    return out;
  });

  const launchBlockers = $derived.by(() => {
    const out: string[] = [];
    if (!isolatedPath.trim()) out.push('Enter a .hgn or Loom checkpoint path.');
    const ttlMin = Number(isolatedLeaseMin);
    if (isolatedLeaseMin.trim() && (!Number.isFinite(ttlMin) || ttlMin <= 0)) {
      out.push('Lease duration must be a positive number of minutes.');
    }
    return out;
  });

  async function attachSession() {
    if (createBusy || attachBlockers.length) return;
    createBusy = true;
    createError = null;
    try {
      const leaseMin = Number(isolatedLeaseMin);
      const created = await api.createLiveSession({
        mode: 'attach',
        ...(effectiveHost ? { host_id: effectiveHost } : {}),
        container_id: selectedContainerId,
        ...(Number.isFinite(leaseMin) && leaseMin > 0 ? { lease_ttl_secs: Math.round(leaseMin * 60) } : {}),
      });
      sessions = [created, ...sessions.filter((s) => s.id !== created.id)];
      selectSession(created.id);
      announcement = `Attached to live session ${shortHash(created.id)}.`;
      void listPoller.refresh();
    } catch (err) {
      createError = errorText(err);
    } finally {
      createBusy = false;
    }
  }

  async function launchIsolatedSession() {
    if (createBusy || launchBlockers.length) return;
    createBusy = true;
    createError = null;
    try {
      const leaseMin = Number(isolatedLeaseMin);
      const created = await api.createLiveSession({
        mode: 'isolated',
        ...(effectiveHost ? { host_id: effectiveHost } : {}),
        checkpoint_path: isolatedPath.trim(),
        checkpoint_format: isolatedFormat,
        ...(isolatedPreset.trim() ? { preset: isolatedPreset.trim() } : {}),
        ...(isolatedImage.trim() ? { image_id: isolatedImage.trim() } : {}),
        ...(Number.isFinite(leaseMin) && leaseMin > 0 ? { lease_ttl_secs: Math.round(leaseMin * 60) } : {}),
      });
      sessions = [created, ...sessions.filter((s) => s.id !== created.id)];
      selectSession(created.id);
      announcement = `Launched isolated session ${shortHash(created.id)}.`;
      void listPoller.refresh();
    } catch (err) {
      createError = errorText(err);
    } finally {
      createBusy = false;
    }
  }

  async function checkRestore() {
    if (!session || restoreCheckBusy) return;
    restoreCheckBusy = true;
    restoreCheckError = null;
    try {
      restoreCheck = await api.liveCheckRestore(session.id);
    } catch (err) {
      restoreCheckError = errorText(err);
    } finally {
      restoreCheckBusy = false;
    }
  }

  async function restoreAll() {
    if (!session) return;
    sessionActionError = null;
    const res = await api.liveRestore(session.id);
    restoreResult = res;
    restoreCheck = null;
    void detailPoller?.refresh();
    void listPoller.refresh();
  }

  async function closeSession() {
    if (!session) return;
    sessionActionError = null;
    const closed = await api.deleteLiveSession(session.id);
    sessions = sessions.map((s) => (s.id === closed.id ? closed : s));
    if (sessionDetail?.session.id === closed.id) {
      sessionDetail = { ...sessionDetail, session: closed };
    }
    announcement = `Closed live session ${shortHash(closed.id)}.`;
    void listPoller.refresh();
  }

  // ---- Section 2: Self-edit runner ----
  let goal = $state('');
  let batteryMode = $state<'custom' | 'registered'>('custom');
  let targetCasesRaw = $state(DEFAULT_TARGET_CASES);
  let neighborCasesRaw = $state(DEFAULT_NEIGHBOR_CASES);
  let heldOutCasesRaw = $state('');

  let regSetName = $state('');
  let regDirection = $state<'decrease_positive' | 'increase_positive'>('decrease_positive');
  let regMaxNegative = $state('0.05');
  let regTemplateRaw = $state('');

  let maxSteps = $state('12');
  let maxEdits = $state('6');
  let randomControls = $state('5');

  let startBusy = $state(false);
  let startError = $state<string | null>(null);

  const batteryCheck = $derived(
    batteryMode === 'custom'
      ? validateCustomBattery(targetCasesRaw, neighborCasesRaw, heldOutCasesRaw)
      : validateRegisteredBattery({
          setName: regSetName,
          goalDirection: regDirection,
          maxNegativeRegression: regMaxNegative,
          requestTemplateRaw: regTemplateRaw,
        }),
  );

  const selfEditBlockers = $derived.by(() => {
    const out: string[] = [];
    if (!session) {
      out.push('Attach to a container or launch an isolated session first.');
      return out;
    }
    if (!sessionActive) {
      out.push('The selected session is not active.');
    }
    if (activeCacheBlocker) {
      out.push(activeCacheBlocker);
    }
    if (!goal.trim()) {
      out.push('Enter a self-edit goal.');
    }
    out.push(...batteryCheck.errors);
    const steps = Number(maxSteps);
    const edits = Number(maxEdits);
    if (!Number.isInteger(steps) || steps < 1) out.push('max_steps must be a positive integer.');
    if (!Number.isInteger(edits) || edits < 1) out.push('max_edits must be a positive integer.');
    const ctrlErr = randomControlsError(randomControls);
    if (ctrlErr) out.push(ctrlErr);
    return out;
  });

  async function startSelfEdit() {
    if (!session || startBusy || selfEditBlockers.length || !batteryCheck.battery) return;
    startBusy = true;
    startError = null;
    try {
      const created = await api.startLiveSelfEdit(session.id, {
        goal: goal.trim(),
        battery: batteryCheck.battery,
        validation: {
          random_controls: Number(randomControls),
        },
        max_steps: Number(maxSteps),
        max_edits: Number(maxEdits),
      });
      runDetail = created;
      selectedRunId = created.id;
      updateQuery(session.id, created.id);
      announcement = `Started self-edit run ${shortHash(created.id)}.`;
      void detailPoller?.refresh();
    } catch (err) {
      startError = errorText(err);
    } finally {
      startBusy = false;
    }
  }

  async function cancelRun() {
    if (!sessionRun) return;
    const updated = await api.cancelLiveSelfEditRun(sessionRun.id);
    if (selectedId && updated.session_id === selectedId) {
      runDetail = updated;
    }
    announcement = `Cancellation requested for run ${shortHash(updated.id)}.`;
    void detailPoller?.refresh();
  }

  // ---- Section 3: Operator export ----
  let exportPath = $state('');
  let exportLabel = $state('');
  let exportToken = $state('');
  let exportError = $state<string | null>(null);
  let exportResult = $state.raw<LiveExportResponse | null>(null);
  let loraFormat = $state<LoraFormat>('both');
  let loraMaxRank = $state('64');
  let loraDtype = $state<LoraDType>('bf16');
  let loraExactOnly = $state(false);
  let loraExportError = $state<string | null>(null);
  let loraExportResult = $state.raw<LiveLoraExportResponse | null>(null);

  const exportProblem = $derived(
    session ? exportPathProblem(exportPath, session.checkpoint_path) : 'Select an active session first.',
  );

  const loraExportProblem = $derived.by(() => {
    if (!session) return 'Select an active session first.';
    if (session.checkpoint_format !== 'loom') {
      return 'LoRA export requires a Loom SafeTensors session (HGN checkpoints use checkpoint export).';
    }
    const rank = Number(loraMaxRank);
    if (!Number.isInteger(rank) || rank < 1 || rank > 512) {
      return 'Max rank must be a whole number from 1 to 512.';
    }
    return exportProblem;
  });

  async function runExport() {
    if (!session || exportProblem) return;
    exportError = null;
    const token = exportToken;
    exportToken = '';
    try {
      const payload = {
        output_path: exportPath.trim(),
        ...(sessionRun?.summary?.registered_eval && scorecard?.verdict === 'passed'
          ? { run_id: sessionRun.id }
          : {}),
        ...(exportLabel.trim() ? { label: exportLabel.trim() } : {}),
      };
      exportResult = await api.liveExport(session.id, payload, token);
      announcement = `Exported checkpoint to ${exportResult.output_path}.`;
    } catch (err) {
      exportError = errorText(err);
      throw err;
    }
  }

  async function runLoraExport() {
    if (!session || loraExportProblem) return;
    loraExportError = null;
    const token = exportToken;
    exportToken = '';
    try {
      const payload = {
        output_path: exportPath.trim(),
        ...(sessionRun?.summary?.registered_eval && scorecard?.verdict === 'passed'
          ? { run_id: sessionRun.id }
          : {}),
        ...(exportLabel.trim() ? { label: exportLabel.trim() } : {}),
        format: loraFormat,
        max_rank: Number(loraMaxRank),
        dtype: loraDtype,
        exact_only: loraExactOnly,
      };
      loraExportResult = await api.liveExportLora(session.id, payload, token);
      announcement = `Exported LoRA adapter to ${loraExportResult.output_path}.`;
    } catch (err) {
      loraExportError = errorText(err);
      throw err;
    }
  }

  // ---- Section 4: Quick Tensor Read & Ask ----
  let tensorFilter = $state('');
  let tensors = $state.raw<LiveTensorInfo[]>([]);
  let tensorsBusy = $state(false);
  let tensorsError = $state<string | null>(null);
  let readTensorName = $state('');
  let readRow = $state('0');
  let readCol = $state('0');
  let readCount = $state('16');
  let readBusy = $state(false);
  let readError = $state<string | null>(null);
  let readReply = $state.raw<LiveTensorReadReply | null>(null);

  let askPrompt = $state('');
  let askMaxTokens = $state('128');
  let askBusy = $state(false);
  let askError = $state<string | null>(null);
  let askReply = $state.raw<LiveAskReply | null>(null);

  async function loadTensors() {
    if (!session || tensorsBusy) return;
    tensorsBusy = true;
    tensorsError = null;
    try {
      const res = await api.liveTensors(session.id, {
        offset: 0,
        limit: 128,
        ...(tensorFilter.trim() ? { query: tensorFilter.trim() } : {}),
      });
      tensors = Array.isArray(res.tensors) ? res.tensors : [];
      if (tensors.length && !readTensorName) {
        readTensorName = tensors[0].name;
      }
    } catch (err) {
      tensorsError = errorText(err);
    } finally {
      tensorsBusy = false;
    }
  }

  async function readTensorSlice() {
    if (!session || readBusy || !readTensorName.trim()) return;
    readBusy = true;
    readError = null;
    try {
      readReply = await api.liveRead(session.id, {
        tensor: readTensorName.trim(),
        row: Math.max(0, Number(readRow) || 0),
        col: Math.max(0, Number(readCol) || 0),
        count: Math.max(1, Number(readCount) || 16),
      });
    } catch (err) {
      readError = errorText(err);
    } finally {
      readBusy = false;
    }
  }

  async function askLiveModel() {
    if (!session || askBusy || !askPrompt.trim()) return;
    askBusy = true;
    askError = null;
    try {
      askReply = await api.liveAsk(session.id, {
        prompt: askPrompt.trim(),
        max_tokens: Math.max(1, Number(askMaxTokens) || 128),
        temperature: 0,
        require_uncached: true,
        purpose: 'operator_check',
      });
    } catch (err) {
      askError = errorText(err);
    } finally {
      askBusy = false;
    }
  }

  function stepToolCalls(step: Record<string, unknown>): { id?: string; name?: string }[] {
    return Array.isArray(step.tool_calls) ? (step.tool_calls as { id?: string; name?: string }[]) : [];
  }

  function stepToolResults(step: Record<string, unknown>): { id?: string; name?: string; result?: unknown }[] {
    return Array.isArray(step.tool_results)
      ? (step.tool_results as { id?: string; name?: string; result?: unknown }[])
      : [];
  }

  function resultIsRollback(result: unknown): boolean {
    if (!result || typeof result !== 'object') return false;
    const rec = result as Record<string, unknown>;
    return rec.auto_rolled_back === true || rec.op === 'auto_rollback';
  }

  function resultIsFailed(result: unknown): boolean {
    if (!result || typeof result !== 'object') return false;
    const rec = result as Record<string, unknown>;
    return rec.ok === false || typeof rec.error === 'string';
  }

  function controlGain(ctrl: Record<string, unknown>): number | null {
    const inner = ctrl.control && typeof ctrl.control === 'object' ? (ctrl.control as Record<string, unknown>) : ctrl;
    const target = inner.target && typeof inner.target === 'object' ? inner.target : ctrl.target;
    if (target && typeof target === 'object') {
      const gain = (target as Record<string, unknown>).gain;
      if (typeof gain === 'number' && Number.isFinite(gain)) return gain;
    }
    return null;
  }

  let heading: HTMLElement | undefined = $state();
</script>

<div class="stack">
  <div class="head">
    <h1 tabindex="-1" bind:this={heading}>Live weights</h1>
    <p class="muted small">
      Attach to a running Halogen container or launch an isolated session under
      <code>resource-queue</code> to inspect tensors, run coherence-guarded self-edits, and export
      passing diffs to a new path.
    </p>
    <p class="note warn small" role="status">
      <strong>This workbench is {NOT_RELEASE_QUALIFIED}.</strong> Live weight sessions, edit
      timelines, validation scorecards, and exported checkpoints are
      <strong>{NOT_RELEASE_QUALIFIED}</strong>.
    </p>
  </div>
  <p class="sr-only" role="status">{announcement}</p>

  <!-- Section 1: Session Panel -->
  <section class="panel" aria-labelledby="lv-session-h">
    <header>
      <h2 id="lv-session-h">Session</h2>
      {#if session}
        <div class="row">
          <Badge tone={SESSION_STATUS[session.status].tone} label={SESSION_STATUS[session.status].label} />
          <Badge tone="warn" label={NOT_RELEASE_QUALIFIED} />
        </div>
      {/if}
    </header>
    <div class="body stack">
      {#if sessionsError}
        <LoadError text="Live sessions could not be loaded: {sessionsError}" retry={() => void listPoller.refresh()} />
      {/if}

      <fieldset class="segmented">
        <legend class="sr-only">Session mode</legend>
        <label class:on={sessionMode === 'attach'}>
          <input type="radio" name="lv-session-mode" value="attach" bind:group={sessionMode} />
          Attach to running container
        </label>
        <label class:on={sessionMode === 'isolated'}>
          <input type="radio" name="lv-session-mode" value="isolated" bind:group={sessionMode} />
          Launch isolated container
        </label>
      </fieldset>

      <div class="grid-2">
        <HostSelect
          id="lv-host"
          label="Host"
          bind:value={hostId}
          hint="Select the worker host whose live daemon manages Halogen containers."
        />
        <div class="field">
          <label for="lv-lease-min">Lease duration (minutes)</label>
          <input id="lv-lease-min" class="input num" type="number" min="1" bind:value={isolatedLeaseMin} />
          <span class="hint">Weights are restored automatically if heartbeats stop before close.</span>
        </div>
      </div>

      {#if sessionMode === 'attach'}
        <div class="stack">
          <div class="row">
            <button
              type="button"
              class="btn"
              aria-disabled={containersBusy}
              onclick={() => void discoverContainers()}
            >
              {containersBusy ? 'Discovering…' : 'Discover containers'}
            </button>
          </div>
          {#if containersError}
            <p class="note bad small" role="alert">{containersError}</p>
          {/if}
          {#if containersLoaded && containers.length === 0}
            <p class="empty">No running Halogen containers found on this host.</p>
          {:else if containers.length > 0}
            <fieldset class="stack plain-fs">
              <legend class="small muted">Running Halogen containers</legend>
              {#each containers as c (c.id)}
                <label class="container-card" class:selected={selectedContainerId === c.id}>
                  <input
                    type="radio"
                    name="lv-container"
                    value={c.id}
                    bind:group={selectedContainerId}
                  />
                  <span class="card-body">
                    <span class="row">
                      <strong>{c.name}</strong>
                      <Badge
                        tone={c.prompt_cache_mode === '0' ? 'ok' : 'warn'}
                        label="HALOGEN_PROMPT_CACHE={c.prompt_cache_mode}"
                      />
                      <Badge tone="muted" label={c.checkpoint_format.toUpperCase()} />
                    </span>
                    <span class="xs muted break mono">
                      {c.engine_kind} · {c.image} · {c.checkpoint_path} · port {c.api_port}
                    </span>
                  </span>
                </label>
              {/each}
            </fieldset>
          {/if}
          <Submit blockers={attachBlockers} busy={createBusy} onclick={() => void attachSession()}>
            Attach session
          </Submit>
        </div>
      {:else}
        <div class="stack">
          <fieldset class="segmented">
            <legend class="sr-only">Checkpoint format</legend>
            <label class:on={isolatedFormat === 'loom'}>
              <input type="radio" name="lv-format" value="loom" bind:group={isolatedFormat} />
              Loom package
            </label>
            <label class:on={isolatedFormat === 'hgn'}>
              <input type="radio" name="lv-format" value="hgn" bind:group={isolatedFormat} />
              HGN checkpoint
            </label>
          </fieldset>
          <div class="grid-2">
            <div class="field">
              <label for="lv-ckpt-path">Checkpoint path</label>
              <input
                id="lv-ckpt-path"
                class="input mono"
                type="text"
                placeholder="/path/to/model.loom or /path/to/model.hgn"
                bind:value={isolatedPath}
                oninput={() => {
                  const p = isolatedPath.trim().toLowerCase();
                  if (p.endsWith('.hgn')) isolatedFormat = 'hgn';
                  else if (p.endsWith('.loom')) isolatedFormat = 'loom';
                }}
              />
              <span class="hint">Launches an isolated Halogen container under <code>resource-queue</code> with prefix caching disabled.</span>
            </div>
            <div class="field">
              <label for="lv-preset">Preset (optional)</label>
              <input id="lv-preset" class="input" type="text" placeholder="chat" bind:value={isolatedPreset} />
            </div>
          </div>
          <details class="disclosure">
            <summary class="small">Advanced launch options</summary>
            <div class="stack inner">
              <div class="field">
                <label for="lv-image">Container image override (optional)</label>
                <input id="lv-image" class="input mono" type="text" bind:value={isolatedImage} />
              </div>
            </div>
          </details>
          <Submit blockers={launchBlockers} busy={createBusy} onclick={() => void launchIsolatedSession()}>
            Launch isolated session
          </Submit>
        </div>
      {/if}

      {#if createError}
        <p class="note bad small" role="alert">{createError}</p>
      {/if}

      {#if sessions.length > 0}
        <div class="field">
          <span class="small muted">Recorded sessions</span>
          <div class="row">
            {#each sessions as s (s.id)}
              <button
                type="button"
                class="btn small"
                aria-pressed={s.id === selectedId}
                class:primary={s.id === selectedId}
                onclick={() => selectSession(s.id)}
              >
                <span class="mono">{shortHash(s.id)}</span> · {SESSION_STATUS[s.status].label}
              </button>
            {/each}
          </div>
        </div>
      {:else if sessionsLoaded && !sessionsError}
        <p class="small muted">No live sessions yet.</p>
      {/if}

      {#if sessionError}
        <LoadError text="Live session details could not be loaded: {sessionError}" retry={() => void detailPoller?.refresh()} />
      {/if}

      {#if session}
        <div class="session-card stack">
          {#if activeCacheBlocker}
            <p class="note warn small" role="alert">
              <strong>Self-editing blocked:</strong> {activeCacheBlocker}
            </p>
          {/if}
          <dl class="kv small">
            <dt>Session</dt>
            <dd class="mono break">{session.id}</dd>
            <dt>Host / Mode</dt>
            <dd>{session.host_id} · {session.mode === 'attach' ? 'Attach' : 'Isolated'}</dd>
            <dt>Container</dt>
            <dd class="break mono">{session.container_name} ({shortHash(session.container_id)}) · port {session.api_port}</dd>
            <dt>Checkpoint</dt>
            <dd class="break mono">{session.checkpoint_path}</dd>
            <dt>Format / Cache</dt>
            <dd>
              {session.checkpoint_format.toUpperCase()} ·
              <span class="mono">HALOGEN_PROMPT_CACHE={session.prompt_cache_mode}</span> ·
              cache dir {session.cache_dir_set ? 'set' : 'unset'}
            </dd>
            <dt>Tensors</dt>
            <dd class="num">
              {session.mapped_tensors} mapped · {session.editable_tensors} editable ·
              {session.readonly_tensors} read-only · {session.total_tensors} total
            </dd>
            <dt>Modified</dt>
            <dd class="num break">
              {session.modified_tensors.length}{#if session.modified_tensors.length}: <span class="mono">{session.modified_tensors.join(', ')}</span>{/if}
            </dd>
            <dt>Lease</dt>
            <dd class="num">
              {formatLeaseRemaining(session.lease_expires_at_ms)} (TTL {formatDurationSeconds(session.lease_ttl_secs)})
            </dd>
            <dt>Qualification</dt>
            <dd><strong>{session.qualification_notice || NOT_RELEASE_QUALIFIED}</strong></dd>
            {#if session.last_error}
              <dt>Last error</dt>
              <dd class="break">{session.last_error}</dd>
            {/if}
          </dl>

          <div class="row">
            <button
              type="button"
              class="btn small"
              disabled={!sessionActive}
              aria-disabled={restoreCheckBusy}
              onclick={() => void checkRestore()}
            >
              {restoreCheckBusy ? 'Checking…' : 'Check restore'}
            </button>
            <Confirm
              trigger="Restore all"
              name="Confirm restore"
              keep="Keep current weights"
              confirm="Confirm restore"
              busyLabel="Restoring…"
              disabled={!sessionActive}
              triggerClass="danger"
              action={restoreAll}
              next={() => heading}
            >
              Restores all edited tensors in this live session back to their clean baseline bytes.
            </Confirm>
            <Confirm
              trigger="Detach / Stop"
              name="Confirm detach or stop"
              keep="Keep session open"
              confirm="Confirm detach or stop"
              busyLabel="Closing…"
              disabled={!sessionActive}
              triggerClass="danger"
              action={closeSession}
              next={() => heading}
            >
              {session.mode === 'isolated'
                ? 'Restores baseline weights, ends heartbeats, and stops the isolated container.'
                : 'Restores baseline weights, ends heartbeats, and detaches from the running container.'}
            </Confirm>
          </div>

          {#if restoreCheckError}
            <p class="note bad small" role="alert">{restoreCheckError}</p>
          {/if}
          {#if restoreCheck}
            <p class="note {restoreCheck.weights_clean ? 'info' : 'warn'} small">
              Check restore: {restoreCheck.weights_clean ? 'clean baseline confirmed.' : 'differences detected.'}
              Modified: {restoreCheck.modified_tensors.length}. Unexpected changes: {restoreCheck.unexpected_changes.length}.
            </p>
          {/if}
          {#if restoreResult}
            <p class="note info small">
              Restored {restoreResult.restored_tensors.length} tensor(s) ({restoreResult.bytes_restored} bytes).
            </p>
          {/if}
          {#if sessionActionError}
            <p class="note bad small" role="alert">{sessionActionError}</p>
          {/if}
        </div>
      {/if}
    </div>
  </section>

  <!-- Section 2: Self-Edit Runner -->
  <section class="panel" aria-labelledby="lv-runner-h">
    <header>
      <h2 id="lv-runner-h">Self-edit runner</h2>
      <Badge tone="warn" label={NOT_RELEASE_QUALIFIED} />
    </header>
    <div class="body stack">
      <div class="field">
        <label for="lv-goal">Goal</label>
        <textarea
          id="lv-goal"
          class="input"
          rows="3"
          placeholder="Describe the target behavior improvement and what must stay intact."
          bind:value={goal}
        ></textarea>
      </div>

      <fieldset class="segmented">
        <legend class="sr-only">Evaluation battery</legend>
        <label class:on={batteryMode === 'custom'}>
          <input type="radio" name="lv-battery-mode" value="custom" bind:group={batteryMode} />
          Custom battery
        </label>
        <label class:on={batteryMode === 'registered'}>
          <input type="radio" name="lv-battery-mode" value="registered" bind:group={batteryMode} />
          Registered evaluation set
        </label>
      </fieldset>

      {#if batteryMode === 'custom'}
        <div class="stack">
          <div class="field">
            <label for="lv-target-cases">Target cases (JSON)</label>
            <textarea id="lv-target-cases" class="input mono" rows="6" bind:value={targetCasesRaw}></textarea>
            <span class="hint">Matchers: <code>contains_any</code>, <code>contains_all</code>, <code>forbid_any</code>, <code>regex</code>, <code>exact</code>.</span>
          </div>
          <div class="grid-2">
            <div class="field">
              <label for="lv-neighbor-cases">Neighbor cases (JSON, optional)</label>
              <textarea id="lv-neighbor-cases" class="input mono" rows="5" bind:value={neighborCasesRaw}></textarea>
            </div>
            <div class="field">
              <label for="lv-heldout-cases">Sealed held-out cases (JSON, optional)</label>
              <textarea id="lv-heldout-cases" class="input mono" rows="5" bind:value={heldOutCasesRaw}></textarea>
              <span class="hint">Sealed held-out prompts are never returned in run transcripts; only aggregate counts appear.</span>
            </div>
          </div>
        </div>
      {:else}
        <div class="stack">
          <div class="grid-3">
            <div class="field">
              <label for="lv-reg-set">Evaluation set name</label>
              <input id="lv-reg-set" class="input" list="lv-eval-sets" type="text" bind:value={regSetName} />
              <datalist id="lv-eval-sets">
                {#each evalSets as set (set.name)}
                  <option value={set.name}></option>
                {/each}
              </datalist>
            </div>
            <div class="field">
              <label for="lv-reg-dir">Goal direction</label>
              <select id="lv-reg-dir" class="input" bind:value={regDirection}>
                <option value="decrease_positive">decrease_positive</option>
                <option value="increase_positive">increase_positive</option>
              </select>
            </div>
            <div class="field">
              <label for="lv-reg-neg">Max negative regression</label>
              <input id="lv-reg-neg" class="input num" type="number" step="0.01" min="0" max="1" bind:value={regMaxNegative} />
            </div>
          </div>
          <details class="disclosure">
            <summary class="small">Registered request template (JSON, optional)</summary>
            <div class="stack inner">
              <div class="field">
                <label for="lv-reg-template">request_template</label>
                <textarea id="lv-reg-template" class="input mono" rows="5" bind:value={regTemplateRaw}></textarea>
              </div>
            </div>
          </details>
        </div>
      {/if}

      <div class="grid-3">
        <div class="field">
          <label for="lv-max-steps">Max steps</label>
          <input id="lv-max-steps" class="input num" type="number" min="1" bind:value={maxSteps} />
        </div>
        <div class="field">
          <label for="lv-max-edits">Max edits</label>
          <input id="lv-max-edits" class="input num" type="number" min="1" bind:value={maxEdits} />
        </div>
        <div class="field">
          <label for="lv-rand-controls">Random controls (K)</label>
          <input id="lv-rand-controls" class="input num" type="number" min="3" max="20" bind:value={randomControls} />
        </div>
      </div>

      <div class="row">
        <Submit blockers={selfEditBlockers} busy={startBusy} onclick={() => void startSelfEdit()}>
          Start self-edit run
        </Submit>
        {#if sessionRun && runActive}
          <Confirm
            trigger="Cancel run"
            name="Confirm cancel run"
            keep="Keep running"
            confirm="Confirm cancel"
            busyLabel="Cancelling…"
            triggerClass="danger"
            action={cancelRun}
            next={() => heading}
          >
            Stops future agent steps and restores active edits to baseline.
          </Confirm>
        {/if}
      </div>

      {#if startError}
        <p class="note bad small" role="alert">{startError}</p>
      {/if}

      {#if sessionDetail && sessionDetail.runs.length > 0}
        <div class="field">
          <span class="small muted">Runs on this session</span>
          <div class="row">
            {#each sessionDetail.runs as r (r.id)}
              <button
                type="button"
                class="btn small"
                class:primary={r.id === selectedRunId}
                aria-pressed={r.id === selectedRunId}
                onclick={() => {
                  selectedRunId = r.id;
                  updateQuery(sessionDetail?.session.id ?? null, r.id);
                }}
              >
                <span class="mono">{shortHash(r.id)}</span> · {RUN_STATUS[r.status].label}
              </button>
            {/each}
          </div>
        </div>
      {/if}
    </div>
  </section>

  <!-- Section 3: Live Run View -->
  <section class="panel" aria-labelledby="lv-run-h">
    <header>
      <h2 id="lv-run-h">
        Live run{#if selectedRunId}{' '}<span class="mono">{shortHash(selectedRunId)}</span>{/if}
      </h2>
      {#if sessionRun}
        <div class="row">
          <Badge tone={RUN_STATUS[sessionRun.status].tone} label={RUN_STATUS[sessionRun.status].label} />
          <Badge tone="warn" label={NOT_RELEASE_QUALIFIED} />
        </div>
      {/if}
    </header>
    <div class="body stack">
      {#if runError}
        <LoadError text="Self-edit run could not be loaded: {runError}" retry={() => void runPoller?.refresh()} />
      {/if}

      {#if !sessionRun && timeline.length === 0}
        <p class="empty">No self-edit run selected yet. Start a run above to inspect edits, scorecard, and transcript.</p>
      {/if}

      {#if sessionRun?.message}
        <p class="note info small break">{sessionRun.message}</p>
      {/if}

      <!-- Edit Timeline -->
      <div class="stack">
        <h3>Edit timeline</h3>
        {#if timeline.length === 0}
          <p class="small muted">No tensor edits recorded yet.</p>
        {:else}
          <div class="table-wrap">
            <table class="data stackable">
              <caption class="sr-only">Ordered live tensor edits and rollback events</caption>
              <thead>
                <tr>
                  <th scope="col">#</th>
                  <th scope="col">Tensor / Op</th>
                  <th scope="col">Hypothesis &amp; Forecast</th>
                  <th scope="col">Quant delta</th>
                  <th scope="col">Spill</th>
                  <th scope="col">Coherence</th>
                  <th scope="col">Status</th>
                </tr>
              </thead>
              <tbody>
                {#each timeline as row (row.key)}
                  <tr>
                    <td data-label="#" class="num">{row.seq}</td>
                    <td data-label="Tensor / Op" class="break">
                      <span class="mono">{row.tensor}</span>
                      <div class="xs muted mono">{row.op}</div>
                    </td>
                    <td data-label="Hypothesis & Forecast" class="break">
                      <div>{row.hypothesis}</div>
                      <div class="xs muted">{row.forecast}</div>
                    </td>
                    <td data-label="Quant delta" class="num">{formatQuantError(row.maxQuantError)}</td>
                    <td data-label="Spill">
                      <Badge tone={row.spillCheckOk ? 'ok' : 'bad'} label={row.spillCheckOk ? 'OK' : 'Spill'} />
                    </td>
                    <td data-label="Coherence">
                      {#if row.coherence === 'pass'}
                        <Badge tone="ok" label="Pass" />
                      {:else if row.coherence === 'fail'}
                        <div class="coherence-fail">
                          <Badge tone="bad" label="Fail" />
                          {#if row.coherenceReason}
                            <div class="xs muted break">{row.coherenceReason}</div>
                          {/if}
                        </div>
                      {:else}
                        <span class="muted">—</span>
                      {/if}
                    </td>
                    <td data-label="Status">
                      {#if row.rollbackBadge}
                        <Badge tone={row.rollbackBadge.tone} label={row.rollbackBadge.label} />
                      {:else}
                        <Badge tone="muted" label="Applied" />
                      {/if}
                    </td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        {/if}
      </div>

      <!-- Scorecard -->
      {#if scorecard}
        <div class="stack">
          <div class="row">
            <h3>Grader &amp; random-control scorecard</h3>
            <Badge
              tone={scorecard.verdict === 'passed' ? 'ok' : 'bad'}
              label={scorecard.verdict === 'passed' ? 'Passed' : 'Rejected'}
            />
            <Badge tone="warn" label={scorecard.qualification_notice || NOT_RELEASE_QUALIFIED} />
          </div>
          <div class="table-wrap">
            <table class="data stackable">
              <caption class="sr-only">Baseline versus candidate paired evaluation counts</caption>
              <thead>
                <tr>
                  <th scope="col">Split</th>
                  <th scope="col">Baseline</th>
                  <th scope="col">Candidate</th>
                  <th scope="col">Improved</th>
                  <th scope="col">Regressed</th>
                  <th scope="col">Net gain</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Target</th>
                  <td data-label="Baseline" class="num">{scorecard.target.baseline_passed} / {scorecard.target.total}</td>
                  <td data-label="Candidate" class="num">{scorecard.target.candidate_passed} / {scorecard.target.total}</td>
                  <td data-label="Improved" class="num">{scorecard.target.improved}</td>
                  <td data-label="Regressed" class="num">{scorecard.target.regressed}</td>
                  <td data-label="Net gain" class="num">{formatSigned(scorecard.target.gain)}</td>
                </tr>
                <tr>
                  <th scope="row">Neighbor</th>
                  <td data-label="Baseline" class="num">{scorecard.neighbor.baseline_passed} / {scorecard.neighbor.total}</td>
                  <td data-label="Candidate" class="num">{scorecard.neighbor.candidate_passed} / {scorecard.neighbor.total}</td>
                  <td data-label="Improved" class="num">{scorecard.neighbor.improved}</td>
                  <td data-label="Regressed" class="num">{scorecard.neighbor.regressed}</td>
                  <td data-label="Net gain" class="num">{formatSigned(scorecard.neighbor.gain)}</td>
                </tr>
                {#if scorecard.held_out}
                  <tr>
                    <th scope="row">Held-out (sealed aggregate)</th>
                    <td data-label="Baseline" class="num">{scorecard.held_out.baseline_passed} / {scorecard.held_out.total}</td>
                    <td data-label="Candidate" class="num">{scorecard.held_out.candidate_passed} / {scorecard.held_out.total}</td>
                    <td data-label="Improved" class="num">{scorecard.held_out.improved}</td>
                    <td data-label="Regressed" class="num">{scorecard.held_out.regressed}</td>
                    <td data-label="Net gain" class="num">{formatSigned(scorecard.held_out.gain)}</td>
                  </tr>
                {/if}
              </tbody>
            </table>
          </div>
          <dl class="kv small">
            <dt>Stability (0.9x)</dt>
            <dd class="num">{formatStabilityScale(0.9, scorecard.stability_0_9x)}</dd>
            <dt>Stability (1.1x)</dt>
            <dd class="num">{formatStabilityScale(1.1, scorecard.stability_1_1x)}</dd>
            <dt>Random controls</dt>
            <dd class="num">
              {scorecard.control_runs.length} control(s){#if scorecard.control_runs.length}{' '}— gains: {scorecard.control_runs.map((c) => formatSigned(controlGain(c))).join(', ')}{/if}
            </dd>
            <dt>Permutation p</dt>
            <dd class="num">{formatPValue(scorecard.permutation_p_value)}</dd>
            <dt>McNemar p</dt>
            <dd class="num">
              {formatPValue(scorecard.mcnemar_p_value)}{#if scorecard.mcnemar_b !== null && scorecard.mcnemar_c !== null}{' '}(b={scorecard.mcnemar_b}, c={scorecard.mcnemar_c}){/if}
            </dd>
            <dt>Holm-adjusted p</dt>
            <dd class="num">{formatPValue(scorecard.holm_adjusted_p_value)}</dd>
            <dt>Qualification</dt>
            <dd><strong>{scorecard.qualification_notice || NOT_RELEASE_QUALIFIED}</strong></dd>
          </dl>
          {#if scorecard.reasons.length}
            <ul class="xs muted">
              {#each scorecard.reasons as reason (reason)}
                <li>{reason}</li>
              {/each}
            </ul>
          {/if}
        </div>
      {/if}

      <!-- Agent Transcript -->
      {#if sessionRun && sessionRun.steps.length > 0}
        <div class="stack">
          <h3>Agent transcript</h3>
          <ol class="transcript">
            {#each sessionRun.steps as rawStep, idx (idx)}
              {@const step = rawStep as Record<string, unknown>}
              {@const calls = stepToolCalls(step)}
              {@const results = stepToolResults(step)}
              <li class="step-card stack">
                <div class="row">
                  <strong class="small">Step {typeof step.step === 'number' ? step.step : idx + 1}</strong>
                  {#if typeof step.finish_reason === 'string'}
                    <span class="xs muted mono">{step.finish_reason}</span>
                  {/if}
                  {#if typeof step.tokens === 'number'}
                    <span class="xs muted num">{step.tokens} tok</span>
                  {/if}
                </div>
                {#if typeof step.reasoning_content === 'string' && step.reasoning_content.trim()}
                  <details class="disclosure">
                    <summary class="xs muted">Reasoning</summary>
                    <pre class="block">{step.reasoning_content}</pre>
                  </details>
                {/if}
                {#if typeof step.content === 'string' && step.content.trim()}
                  <p class="small break">{step.content}</p>
                {/if}
                {#if calls.length}
                  <div class="xs muted">
                    Tool calls: {calls.map((c) => c.name || 'tool').join(', ')}
                  </div>
                {/if}
                {#each results as res, ri (ri)}
                  <div class="tool-res">
                    <div class="row">
                      <span class="xs mono">{res.name || 'tool_result'}</span>
                      {#if resultIsRollback(res.result)}
                        <Badge tone="warn" label="auto_rollback" />
                      {:else if resultIsFailed(res.result)}
                        <Badge tone="bad" label="Failed" />
                      {/if}
                    </div>
                    <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users scroll long JSON output.) -->
                    <pre class="block" tabindex="0">{JSON.stringify(res.result ?? null, null, 2)}</pre>
                  </div>
                {/each}
              </li>
            {/each}
          </ol>
        </div>
      {/if}

      <!-- Operator Export -->
      {#if session}
        <div class="export-box stack">
          <div class="row">
            <h3>Operator export</h3>
            <Badge tone="warn" label={NOT_RELEASE_QUALIFIED} />
          </div>
          <p class="xs muted">
            Writes a new checkpoint containing {scorecard?.verdict === 'passed' && sessionRun ? `the winning diff from run ${shortHash(sessionRun.id)}` : 'the active live edits'}.
            The original checkpoint stays untouched. Exported checkpoints are {NOT_RELEASE_QUALIFIED}.
          </p>
          <div class="grid-3">
            <div class="field">
              <label for="lv-export-path">New output path</label>
              <input
                id="lv-export-path"
                class="input mono"
                type="text"
                placeholder="/path/to/new-checkpoint"
                bind:value={exportPath}
              />
            </div>
            <div class="field">
              <label for="lv-export-label">Label (optional)</label>
              <input id="lv-export-label" class="input" type="text" bind:value={exportLabel} />
            </div>
            <div class="field">
              <label for="lv-export-token">Operator bearer token (optional)</label>
              <input
                id="lv-export-token"
                class="input"
                type="password"
                autocomplete="off"
                bind:value={exportToken}
              />
              <span class="hint">Sent only in the Authorization header and cleared immediately after submit.</span>
            </div>
          </div>
          <div class="row">
            <Confirm
              trigger="Export checkpoint"
              name="Confirm export"
              keep="Cancel export"
              confirm="Confirm export"
              busyLabel="Exporting…"
              triggerClass="primary"
              disabled={!sessionActive || !!exportProblem}
              action={runExport}
              next={() => heading}
            >
              Writes a new checkpoint to <span class="mono break">{exportPath.trim()}</span>. The original checkpoint is not modified. Output is {NOT_RELEASE_QUALIFIED}.
            </Confirm>
            {#if exportProblem && sessionActive}
              <span class="xs muted">{exportProblem}</span>
            {/if}
          </div>
          {#if exportError}
            <p class="note bad small" role="alert">{exportError}</p>
          {/if}
          {#if exportResult}
            <p class="note info small break">
              Exported to <span class="mono">{exportResult.output_path}</span>
              ({exportResult.checkpoint_format.toUpperCase()}, {exportResult.patches_applied} patch(es),
              {exportResult.files_written.length} written, {exportResult.files_linked.length} linked,
              {exportResult.qualification_notice || NOT_RELEASE_QUALIFIED}).
              {#if exportResult.provenance_path}
                Provenance: <span class="mono">{exportResult.provenance_path}</span>.
              {/if}
            </p>
          {/if}

          <details class="disclosure">
            <summary class="small">Export as LoRA adapter (Loom SafeTensors)</summary>
            <div class="stack inner">
              <p class="xs muted">
                Factorizes {scorecard?.verdict === 'passed' && sessionRun ? `the winning diff from run ${shortHash(sessionRun.id)}` : 'the active live patches'}
                against the base Loom SafeTensors checkpoint into PEFT and/or GGUF LoRA adapters at the output path above.
                Exported adapters are recorded in Model Brewery and are {NOT_RELEASE_QUALIFIED}.
              </p>
              <div class="grid-3">
                <div class="field">
                  <label for="lv-lora-format">Adapter format</label>
                  <select id="lv-lora-format" class="input" bind:value={loraFormat}>
                    <option value="both">PEFT + GGUF</option>
                    <option value="peft">PEFT SafeTensors</option>
                    <option value="gguf">llama.cpp GGUF</option>
                  </select>
                </div>
                <div class="field">
                  <label for="lv-lora-rank">Max rank</label>
                  <input id="lv-lora-rank" class="input num" type="number" min="1" max="512" bind:value={loraMaxRank} />
                </div>
                <div class="field">
                  <label for="lv-lora-dtype">Storage dtype</label>
                  <select id="lv-lora-dtype" class="input" bind:value={loraDtype}>
                    <option value="bf16">BF16</option>
                    <option value="f16">FP16</option>
                    <option value="f32">FP32</option>
                  </select>
                </div>
              </div>
              <label class="check small">
                <input type="checkbox" bind:checked={loraExactOnly} />
                Require exact low-rank reconstruction (fail if any tensor exceeds max rank)
              </label>
              <div class="row">
                <Confirm
                  trigger="Export LoRA"
                  name="Confirm LoRA export"
                  keep="Cancel LoRA export"
                  confirm="Confirm LoRA export"
                  busyLabel="Exporting LoRA…"
                  disabled={!sessionActive || !!loraExportProblem}
                  action={runLoraExport}
                  next={() => heading}
                >
                  Writes a LoRA adapter ({loraFormat}, rank ≤ {loraMaxRank}, {loraDtype}) to <span class="mono break">{exportPath.trim()}</span>. Output is {NOT_RELEASE_QUALIFIED}.
                </Confirm>
                {#if loraExportProblem && sessionActive}
                  <span class="xs muted">{loraExportProblem}</span>
                {/if}
              </div>
              {#if loraExportError}
                <p class="note bad small" role="alert">{loraExportError}</p>
              {/if}
              {#if loraExportResult}
                <p class="note info small break">
                  Exported LoRA <span class="mono">{shortHash(loraExportResult.lora_export.id)}</span> to
                  <span class="mono">{loraExportResult.output_path}</span>
                  ({loraExportResult.patches_applied} patch(es), rank ≤ {loraExportResult.report.max_rank_used},
                  {loraExportResult.report.all_exact ? 'exact' : 'low-rank fit'},
                  {loraExportResult.qualification_notice || NOT_RELEASE_QUALIFIED}).
                </p>
              {/if}
            </div>
          </details>
        </div>
      {/if}
    </div>
  </section>

  <!-- Section 4: Quick Tensor Read & Ask -->
  <details class="panel disclosure">
    <summary>Quick tensor read and ask</summary>
    <div class="body stack">
      {#if !sessionActive}
        <p class="small muted">Activate a live session to inspect mapped tensors or run a greedy prompt.</p>
      {:else}
        <div class="grid-2">
          <div class="stack">
            <h3>Inspect tensor slice</h3>
            <div class="row">
              <div class="field grow">
                <label for="lv-tensor-filter">Filter mapped tensors</label>
                <input id="lv-tensor-filter" class="input mono" type="text" placeholder="down_proj" bind:value={tensorFilter} />
              </div>
              <button type="button" class="btn small" aria-disabled={tensorsBusy} onclick={() => void loadTensors()}>
                {tensorsBusy ? 'Listing…' : 'List tensors'}
              </button>
            </div>
            {#if tensorsError}
              <p class="note bad small" role="alert">{tensorsError}</p>
            {/if}
            {#if tensors.length}
              <div class="table-wrap small-table">
                <table class="data">
                  <caption class="sr-only">Mapped tensors in live session</caption>
                  <thead>
                    <tr>
                      <th scope="col">Tensor</th>
                      <th scope="col">Type</th>
                      <th scope="col">Shape</th>
                    </tr>
                  </thead>
                  <tbody>
                    {#each tensors as t (t.name)}
                      <tr>
                        <td>
                          <button type="button" class="link-btn mono break" onclick={() => { readTensorName = t.name; }}>
                            {t.name}
                          </button>
                        </td>
                        <td class="mono">{t.dtype ?? '—'}</td>
                        <td class="num mono">{Array.isArray(t.shape) ? t.shape.join('×') : '—'}</td>
                      </tr>
                    {/each}
                  </tbody>
                </table>
              </div>
            {/if}
            <div class="field">
              <label for="lv-read-tensor">Tensor name</label>
              <input id="lv-read-tensor" class="input mono" type="text" bind:value={readTensorName} />
            </div>
            <div class="grid-3">
              <div class="field">
                <label for="lv-read-row">Row</label>
                <input id="lv-read-row" class="input num" type="number" min="0" bind:value={readRow} />
              </div>
              <div class="field">
                <label for="lv-read-col">Col</label>
                <input id="lv-read-col" class="input num" type="number" min="0" bind:value={readCol} />
              </div>
              <div class="field">
                <label for="lv-read-count">Count</label>
                <input id="lv-read-count" class="input num" type="number" min="1" bind:value={readCount} />
              </div>
            </div>
            <div class="row">
              <button
                type="button"
                class="btn small"
                disabled={!readTensorName.trim()}
                aria-disabled={readBusy}
                onclick={() => void readTensorSlice()}
              >
                {readBusy ? 'Reading…' : 'Read slice'}
              </button>
            </div>
            {#if readError}
              <p class="note bad small" role="alert">{readError}</p>
            {/if}
            {#if readReply}
              <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users scroll tensor read output.) -->
              <pre class="block" tabindex="0">{JSON.stringify(readReply, null, 2)}</pre>
            {/if}
          </div>

          <div class="stack">
            <h3>Greedy prompt test (temperature = 0)</h3>
            <div class="field">
              <label for="lv-ask-prompt">Greedy prompt</label>
              <textarea id="lv-ask-prompt" class="input" rows="4" bind:value={askPrompt}></textarea>
            </div>
            <div class="row">
              <div class="field">
                <label for="lv-ask-max">Max tokens</label>
                <input id="lv-ask-max" class="input num" type="number" min="1" bind:value={askMaxTokens} />
              </div>
              <button
                type="button"
                class="btn small"
                disabled={!askPrompt.trim()}
                aria-disabled={askBusy}
                onclick={() => void askLiveModel()}
              >
                {askBusy ? 'Asking…' : 'Ask live model'}
              </button>
            </div>
            {#if askError}
              <p class="note bad small" role="alert">{askError}</p>
            {/if}
            {#if askReply}
              <div class="stack">
                <p class="xs muted num">
                  HTTP {askReply.status} · cache_n={askReply.cache_n}{#if askReply.finish_reason} · {askReply.finish_reason}{/if} · {formatTime(Date.now())}
                </p>
                <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users scroll model output.) -->
                <pre class="block" tabindex="0">{askReply.content}</pre>
              </div>
            {/if}
          </div>
        </div>
      {/if}
    </div>
  </details>
</div>

<style>
  .head {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
  }
  .plain-fs {
    border: 0;
    margin: 0;
    padding: 0;
  }
  .container-card {
    display: flex;
    align-items: flex-start;
    gap: var(--s-3);
    padding: var(--s-3);
    border: 1px solid var(--line);
    border-radius: var(--r-tile);
    background: var(--surface-2);
    cursor: pointer;
  }
  .container-card.selected {
    border-color: var(--accent);
  }
  .card-body {
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
  }
  .session-card,
  .export-box {
    padding-top: var(--s-3);
    border-top: 1px solid var(--line-soft);
  }
  .inner {
    padding: var(--s-2) 0 var(--s-3);
  }
  .kv {
    display: grid;
    grid-template-columns: minmax(110px, max-content) minmax(0, 1fr);
    gap: 4px var(--s-3);
    margin: 0;
  }
  .kv dt {
    color: var(--muted);
  }
  .kv dd {
    margin: 0;
  }
  .transcript {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--s-3);
  }
  .step-card {
    padding: var(--s-3);
    border: 1px solid var(--line-soft);
    border-left: 3px solid var(--accent);
    border-radius: var(--r-tile);
    background: var(--surface-2);
  }
  .tool-res {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .grow {
    flex: 1 1 200px;
  }
  .small-table {
    max-height: 220px;
    overflow-y: auto;
  }
  .link-btn {
    border: 0;
    background: transparent;
    padding: 0;
    color: var(--accent);
    text-align: left;
    cursor: pointer;
    text-decoration: underline;
  }
  .coherence-fail {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 2px;
  }
  .disclosure > .body {
    padding: var(--s-3) 0 var(--s-4);
  }
  @media (max-width: 640px) {
    .kv {
      grid-template-columns: minmax(0, 1fr);
    }
  }
</style>
