<script lang="ts">
  // Built-in workbench agent (W15). The operator starts a session with a goal
  // and a target model, follows its requests and tool calls, and can cancel it.
  // The agent makes scratch revisions only. Approval stays in Edits.
  import { api, errorText, type Page } from '../lib/api';
  import { brewery } from '../lib/store.svelte';
  import { DetailFocus } from '../lib/detail.svelte';
  import { hashParam, route } from '../lib/route.svelte';
  import { Submission } from '../lib/submit.svelte';
  import { captureResultFocus, focusWhenRemoved } from '../lib/focus';
  import { isActive, kindTitle, modelLabel } from '../lib/format';
  import { keyed } from '../lib/keyed.svelte';
  import { Poller } from '../lib/poller';
  import { appendOlder, mergeNewest } from '../lib/pages';
  import { reuse } from '../lib/reuse';
  import { visibleBlockers, type Blocker } from '../lib/blockers';
  import {
    PROVIDER_KINDS, SESSION_STATUS, entryText, goalProblem, parseProviderSettings, parseSession, parseSessions,
    type ProviderSettings, type SessionDetail, type SessionEntry, type SessionSummary,
  } from '../lib/agent';
  import { agentDraft } from '../lib/form-drafts.svelte';
  import Badge from '../components/Badge.svelte';
  import Blockers from '../components/Blockers.svelte';
  import Confirm from '../components/Confirm.svelte';
  import FieldError from '../components/FieldError.svelte';
  import JobLink from '../components/JobLink.svelte';
  import JobState from '../components/JobState.svelte';
  import ModelSelect from '../components/ModelSelect.svelte';

  const LIST_ACTIVE_MS = 3000;
  const LIST_IDLE_MS = 6000;
  const DETAIL_MS = 1000;
  // Any Library model is a valid target. GGUF models support traces only.
  const TARGET_KINDS = ['hf', 'safetensors', 'gguf'];

  let provider = $state<ProviderSettings | null>(null);
  let providerError = $state<string | null>(null);
  $effect(() => {
    const ac = new AbortController();
    api.agentProvider(ac.signal).then((raw) => { provider = parseProviderSettings(raw); providerError = null; })
      .catch((e) => { if (!ac.signal.aborted) providerError = errorText(e); });
    return () => ac.abort();
  });
  const ready = $derived(!!provider?.provider && provider.keyConfigured);

  // ---- Session list ----
  let sessions = $state.raw<SessionSummary[] | null>(null);
  let listError = $state<string | null>(null);
  /** Cursor of the next older page, or null when all sessions are in the list. */
  let olderCursor = $state<string | null>(null);
  let olderBusy = $state(false);
  let olderError = $state<string | null>(null);
  let olderDone = $state(false);
  let olderElement: HTMLElement | undefined = $state();
  const listPoll = new Poller<Page>({
    load: (signal) => api.agentSessions(signal),
    done: ({ rows, next }) => {
      if (sessions === null) olderCursor = next;
      sessions = reuse(sessions, mergeNewest(sessions ?? [], parseSessions(rows)));
      listError = null;
    },
    failed: (e) => { listError = errorText(e); },
    every: () => sessions?.some((s) => s.status === 'running') ? LIST_ACTIVE_MS : LIST_IDLE_MS,
  });
  $effect(() => {
    listPoll.start();
    return () => listPoll.stop();
  });
  async function loadOlder() {
    if (olderBusy || !olderCursor) return;
    olderBusy = true;
    olderError = null;
    try {
      const { rows, next } = await api.agentSessions(undefined, olderCursor);
      sessions = appendOlder(sessions ?? [], parseSessions(rows));
      olderCursor = next;
      olderDone = true;
    } catch (e) {
      olderError = errorText(e);
    } finally { olderBusy = false; }
  }

  // ---- Selected session, polled while it runs ----
  const selectedId = $derived(hashParam(route.hash, 'session'));
  let detail = $state.raw<SessionDetail | null>(null);
  let detailError = $state<string | null>(null);
  /** The end of a session that the operator follows. */
  let ended = $state('');
  let heading: HTMLElement | undefined = $state();
  const detailFocus = new DetailFocus(() => selectedId, () => heading);
  const detailPoll = new Poller<unknown>({
    load: (signal) => api.agentSession(selectedId!, signal),
    done: (raw) => {
      const next = parseSession(raw);
      if (next) {
        if (detail?.status === 'running' && next.status !== 'running') ended = `The session ended: ${SESSION_STATUS[next.status].label}.`;
        detail = reuse(detail, next);
      }
      detailError = next ? null : 'The controller sent a session in an unknown format.';
    },
    failed: (e) => { detailError = errorText(e); },
    every: () => detail && detail.status !== 'running' && !detailError ? null : DETAIL_MS,
  });
  keyed(() => selectedId, (id) => {
    detail = null;
    detailError = null;
    ended = '';
    if (!id) return;
    void detailPoll.refresh();
    return () => detailPoll.stop();
  });

  // ---- Start ----
  let touched = $state<Record<string, boolean>>({});
  let attempted = $state(false);
  const start = new Submission();
  const problems = $derived.by(() => {
    const out: Blocker[] = [];
    const g = goalProblem(agentDraft.goal);
    if (g) out.push({ field: 'goal', text: g });
    if (!agentDraft.modelId) out.push({ field: 'model', text: 'Select a target model' });
    return out;
  });
  const shown = $derived(visibleBlockers(problems, touched, attempted));
  const goalError = $derived(shown.find((b) => b.field === 'goal')?.text);
  const modelError = $derived(shown.find((b) => b.field === 'model')?.text);
  let startStatus = $state<HTMLElement>();

  async function submit(event: MouseEvent) {
    attempted = true;
    if (problems.length) return;
    const focus = captureResultFocus(event);
    const created = await start.send('agent-session', { goal: agentDraft.goal, model_id: agentDraft.modelId }, async (body, key) => {
      const row = parseSession(await api.startAgentSession(body, key));
      if (!row) throw new Error('The controller did not return a session.');
      return row;
    }, event);
    if (created) {
      agentDraft.goal = '';
      touched = {};
      attempted = false;
      void listPoll.refresh();
      location.hash = `#/agent?session=${encodeURIComponent(created.id)}`;
      // The form can be far above the new session.
      void focus?.(() => heading);
    } else if (start.error) {
      void focus?.(() => startStatus?.querySelector<HTMLElement>('[role="alert"]'));
    }
  }

  // ---- Cancel ----
  async function cancel() {
    const id = detail?.id;
    if (!id) return;
    const row = parseSession(await api.cancelAgentSession(id));
    void listPoll.refresh();
    // The operator can open another session while this request is sent.
    if (row && id === selectedId) {
      if (row.status !== 'running') ended = `The session ended: ${SESSION_STATUS[row.status].label}.`;
      detail = row;
    }
  }

  const jobs = $derived(new Map(brewery.jobs.map((j) => [j.id, j])));
  $effect(() => brewery.want(detail?.job_ids ?? []));
  const activeJobs = $derived((detail?.job_ids ?? []).filter((id) => isActive(jobs.get(id)?.state ?? '')).length);
  /** Older records mix revisions that the session made with those that it only read. */
  const recorded = $derived(!!detail?.provider);
  const models = $derived(brewery.state?.models ?? []);
  const modelName = (id: string) => {
    const m = models.find((x) => x.id === id);
    return m ? modelLabel(m) : id;
  };
  const kindLabel = (k: string) => PROVIDER_KINDS.find((p) => p.id === k)?.label ?? k;
  const short = (id: string) => id.slice(0, 8);
  const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;

  // Memoize formatted tool arguments/results by SessionEntry object reference
  // so polls that keep unchanged entries via reuse() avoid re-running JSON.stringify.
  const entryCache = new WeakMap<SessionEntry, { text: string; total: number | null }>();
  function formattedEntry(e: SessionEntry): { text: string; total: number | null } {
    let cached = entryCache.get(e);
    if (!cached) {
      cached = entryText(e.kind === 'tool_call' ? e.arguments : e.kind === 'tool_result' ? e.result : e.text);
      entryCache.set(e, cached);
    }
    return cached;
  }
</script>

{#snippet value(entry: SessionEntry)}
  {@const shown = formattedEntry(entry)}
  <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users must be able to scroll a long value.) -->
  <pre class="mono xs" tabindex={shown.text.length > 400 ? 0 : undefined}>{shown.text}</pre>
  {#if shown.total}<p class="xs muted">The first {shown.text.length.toLocaleString('en')} of {shown.total.toLocaleString('en')} characters. <a href="/api/agent/sessions/{encodeURIComponent(selectedId ?? '')}">Open the full session (JSON)</a></p>{/if}
{/snippet}

<div class="stack">
  <div class="head">
    <h1 tabindex="-1">Agent</h1>
    <p class="muted small">
      The built-in agent uses a hosted model and all workbench tools to work on a goal. It can trace models and make scratch revisions. It cannot approve a revision. Only an operator approves a publish request in Edits. Agent results are not release-qualified.
    </p>
  </div>

  <div class="layout">
    <div class="stack">
      <section class="panel" aria-labelledby="ag-start-h">
        <header><h2 id="ag-start-h">New session</h2></header>
        <div class="body">
          <form class="stack" novalidate onsubmit={(e) => e.preventDefault()}>
            {#if providerError}
              <p class="note warn small">Provider status is unavailable: {providerError}</p>
            {:else if provider && !ready}
              <p class="note warn small">
                {provider.provider ? 'The provider has no API key.' : 'No provider is set.'}
                <a href="#/settings">Set the agent provider in Settings</a>.
              </p>
            {:else if provider?.provider}
              <p class="small muted">Provider: {kindLabel(provider.provider.kind)}, <span class="mono">{provider.provider.model}</span>. Limit: {provider.provider.max_steps} requests, {provider.provider.max_session_tokens} tokens, {provider.provider.timeout_seconds} seconds.</p>
            {/if}
            <div class="field">
              <label for="ag-goal">Goal</label>
              <textarea id="ag-goal" class="input" rows="4" bind:value={agentDraft.goal}
                aria-invalid={goalError ? 'true' : undefined} aria-describedby={goalError ? 'ag-goal-error ag-goal-hint' : 'ag-goal-hint'}
                onblur={() => (touched.goal = true)}></textarea>
              <FieldError id="ag-goal-error" error={goalError} />
              <span class="hint" id="ag-goal-hint">Tell the agent what to find or change. Up to 4096 bytes. The controller sends the goal and tool results to the hosted provider. Do not include secrets.</span>
            </div>
            <ModelSelect bind:value={agentDraft.modelId} kinds={TARGET_KINDS} label="Target model" id="ag-model"
              hint="The agent gets this model as context. Scratch revisions need a SafeTensors model. A GGUF model supports traces." error={modelError} onblur={() => (touched.model = true)} />
            {#if attempted}<Blockers blockers={problems} />{/if}
            <div class="row">
              <button class="btn primary" type="button" disabled={start.busy} aria-busy={start.busy} onclick={submit}>{start.busy ? 'Starting…' : 'Start session'}</button>
            </div>
            <div aria-live="polite" class="xs" bind:this={startStatus}>
              {#if start.error}<p class="note bad" role="alert" tabindex="-1">{start.error}</p>{/if}
            </div>
          </form>
        </div>
      </section>

      <section class="panel" aria-labelledby="ag-list-h">
        <header><h2 id="ag-list-h">Sessions</h2>{#if sessions}<span class="xs muted">{sessions.length}{olderCursor ? ' newest' : ''}</span>{/if}</header>
        <div class="body">
          {#if listError}<p class="note warn small" role="alert">Could not read agent sessions: {listError}</p>{/if}
          {#if sessions === null && !listError}<p class="small muted">Loading…</p>
          {:else if sessions && !sessions.length}<p class="empty">No agent sessions.</p>
          {:else if sessions}
            <ul class="sessions">
              {#each sessions as s (s.id)}
                {@const st = SESSION_STATUS[s.status]}
                <li>
                  <a class="node" href="#/agent?session={encodeURIComponent(s.id)}" aria-current={s.id === selectedId ? 'true' : undefined}
                    onclick={(event) => detailFocus.pick(event, s.id === selectedId)}>
                    <span class="line1"><span class="goal">{s.goal}</span><Badge tone={st.tone} label={st.label} /></span>
                    <span class="xs muted break">{modelName(s.model_id)} · {plural(s.steps, 'request')} · {plural(s.scratch_ids.length, 'revision')}</span>
                  </a>
                </li>
              {/each}
            </ul>
            {#if olderCursor}<button type="button" class="btn small" aria-disabled={olderBusy} onclick={loadOlder} {@attach focusWhenRemoved(() => olderElement)}>{olderBusy ? 'Reading…' : 'Show older sessions'}</button>{/if}
            <p class="xs muted" role="status" tabindex="-1" bind:this={olderElement}>{olderDone && !olderCursor ? 'All sessions are in the list.' : ''}</p>
            {#if olderError}<p class="note warn small" role="alert">Could not read older sessions: {olderError}</p>{/if}
          {/if}
        </div>
      </section>
    </div>

    <section class="panel detail" aria-labelledby="ag-detail-h">
      {#if !selectedId}
        <header><h2 id="ag-detail-h" tabindex="-1" bind:this={heading}>Session</h2></header>
        <div class="body"><p class="empty">Start a session or select one in the list.</p></div>
      {:else}
        {@const st = detail ? SESSION_STATUS[detail.status] : null}
        <header>
          <h2 id="ag-detail-h" tabindex="-1" bind:this={heading}>Session <span class="mono">{short(selectedId)}</span></h2>
          {#if st}<Badge tone={st.tone} label={st.label} />{/if}
        </header>
        <div class="body stack">
          <p class="sr-only" role="status">{ended}</p>
          {#if detailError}<p class="note warn small" role="alert">Could not read the session: {detailError}</p>{/if}
          {#if !detail && !detailError}<p class="small muted">Loading…</p>{/if}
          {#if detail}
            <p class="goal-text">{detail.goal}</p>
            <dl class="kv small">
              <dt>Target model</dt><dd class="break">{modelName(detail.model_id)}</dd>
              {#if detail.provider}
                <dt>Provider</dt><dd class="break">{kindLabel(detail.provider.kind)}, <span class="mono">{detail.provider.model}</span></dd>
                <dt>Progress</dt><dd class="num" aria-live="polite">{detail.steps} of {detail.provider.max_steps} requests, {detail.tokens} of {detail.provider.max_session_tokens} tokens</dd>
              {:else}
                <dt>Progress</dt><dd class="num" aria-live="polite">{plural(detail.steps, 'request')}, {detail.tokens} tokens. The record has no provider or limits.</dd>
              {/if}
              {#if detail.message}<dt>Message</dt><dd>{detail.message}</dd>{/if}
            </dl>
            {#if detail.status === 'running'}
              {#key detail.id}
                <div>
                <Confirm trigger="Cancel session" name="Confirm cancel" keep="Keep running" confirm="Confirm cancel" busyLabel="Cancelling…"
                  small={false} boxed action={cancel} next={() => heading}>
                  The agent sends no more requests. A tool that already started can finish, and queued jobs continue. Cancel those jobs separately.
                </Confirm>
                </div>
              {/key}
            {:else if activeJobs}
              <p class="note warn small">{activeJobs === 1 ? '1 job of this session is' : `${activeJobs} jobs of this session are`} still active. The end of a session does not stop its jobs. Open a job below to cancel it.</p>
            {/if}

            <div>
              <h3>{recorded ? 'Revisions this session made' : 'Revisions seen in this session'}</h3>
              {#if detail.scratch_ids.length}
                <ul class="refs">
                  {#each detail.scratch_ids as rev (rev)}
                    <li><a href="#/edits?rev={encodeURIComponent(rev)}">Open revision <span class="mono">{short(rev)}</span> in Edits</a></li>
                  {/each}
                </ul>
                <p class="xs muted">{#if !recorded}This record is from an earlier release. The list can include revisions that the session only read, and it can omit revisions that its jobs made.{' '}{/if}Only an operator approves a publish request in Edits. Review the checks there first.</p>
              {:else}
                <p class="small muted">{recorded ? (detail.status === 'running' ? 'None yet.' : 'None.') : 'None in the record. A job of this session can have made one.'}</p>
              {/if}
            </div>

            <div>
              <h3>Jobs this session queued</h3>
              {#if detail.job_ids.length}
                <ul class="refs">
                  {#each detail.job_ids as id (id)}
                    {@const job = jobs.get(id)}
                    <li class="row"><span>{job ? kindTitle(job.kind) : 'Job'} <JobLink {id} label={short(id)} /></span>{#if job}<JobState {job} />{/if}</li>
                  {/each}
                </ul>
              {:else if recorded}
                <p class="small muted">{detail.status === 'running' ? 'None yet.' : 'None.'}</p>
              {:else}
                <p class="small muted">The record of this session does not name its jobs. See <a href="#/queue">Jobs</a>.</p>
              {/if}
            </div>

            <div>
              <h3>Transcript</h3>
              {#if !detail.entries.length}
                <p class="small muted">{detail.status === 'running' ? 'Waiting for the first reply.' : 'No entries.'}</p>
              {:else}
                <ol class="entries">
                  {#each detail.entries as e, i (i)}
                    <li class="entry {e.kind}" class:failed={e.kind === 'tool_result' && e.failed}>
                      {#if e.kind === 'assistant'}
                        <p class="label xs">Agent</p>
                        <p class="text">{e.text}</p>
                      {:else if e.kind === 'tool_call'}
                        <p class="label xs"><span>Tool call: <span class="mono">{e.name}</span></span>{#if e.changesState}<Badge tone="warn" label="Changes state" />{/if}</p>
                        {@render value(e)}
                      {:else}
                        <p class="label xs"><span>Tool result: <span class="mono">{e.name}</span></span>{#if e.failed}<Badge tone="bad" label="Failed" />{/if}</p>
                        {@render value(e)}
                      {/if}
                    </li>
                  {/each}
                </ol>
              {/if}
              {#if detail.status === 'running'}<p class="xs muted">Updates every second while the session runs.</p>{/if}
            </div>
          {/if}
        </div>
      {/if}
    </section>
  </div>
</div>

<style>
  .head {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .layout {
    display: grid;
    grid-template-columns: minmax(280px, 1fr) minmax(0, 2fr);
    gap: var(--s-4);
    align-items: start;
  }
  @media (max-width: 960px) {
    .layout {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  .panel > header {
    gap: var(--s-2);
  }
  textarea {
    resize: vertical;
    min-height: 88px;
  }
  .sessions,
  .refs,
  .entries {
    list-style: none;
    margin: 0;
    padding: 0;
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
  }
  .node:hover {
    background: var(--accent-soft);
  }
  .node[aria-current='true'] {
    border-color: var(--accent);
    box-shadow: inset 3px 0 0 var(--accent);
  }
  .line1 {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: var(--s-2);
  }
  .goal {
    min-width: 0;
    overflow: hidden;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow-wrap: anywhere;
  }
  .goal-text {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
  .break {
    overflow-wrap: anywhere;
  }
  .kv {
    display: grid;
    grid-template-columns: minmax(96px, max-content) minmax(0, 1fr);
    gap: 4px var(--s-3);
    margin: 0;
  }
  .kv dt {
    color: var(--muted);
  }
  .kv dd {
    margin: 0;
  }
  h2:focus {
    outline: none;
  }
  h3 {
    font-size: var(--fs-md);
    font-weight: 600;
    margin-bottom: var(--s-1);
  }
  .refs li {
    padding: 2px 0;
  }
  .entries {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
  }
  .entry {
    border-left: 3px solid var(--line-strong);
    padding: var(--s-1) 0 var(--s-1) var(--s-3);
  }
  .entry.assistant {
    border-left-color: var(--accent);
  }
  .entry.tool_result {
    border-left-color: var(--line);
  }
  .entry.failed {
    border-left-color: var(--bad);
  }
  .label {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 2px var(--s-2);
    color: var(--text-2);
    font-weight: 600;
    margin-bottom: 2px;
  }
  .text {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
  pre {
    margin: 0;
    padding: var(--s-2);
    background: var(--surface-2);
    border-radius: var(--r-sm);
    max-height: 240px;
    overflow: auto;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
</style>
