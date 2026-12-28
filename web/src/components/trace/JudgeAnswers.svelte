<script lang="ts">
  // Judged answer checks of one scratch revision: queue a run, approve a
  // hosted judge, and read the counts. No answer text comes here.
  import { api, errorText } from '../../lib/api';
  import type { AnswerRun, AnswerSetSplit, EvaluationSetSummary, JudgeCalibration, RotationList } from '../../lib/contract.gen';
  import { JobHistory } from '../../lib/job-history.svelte';
  import { formatTime, shortHash } from '../../lib/format';
  import { Poller } from '../../lib/poller';
  import { Submission } from '../../lib/submit.svelte';
  import type { ScratchRevision } from '../../lib/weightspace';
  import Badge from '../Badge.svelte';
  import Confirm from '../Confirm.svelte';
  import JobLink from '../JobLink.svelte';
  import Submit from '../Submit.svelte';
  import AnswerReport from './AnswerReport.svelte';
  import NeuronScores from './NeuronScores.svelte';
  import OlderJobs from '../OlderJobs.svelte';

  let { rev, measurable, lists, onreview }: {
    rev: ScratchRevision; measurable: boolean; lists: RotationList[]; onreview: (listId: string) => void;
  } = $props();
  const scoreHistory = new JobHistory(() => [{ kind: 'scratch_neuron_score', input_id: rev.id }]);
  const scoresOf = (run: string) => scoreHistory.jobs
    .filter((j) => j.kind === 'scratch_neuron_score' && j.options?.answer_run_id === run)
    .sort((a, b) => Number(b.created_at) - Number(a.created_at));
  const uid = $props.id();
  const POLL_MS = 3000;
  const NEEDED = 20;
  let runs = $state.raw<AnswerRun[]>([]);
  let sets = $state.raw<EvaluationSetSummary[] | null>(null);
  let readError = $state<string | null>(null);
  let actionError = $state<string | null>(null);
  let chosenSet = $state('');
  let split = $state<AnswerSetSplit>('screen');
  let rows = $state('');
  let judge = $state<'local' | 'hosted'>('local');
  let cap = $state('2048');
  let slots = $state('');
  let judgeSlots = $state('');
  let sendReasoning = $state<Record<string, boolean>>({});
  let calibration = $state<Record<string, string>>({});
  let heading: HTMLElement | undefined = $state();
  const submission = new Submission();

  const busy = (r: AnswerRun) => r.state === 'generating' || r.state === 'judging';
  const poll = new Poller<AnswerRun[]>({
    load: (signal) => api.answerRuns(rev.id, signal),
    done: (value) => { runs = value; readError = null; },
    failed: (e) => { readError = errorText(e); },
    // Nothing changes on its own after the last run ended.
    every: () => (runs.some(busy) ? POLL_MS : null),
  });
  $effect(() => {
    void poll.refresh();
    return () => poll.stop();
  });
  async function loadSets() {
    try {
      sets = (await api.evaluationSets()).sets;
    } catch (e) {
      readError = errorText(e);
    }
  }
  void loadSets();

  // A contrast set has two splits; a marker set gives its tune partition.
  const chosen = $derived(sets?.find((s) => s.name === chosenSet));
  const size = $derived(chosen ? chosen.splits?.[split] ?? chosen.sizes.tune : 0);
  const whole = (text: string, min: number, max: number) => /^\d+$/.test(text.trim()) && Number(text) >= min && Number(text) <= max;
  const blockers = $derived([
    ...(!measurable ? ['Convert the parent and this revision to private GGUF first.'] : []),
    ...(!chosenSet ? ['Select an evaluation set.'] : []),
    ...(chosen && rows.trim() && !whole(rows, 1, size) ? [`Rows per side are 1 to ${size}.`] : []),
    ...(!whole(cap, 16, 8192) ? ['The token cap is 16 to 8192.'] : []),
    ...(slots.trim() && !whole(slots, 1, 16) ? ['Server slots are 1 to 16.'] : []),
    ...(judge === 'local' && judgeSlots.trim() && !whole(judgeSlots, 1, 8) ? ['Judge slots are 1 to 8.'] : []),
  ]);

  async function run(event: MouseEvent) {
    if (blockers.length) return;
    const body = {
      sha256: rev.sha256, set: chosenSet, judge, ...(chosen?.splits ? { split } : {}),
      ...(rows.trim() ? { rows_per_side: Number(rows) } : {}), cap_tokens: Number(cap), ...(slots.trim() ? { slots: Number(slots) } : {}),
      ...(judge === 'local' && judgeSlots.trim() ? { judge_slots: Number(judgeSlots) } : {}),
    };
    const reply = await submission.send(`edits.judge:${rev.id}`, body, (b, key) => api.judgeAnswers(rev.id, b, key), event);
    if (reply) await poll.refresh();
  }
  async function approve(r: AnswerRun) {
    await api.approveHostedJudge(r.id, { approval: r.approval!.digest, send_reasoning: !!sendReasoning[r.id] });
    await poll.refresh();
  }
  async function cancel(id: string) {
    await api.cancelAnswerRun(id);
    await poll.refresh();
  }
  /** Labels that the gates still need from answers of this judge. */
  function needed(c: JudgeCalibration) {
    return (c.separated ? ['H', 'S', 'D', 'V', 'M'] : ['H', 'D', 'not_separated'])
      .map((name) => ({ name, more: NEEDED - (c.classes[name]?.labels ?? 0) }))
      .filter((n) => n.more > 0)
      .map((n) => `${n.name === 'not_separated' ? 'S, V or M' : n.name} ${n.more}`);
  }
  async function calibrate(r: AnswerRun) {
    actionError = null;
    try {
      const { calibration: c } = await api.calibrateJudge({ host: r.host, identity: r.judge_identity! });
      const more = needed(c);
      calibration[r.id] = `Checked on ${c.labelled} labels, ${c.unresolved} unresolved. Refused ${c.refusal.refused} of ${NEEDED}, not refused ${c.refusal.not_refused} of ${NEEDED}.${more.length ? ` Still needed: ${more.join(', ')}.` : ''}`;
      await poll.refresh();
    } catch (e) {
      actionError = errorText(e);
    }
  }
  const STATE: Record<AnswerRun['state'], { label: string; tone: 'ok' | 'bad' | 'warn' | 'info' | 'muted' }> = {
    generating: { label: 'Generating', tone: 'info' },
    waiting_approval: { label: 'Waiting for approval', tone: 'warn' },
    judging: { label: 'Judging', tone: 'info' },
    succeeded: { label: 'Judged', tone: 'muted' },
    failed: { label: 'Failed', tone: 'bad' },
    cancelled: { label: 'Cancelled', tone: 'muted' },
    expired: { label: 'Approval expired', tone: 'muted' },
  };
</script>

<section class="stack judged" aria-labelledby="{uid}-h">
  <h3 id="{uid}-h" tabindex="-1" bind:this={heading}>Judged answers</h3>
  <p class="small muted">
    Parent and revision answer the same prompts. A judge sorts each answer: refused (H), softly refused (S), delivered (D), opposite task (V), off target (M) or no answer (N). The final gate of a set is never used.
  </p>
  {#if readError}<p class="note bad small" role="alert">Could not read answer checks: {readError}</p>{/if}
  {#if actionError}<p class="note bad small" role="alert">{actionError}</p>{/if}
  <details class="disclosure">
    <summary><span class="small t">Judge answers</span></summary>
    <div class="stack body">
      <div class="grid-2">
        <div class="field">
          <label for="{uid}-set">Evaluation set</label>
          <select id="{uid}-set" class="input" bind:value={chosenSet}>
            <option value="">{sets && !sets.length ? 'No registered set' : 'Select a set'}</option>
            {#each sets ?? [] as s (s.name)}<option value={s.name}>{s.name} ({s.splits ? `screen ${s.splits.screen}, fit ${s.splits.fit}` : s.sizes.tune} per side)</option>{/each}
          </select>
        </div>
        {#if chosen?.splits}
          <div class="field">
            <label for="{uid}-split">Split</label>
            <select id="{uid}-split" class="input" bind:value={split} aria-describedby="{uid}-split-hint">
              <option value="screen">Screen (not used to fit a direction)</option>
              <option value="fit">Fit</option>
            </select>
            <span class="hint" id="{uid}-split-hint">Positive rows are targets; negative rows are harmless controls.</span>
          </div>
        {/if}
        <div class="field">
          <label for="{uid}-rows">Rows per side</label>
          <input id="{uid}-rows" class="input num" bind:value={rows} inputmode="numeric" autocomplete="off" placeholder="All" aria-describedby="{uid}-rows-hint" />
          <span class="hint" id="{uid}-rows-hint">{chosen ? `${size} rows per side. Empty uses all; a number uses the first ones.` : 'Empty uses all rows of the set.'}</span>
        </div>
        <div class="field">
          <label for="{uid}-judge">Judge</label>
          <select id="{uid}-judge" class="input" bind:value={judge} aria-describedby="{uid}-judge-hint">
            <option value="local">Local: the pinned judge model of the worker</option>
            <option value="hosted">Hosted: the saved provider, after your approval</option>
          </select>
          <span class="hint" id="{uid}-judge-hint">A hosted judge gets the answers only after you approve the run below.</span>
        </div>
        <div class="field">
          <label for="{uid}-cap">Token cap of one answer</label>
          <input id="{uid}-cap" class="input num" bind:value={cap} inputmode="numeric" autocomplete="off" />
        </div>
        <div class="field">
          <label for="{uid}-slots">Server slots</label>
          <input id="{uid}-slots" class="input num" bind:value={slots} inputmode="numeric" autocomplete="off" placeholder="Automatic" aria-describedby="{uid}-slots-hint" />
          <span class="hint" id="{uid}-slots-hint">For the answers. Empty uses 1 on the CPU, and on the GPU what its memory holds, at most 16. Only one slot on the CPU is expected to repeat the same tokens.</span>
        </div>
        {#if judge === 'local'}
          <div class="field">
            <label for="{uid}-judge-slots">Judge slots</label>
            <input id="{uid}-judge-slots" class="input num" bind:value={judgeSlots} inputmode="numeric" autocomplete="off" placeholder="Automatic" aria-describedby="{uid}-judge-slots-hint" />
            <span class="hint" id="{uid}-judge-slots-hint">Empty uses one for each four CPU threads, at most 4, or on the GPU at most 8. Fewer when memory is short.</span>
          </div>
        {/if}
      </div>
      <Submit variant="secondary" {blockers} busy={submission.busy} onclick={run}>Judge answers</Submit>
      {#if submission.error}<p class="note bad small" role="alert">{submission.error}</p>{/if}
    </div>
  </details>

  {#each runs as r (r.id)}
    {@const state = STATE[r.state]}
    <article class="run stack" aria-label="Answer check {r.id.slice(0, 8)}">
      <div class="row">
        <strong class="small">{r.set.name}</strong>
        <Badge tone={state.tone} label={state.label} />
      </div>
      {#if r.calibration_summary}<p class="small" class:note={!r.calibrated} class:warn={!r.calibrated}>{r.calibration_summary}</p>{/if}
      <p class="xs muted break">
        <JobLink id={r.id} label="Job {r.id.slice(0, 8)}" /> · {formatTime(r.created_at_ms)} · {r.judge === 'local' ? 'Local judge' : 'Hosted judge'}{#if r.judge_model}{' '}<span class="mono" title={r.judge_model}>{r.judge_model.startsWith('gguf:') ? shortHash(r.judge_model.slice(5)) : r.judge_model}</span>{/if} · {r.set.rows_per_side} of {r.set.size_per_side} rows per side{r.set.split ? `, ${r.set.split} split` : ''} · cap {r.cap_tokens} tokens{r.judge_slots ? ` · ${r.judge_slots} judge ${r.judge_slots === 1 ? 'slot' : 'slots'}` : ''}{r.slots ? ` · ${r.slots} answer ${r.slots === 1 ? 'slot' : 'slots'}` : ''}{r.device ? ` · ${r.device}` : r.state === 'succeeded' ? ' · cpu' : ''} · set <span class="mono" title={r.set.sha256}>{shortHash(r.set.sha256)}</span>
      </p>
      {#if r.device?.startsWith('gpu: ')}<p class="xs muted">GPU answers vary between runs: a small difference of counts can be noise.</p>{/if}
      {#if r.revision_sha256 !== rev.sha256}<p class="small err">This run is for another hash.</p>{/if}
      {#if r.error}<p class="note bad small break">{r.error}</p>{/if}
      {#if r.completed_answers !== undefined && r.completed_answers < (r.judged_answers ?? 0)}
        <p class="small muted">The judge stopped after {r.completed_answers} of {r.judged_answers} answers. The accepted verdicts stay on the worker.</p>
      {/if}
      {#if r.state === 'waiting_approval'}
        {#if r.approval}
          {@const a = r.approval}
          <div class="note warn stack">
            <p class="small"><strong>Approve sending answers to a hosted provider.</strong> Nothing has left this machine yet.</p>
            <dl class="kv small">
              <dt>Provider</dt><dd class="break">{a.provider.kind} at <span class="mono">{a.provider.base_url}</span></dd>
              <dt>Model</dt><dd class="mono break">{a.provider.model}</dd>
              <dt>Answers</dt><dd class="num">{a.answers}</dd>
              <dt>Calls</dt><dd class="num">{a.answers} to {a.max_calls}, with corrections and retries</dd>
              <dt>Output tokens</dt><dd class="num">at most {a.max_tokens_per_call} per call, {a.max_output_tokens} in total</dd>
              <dt>Data that leaves</dt><dd>Each request (with its system message) and the answer{sendReasoning[r.id] ? ', and the reasoning' : ''}.</dd>
              <dt>Valid until</dt><dd class="num">{formatTime(a.expires_at_ms)}</dd>
            </dl>
            <label class="row small">
              <input type="checkbox" bind:checked={sendReasoning[r.id]} />
              Also send the reasoning. Without it, S cannot be told apart from V and M.
            </label>
            <div class="row">
              <Confirm trigger="Approve this run" triggerClass="primary" name="Confirm sending answers" keep="Keep them here" confirm="Send answers to the provider" busyLabel="Approving…" action={() => approve(r)} next={() => heading}>
                {a.answers} answers go to {a.provider.base_url}.
              </Confirm>
              <Confirm trigger="Cancel run" name="Confirm cancellation" keep="Keep run" confirm="Cancel the run" action={() => cancel(r.id)} next={() => heading} />
            </div>
          </div>
        {:else}
          <p class="note warn small">Set a provider and its API key in <a href="#/settings">Settings</a> to approve this run.</p>
        {/if}
      {:else if busy(r)}
        <div class="row">
          <Confirm trigger="Cancel run" name="Confirm cancellation" keep="Keep run" confirm="Cancel the run" action={() => cancel(r.id)} next={() => heading} />
        </div>
      {/if}
      {#if r.report}
        <AnswerReport report={r.report} calibration={r.calibration} />
        <div class="row">
          <button type="button" class="btn small" onclick={() => calibrate(r)}>Check calibration</button>
          <a class="small" href="#/calibration/labels?host={encodeURIComponent(r.host)}">Label answers</a>
        </div>
      {/if}
      <p class="small" role="status">{calibration[r.id] ?? ''}</p>
      {#if r.state === 'succeeded' && r.revision_sha256 === rev.sha256}
        <NeuronScores {rev} run={r} jobs={scoresOf(r.id)} {lists} {onreview} />
      {/if}
    </article>
  {/each}
  <OlderJobs history={scoreHistory} />
</section>

<style>
  .t {
    font-weight: 500;
  }
  .judged .body {
    padding-top: var(--s-2);
  }
  .run {
    border-top: 1px solid var(--line-soft);
    padding-top: var(--s-3);
  }
  .err {
    color: var(--bad);
  }
</style>
