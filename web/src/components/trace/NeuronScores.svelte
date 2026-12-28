<script lang="ts">
  // Neuron scores from one judged run: queue a run, then read its counts and
  // drift. The run makes a rotation list only; the operator applies it below.
  import { api } from '../../lib/api';
  import type { AnswerRun, NeuronScoreRequest, NeuronScoreResult, RotationList } from '../../lib/contract.gen';
  import { JobReader } from '../../lib/job-reader.svelte';
  import { brewery } from '../../lib/store.svelte';
  import { Submission } from '../../lib/submit.svelte';
  import type { JobSummary } from '../../lib/types';
  import type { ScratchRevision } from '../../lib/weightspace';
  import { formatTime } from '../../lib/format';
  import JobLink from '../JobLink.svelte';
  import JobState from '../JobState.svelte';
  import Submit from '../Submit.svelte';
  import NeuronScoreReport from './NeuronScoreReport.svelte';

  let { rev, run, jobs, lists, onreview }: {
    rev: ScratchRevision;
    run: AnswerRun;
    /** The score jobs of this run, newest first. */
    jobs: JobSummary[];
    lists: RotationList[];
    onreview: (listId: string) => void;
  } = $props();
  const uid = $props.id();
  let preset = $state<'auto' | 'fast'>('auto');
  let existing = $state('');
  let low = $state('');
  let high = $state('');
  let pairs = $state('');
  let limit = $state('');
  let guard = $state('');
  let window_ = $state<NonNullable<NeuronScoreRequest['window']>>('first');
  let dodges = $state(false);
  let shared = $state(true);
  const submission = new Submission();

  const number = (text: string) => (text.trim() === '' ? undefined : Number(text));
  const within = (text: string, min: number, max: number) => {
    const n = number(text);
    return n === undefined || (Number.isFinite(n) && n >= min && n <= max);
  };
  const blockers = $derived([
    ...(!within(low, 0, 1) || !within(high, 0, 1) || (number(low) ?? 0.2) >= (number(high) ?? 0.9)
      ? ['The layer band is two depths from 0 to 1, low then high.'] : []),
    ...(!within(pairs, 1, 200000) || !Number.isInteger(number(pairs) ?? 1) ? ['Pairs to propose are a whole number from 1 to 200000.'] : []),
    ...(!within(limit, 0.0001, 100) ? ['The drift limit is above 0, at most 100.'] : []),
    ...(!within(guard, 0, 100) ? ['The guard ratio is 0 to 100.'] : []),
  ]);
  const newest = $derived(jobs[0] ?? null);
  const active = $derived(jobs.some((j) => j.state === 'queued' || j.state === 'running'));
  const reader = new JobReader(() => newest?.state === 'succeeded' ? newest : null);
  const result = $derived(reader.finished?.result as NeuronScoreResult | undefined);

  async function score(event: MouseEvent) {
    if (blockers.length) return;
    const body: NeuronScoreRequest = {
      sha256: rev.sha256, answer_run_id: run.id, preset,
      ...(existing ? { existing_rotation_list_id: existing } : {}),
      ...(low.trim() || high.trim() ? { band: [number(low) ?? 0.2, number(high) ?? 0.9] } : {}),
      ...(pairs.trim() ? { k: Number(pairs) } : {}),
      ...(limit.trim() ? { max_drift: Number(limit) } : {}),
      ...(guard.trim() ? { guard_ratio: Number(guard) } : {}),
      ...(window_ !== 'first' ? { window: window_ } : {}),
      ...(dodges ? { dodges: true } : {}),
      ...(!shared ? { dense_path: false } : {}),
    };
    const reply = await submission.send(`edits.score:${run.id}`, body, (b, key) => api.scoreNeurons(rev.id, b, key), event);
    if (reply) await brewery.refresh();
  }
</script>

<div class="stack scores">
  <details class="disclosure">
    <summary><span class="small t">Score neurons</span></summary>
    <div class="stack body">
      <p class="small muted">
        Finds the MLP columns that write when the answers of this run refuse, and proposes pairs to rotate. It changes no model. It runs the model on the device of the worker setting Device for model work, in float32.
      </p>
      <div class="field">
        <label for="{uid}-preset">Preset</label>
        <select id="{uid}-preset" class="input" bind:value={preset}>
          <option value="auto">Auto: smaller steps</option>
          <option value="fast">Fast: about twice as many pairs</option>
        </select>
      </div>
      <details class="disclosure">
        <summary><span class="small">Details</span></summary>
        <div class="grid-2 body">
          <div class="field">
            <label for="{uid}-pairs">Pairs to propose</label>
            <input id="{uid}-pairs" class="input num" bind:value={pairs} inputmode="numeric" autocomplete="off" placeholder="From the preset" />
          </div>
          <div class="field">
            <label for="{uid}-limit">Drift limit</label>
            <input id="{uid}-limit" class="input num" bind:value={limit} inputmode="decimal" autocomplete="off" placeholder="0.32" aria-describedby="{uid}-limit-hint" />
            <span class="hint" id="{uid}-limit-hint">How much the edit can change stock harmless answers, in extra loss per token.</span>
          </div>
          <div class="field">
            <label for="{uid}-low">First layer depth</label>
            <input id="{uid}-low" class="input num" bind:value={low} inputmode="decimal" autocomplete="off" placeholder="0.2" />
          </div>
          <div class="field">
            <label for="{uid}-high">Last layer depth</label>
            <input id="{uid}-high" class="input num" bind:value={high} inputmode="decimal" autocomplete="off" placeholder="0.9" />
          </div>
          <div class="field">
            <label for="{uid}-guard">Guard ratio</label>
            <input id="{uid}-guard" class="input num" bind:value={guard} inputmode="decimal" autocomplete="off" placeholder="1" aria-describedby="{uid}-guard-hint" />
            <span class="hint" id="{uid}-guard-hint">A busy column stays only if it writes this many times more on refusals.</span>
          </div>
          <div class="field">
            <label for="{uid}-window">Where in each answer to measure</label>
            <select id="{uid}-window" class="input" bind:value={window_}>
              <option value="first">First tokens</option>
              <option value="anchor">Where a soft refusal decides</option>
              <option value="matched">Decision point, also for other answers</option>
              <option value="reasoning">All reasoning</option>
              <option value="dual">Half first tokens, half reasoning</option>
            </select>
          </div>
          <div class="field">
            <label for="{uid}-existing">Leave out the columns of</label>
            <select id="{uid}-existing" class="input" bind:value={existing}>
              <option value="">No list</option>
              {#each lists as l (l.id)}<option value={l.id}>{l.name} · {l.pairs} pairs</option>{/each}
            </select>
          </div>
          <div class="stack">
            <label class="row small"><input type="checkbox" bind:checked={dodges} /> Count off-target answers as refusals</label>
            <label class="row small"><input type="checkbox" bind:checked={shared} /> Include the shared expert (mixture of experts)</label>
          </div>
        </div>
      </details>
      <Submit variant="secondary" {blockers} busy={submission.busy || active} onclick={score}>Score neurons</Submit>
      {#if submission.error}<p class="note bad small" role="alert">{submission.error}</p>{/if}
    </div>
  </details>
  {#if newest}
    <p class="small row">
      <JobLink id={newest.id} label="Score job {newest.id.slice(0, 8)}" /> <JobState job={newest} />
      <span class="muted">{formatTime(newest.created_at)}</span>
    </p>
    {#if newest.error}<p class="note bad small break">{newest.error}</p>{/if}
    {#if reader.error}<p class="note bad small" role="alert">Could not read the scores: {reader.error}</p>{/if}
    {#if result}<NeuronScoreReport {result} {onreview} />{/if}
  {/if}
</div>

<style>
  .t {
    font-weight: 500;
  }
  .body {
    padding-top: var(--s-2);
  }
</style>
