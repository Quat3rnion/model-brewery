<script lang="ts">
  // Operator checks of one scratch revision, with optional limits. The
  // controller applies the limits; without one, a check reports "measured".
  import { api } from '../../lib/api';
  import { brewery } from '../../lib/store.svelte';
  import { captureResultFocus, focusAfterRemoval } from '../../lib/focus';
  import { obj } from '../../lib/reports';
  import { BOUNDS, BOUND_LABEL, buildThresholds, bundleLimits, CHECK_METRICS, metricLabel, type LimitForm } from '../../lib/scratch';
  import { Submission } from '../../lib/submit.svelte';
  import type { ScratchRevision } from '../../lib/weightspace';
  import JobLink from '../JobLink.svelte';
  import Submit from '../Submit.svelte';

  let { rev, measurable, onchecked }: { rev: ScratchRevision; measurable: boolean; onchecked: () => void } = $props();
  const uid = $props.id();
  let seq = 0;
  const blank = (over: Partial<LimitForm> = {}): LimitForm => ({ key: `l${seq++}`, check: 'behavior', metric: 'perplexity', bound: 'max_increase', value: '', ...over });
  let rows = $state<LimitForm[]>([]);
  let accepted = $state<{ jobId: string | null } | null>(null);
  const submission = new Submission();
  const built = $derived(buildThresholds(rows));
  const blockers = $derived([
    ...(built.error ? [built.error] : []),
    ...(built.value && !measurable ? ['Limits need a private GGUF file of the parent and of this revision.'] : []),
  ]);

  function add() {
    const row = blank();
    rows.push(row);
    queueMicrotask(() => document.getElementById(`${uid}-${row.key}-metric`)?.focus());
  }
  function remove(i: number) {
    void focusAfterRemoval(() => { rows.splice(i, 1); }, () => document.getElementById(`${uid}-add`));
  }
  function reuseLimits() {
    const thresholds = obj(rev.check_bundle?.thresholds);
    rows = (['smoke', 'behavior'] as const).flatMap((check) => bundleLimits({ ...rev.check_bundle!, thresholds: { [check]: thresholds?.[check] } })
      .flatMap((limit) => BOUNDS.filter((b) => limit[b] !== undefined).map((bound) => blank({ check, metric: limit.metric, bound, value: String(limit[bound]) }))));
  }
  async function run(event: MouseEvent) {
    if (blockers.length) return;
    accepted = null;
    const focus = captureResultFocus(event);
    const button = event.currentTarget as HTMLElement;
    const id = rev.id;
    const reply = await submission.send(`edits.checks:${id}`, { sha256: rev.sha256, ...(built.value ? { thresholds: built.value } : {}) },
      (body, key) => api.checkScratch(id, body, key.replace(/^conv-/, 'checks-')), event);
    if (!reply) return void focus?.(() => button);
    // The controller answers with a job, or with the revision when it finished the checks itself.
    const jobId = obj(reply)?.id;
    accepted = { jobId: typeof jobId === 'string' && jobId !== id ? jobId : null };
    onchecked();
    void focus?.(() => button);
    void brewery.refresh();
  }
</script>

<details class="disclosure">
  <summary><span class="small t">Run checks</span> <span class="xs s">{rows.length ? `${rows.length} ${rows.length === 1 ? 'limit' : 'limits'}` : 'No limits'}</span></summary>
  <div class="stack body">
    <p class="small muted">
      The integrity check always runs. {measurable ? 'The worker also measures the parent and this revision.'
        : 'The other checks need a private GGUF file of the parent and of this revision, so this run checks integrity only.'}
      Without a limit, a check reports Measured. With a limit, it passes or fails. A new run replaces the current check bundle.
    </p>
    {#if rows.length}
      <div class="limits">
        {#each rows as row, i (row.key)}
          <div class="limit" role="group" aria-label="Limit {i + 1}">
            <div class="field metric">
              <label for="{uid}-{row.key}-metric">Metric</label>
              <select id="{uid}-{row.key}-metric" class="input" bind:value={row.metric}>
                {#each CHECK_METRICS as m (m)}<option value={m}>{metricLabel(m)}</option>{/each}
              </select>
            </div>
            <div class="field">
              <label for="{uid}-{row.key}-bound">Limit</label>
              <select id="{uid}-{row.key}-bound" class="input" bind:value={row.bound}>
                {#each BOUNDS as b (b)}<option value={b}>{BOUND_LABEL[b]}</option>{/each}
              </select>
            </div>
            <div class="field">
              <label for="{uid}-{row.key}-value">Value</label>
              <input id="{uid}-{row.key}-value" class="input num" bind:value={row.value} inputmode="decimal" autocomplete="off" />
            </div>
            <div class="field">
              <label for="{uid}-{row.key}-check">Decides</label>
              <select id="{uid}-{row.key}-check" class="input" bind:value={row.check}>
                <option value="behavior">Behavior</option>
                <option value="smoke">Load and generate</option>
              </select>
            </div>
            <button type="button" class="btn ghost small" aria-label="Remove limit {i + 1}" onclick={() => remove(i)}>Remove</button>
          </div>
        {/each}
      </div>
    {/if}
    <div class="row">
      <button type="button" class="btn small" id="{uid}-add" disabled={rows.length >= 32} onclick={add}>Add limit</button>
      {#if !rows.length && rev.check_bundle && bundleLimits(rev.check_bundle).length}
        <button type="button" class="btn small ghost" onclick={reuseLimits}>Use the limits of the last run</button>
      {/if}
    </div>
    <Submit variant="secondary" {blockers} busy={submission.busy} onclick={run}>Run checks</Submit>
    <div aria-live="polite" class="small">
      {#if submission.error}<p class="note bad" role="alert">{submission.error}</p>
      {:else if accepted?.jobId}<p>Checks queued as <JobLink id={accepted.jobId} label="job {accepted.jobId.slice(0, 8)}" />.</p>
      {:else if accepted}<p>Checks finished. The results are above.</p>{/if}
    </div>
  </div>
</details>

<style>
  .t {
    font-weight: 500;
  }
  .body {
    padding-top: var(--s-2);
  }
  .limits {
    display: flex;
    flex-direction: column;
    gap: var(--s-3);
  }
  .limit {
    display: grid;
    grid-template-columns: minmax(12rem, 2fr) minmax(9rem, 1.3fr) minmax(5rem, 1fr) minmax(8rem, 1.2fr) auto;
    gap: var(--s-2);
    align-items: end;
  }
  @media (max-width: 760px) {
    .limit {
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      padding-bottom: var(--s-3);
      border-bottom: 1px solid var(--line-soft);
    }
    .metric {
      grid-column: 1 / -1;
    }
    .limit > .btn {
      justify-self: start;
    }
  }
</style>
