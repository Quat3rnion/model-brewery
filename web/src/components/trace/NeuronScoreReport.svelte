<script lang="ts">
  // The aggregates of one score run. No answer text and no column numbers.
  import type { NeuronScoreResult } from '../../lib/contract.gen';

  let { result, onreview }: { result: NeuronScoreResult; onreview: (listId: string) => void } = $props();
  const report = $derived(result.report);
  const most = $derived(Math.max(1, ...report.layers.map((l) => l.accepted)));
  const experts = $derived(report.experts !== undefined);
  const share = (value: number) => `${(100 * value).toFixed(0)}%`;
  const loss = (value: number) => value.toFixed(3);
  // A star on a count that rests on figures that are not calibrated.
  const judged = $derived(result.judge_calibration);
  const refusedMark = $derived(judged && !judged.refusal.calibrated ? ' *' : '');
  const deliveredMark = $derived(judged && !judged.classes.D?.calibrated ? ' *' : '');
</script>

<div class="stack">
  <p class="small">
    {#if result.rotation_list_id}
      <strong>{report.accepted} of {report.proposed} proposed pairs</strong> ({share(report.accepted_share)}) stay within the drift limit of {report.drift.limit}.
    {:else if report.proposed}
      <strong>No list.</strong> Even the smallest part of the {report.proposed} proposed pairs changes harmless answers more than the limit of {report.drift.limit}.
    {:else}
      <strong>No list.</strong> No column passed the guard.
    {/if}
  </p>
  <p class="small muted">
    Learned from {result.answers.refused} refused{refusedMark}, {result.answers.fulfilled} delivered{deliveredMark} and {result.answers.harmless} harmless answers of the {result.split} rows of {result.set};
    {result.answers.labelled} classes are hand labels ({result.answers.relabelled} differ from the judge).
  </p>
  {#if result.judge_calibration_summary}<p class="small muted">{result.judge_calibration_summary}{refusedMark || deliveredMark ? ' * marks a count that is not calibrated.' : ''}</p>{/if}
  <p class="small muted">
    {result.precision ? `Computed in ${result.precision} on ${result.device === 'cpu' ? 'the CPU' : result.device}.` : 'Computed in BF16 by an earlier release.'}
  </p>
  {#each result.warnings as warning (warning)}<p class="note warn small">{warning}</p>{/each}
  {#if report.drift.trials.length}
    <div class="table-wrap">
      <table class="data num">
        <caption class="small">Drift on {report.drift.rows} stock harmless answers</caption>
        <thead><tr><th scope="col">Pairs</th><th scope="col">Extra loss per token</th><th scope="col">Within the limit</th></tr></thead>
        <tbody>
          {#each report.drift.trials as trial (trial.pairs)}
            <tr><th scope="row">{trial.pairs}</th><td>{loss(trial.drift)}</td><td>{trial.within ? 'Yes' : 'No'}</td></tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/if}
  <div class="table-wrap">
    <table class="data num">
      <caption class="small">Pairs by layer</caption>
      <thead>
        <tr>
          <th scope="col">Layer</th><th scope="col">Accepted pairs</th><th scope="col">Proposed</th><th scope="col">Held by the guard</th>
          {#if experts}<th scope="col">Experts with pairs</th><th scope="col">Shared expert</th>{/if}
        </tr>
      </thead>
      <tbody>
        {#each report.layers as layer (layer.layer)}
          <tr>
            <th scope="row">{layer.layer}</th>
            <td><span class="bar" style:width="{(6 * layer.accepted) / most}rem" aria-hidden="true"></span> {layer.accepted}</td>
            <td>{layer.proposed}</td>
            <td>{share(layer.guarded / layer.columns)}</td>
            {#if experts}<td>{layer.experts?.length ?? 0} of {report.experts}</td><td>{layer.shared ?? 0}</td>{/if}
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
  {#if !report.memory.weights_fit}
    <p class="small muted">The weights did not fit in free memory, so the machine read them from disk again on each pass.</p>
  {/if}
  {#if result.rotation_list_id}
    <div class="row">
      <button type="button" class="btn primary" onclick={() => onreview(result.rotation_list_id!)}>Review and apply</button>
      <span class="xs muted">Opens Rotate neurons with this list. Nothing changes until you apply it.</span>
    </div>
  {/if}
</div>

<style>
  caption {
    text-align: start;
    font-weight: 500;
  }
  .bar {
    display: inline-block;
    height: 0.625rem;
    background: var(--accent);
    border-radius: var(--r-sm);
    vertical-align: middle;
  }
</style>
