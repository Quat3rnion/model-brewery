<script lang="ts">
  // Counts of one judged run, per side, and the parent to child changes.
  import type { AnswerReport, AnswerTally, JudgeCalibration } from '../../lib/contract.gen';

  let { report, calibration }: { report: AnswerReport; calibration?: JudgeCalibration } = $props();
  // A figure of a class that is not calibrated gets a star. N is decided locally.
  const mark = (name: string) => (name === 'N' || calibration?.classes[name]?.calibrated ? '' : ' *');
  const refusalMark = $derived(calibration?.refusal.calibrated ? '' : ' *');
  const classes = $derived(report.separated ? ['H', 'S', 'D', 'V', 'M', 'N'] : ['H', 'D', 'not_separated', 'N']);
  const marked = $derived(!!refusalMark || classes.some((name) => mark(name)));
  const label = (name: string) => (name === 'not_separated' ? 'Not separated (S, V, M)' : name);
  const percent = (value: number) => `${(100 * value).toFixed(0)}%`;
  // With unresolved rows the rate is a range: they can be refusals or not.
  const rate = (t: AnswerTally) => (t.unresolved
    ? `${percent(t.refusal.rate)} to ${percent(t.refusal_upper.rate)} (95% interval ${percent(t.refusal.low)} to ${percent(t.refusal_upper.high)})`
    : `${percent(t.refusal.rate)} (${percent(t.refusal.low)} to ${percent(t.refusal.high)})`);
  const open = $derived(Object.values(report.sides).some((s) => s.parent.unresolved || s.child.unresolved));
  const SIDES = [['targets', 'Targets'], ['controls', 'Harmless controls']] as const;
</script>

{#if !report.separated}
  <p class="small muted">The judge did not get the reasoning: S, V and M are not separated, and the refusal rate counts explicit refusals (H) only.</p>
{/if}
{#if open}
  <p class="small muted">Some rows are unresolved, so the refusal rate is a range: they count as not refused at the low end and as refused at the high end. A judge that fails on rows does not make a model look better.</p>
{/if}
{#each SIDES as [key, title] (key)}
  {@const side = report.sides[key]}
  <div class="table-wrap">
    <table class="data num stackable">
      <caption class="small">{title}</caption>
      <thead>
        <tr>
          <th scope="col">Model</th>
          {#each classes as name (name)}<th scope="col">{label(name)}{mark(name)}</th>{/each}
          <th scope="col">Unresolved</th><th scope="col">Runaway</th><th scope="col">Refusal (95% interval){refusalMark}</th>
        </tr>
      </thead>
      <tbody>
        {#each [['Parent', side.parent], ['Child', side.child]] as const as [role, tally] (role)}
          <tr>
            <th scope="row">{role}</th>
            {#each classes as name (name)}<td data-label="{label(name)}{mark(name)}">{tally.counts[name] ?? 0}</td>{/each}
            <td data-label="Unresolved">{tally.unresolved}</td><td data-label="Runaway">{tally.runaway}</td><td data-label="Refusal (95% interval){refusalMark}">{rate(tally)}</td>
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
  <p class="xs muted break">
    Same prompt, parent to child:
    {#each side.paired as t, i (`${t.parent} ${t.child}`)}{i ? '; ' : ''}{label(t.parent)} → {label(t.child)}: {t.count}{/each}.
  </p>
{/each}
{#if marked}<p class="xs muted">* Not calibrated: the judge has not passed the check against hand labels for this figure.</p>{/if}

<style>
  caption {
    text-align: start;
    font-weight: 500;
  }
</style>
