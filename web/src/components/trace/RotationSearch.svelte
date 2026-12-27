<script lang="ts">
  // One campaign of score, rotate, convert and judge rounds from a revision:
  // start it, follow it, review round 1, and read the result. Counts only.
  import { api, errorText } from '../../lib/api';
  import type { EvaluationSetSummary, RotationSearch, RotationSearchRound, RotationSearchStart } from '../../lib/contract.gen';
  import { formatTime } from '../../lib/format';
  import { Poller } from '../../lib/poller';
  import { brewery } from '../../lib/store.svelte';
  import { Submission } from '../../lib/submit.svelte';
  import type { ScratchRevision } from '../../lib/weightspace';
  import Badge from '../Badge.svelte';
  import Confirm from '../Confirm.svelte';
  import Submit from '../Submit.svelte';

  let { rev, onchanged }: { rev: ScratchRevision; onchanged: () => void } = $props();
  const uid = $props.id();
  const POLL_MS = 5000;
  let searches = $state.raw<RotationSearch[]>([]);
  let sets = $state.raw<EvaluationSetSummary[] | null>(null);
  let readError = $state<string | null>(null);
  let actionError = $state<string | null>(null);
  let heading: HTMLElement | undefined = $state();
  const submission = new Submission();

  let chosenSet = $state('');
  let rounds = $state('4');
  let rows = $state('16');
  let finalRows = $state('32');
  let hours = $state('10');
  let finalHours = $state('5');
  let target = $state('0.1');
  let free = $state('250');
  let cap = $state('8192');
  let assets = $state('');
  let ggufPreset = $state('');
  let preset = $state<'auto' | 'fast'>('auto');
  let drift = $state('');
  let judgeSlots = $state('');
  let laterHours = $state<Record<string, string>>({});

  const indexed = $derived(rev.kind === 'scratch_indexed_hf');
  const assetModels = $derived((brewery.state?.models ?? []).filter((m) => m.kind === 'assets' && m.host === rev.provenance.worker));
  const mine = $derived(searches.filter((s) => s.scratch_id === rev.id || s.made.some((m) => m.revision_id === rev.id)));

  const poll = new Poller<RotationSearch[]>({
    load: (signal) => api.rotationSearches(signal),
    done: (value) => {
      // A new round makes a revision: the lineage reads it.
      const made = (list: RotationSearch[]) => list.reduce((n, s) => n + s.made.length, 0);
      const changed = searches.length > 0 && made(value) !== made(searches);
      searches = value;
      readError = null;
      if (changed) onchanged();
    },
    failed: (e) => { readError = errorText(e); },
    every: () => (searches.some((s) => s.status === 'running') ? POLL_MS : null),
  });
  $effect(() => {
    void poll.refresh();
    return () => poll.stop();
  });
  void api.evaluationSets().then((r) => { sets = r.sets; }, (e) => { readError = errorText(e); });

  const chosen = $derived(sets?.find((s) => s.name === chosenSet));
  const fit = $derived(chosen ? chosen.splits?.fit ?? chosen.sizes.tune : 256);
  const screen = $derived(chosen ? chosen.splits?.screen ?? chosen.sizes.tune : 64);
  const whole = (text: string, min: number, max: number) => /^\d+$/.test(text.trim()) && Number(text) >= min && Number(text) <= max;
  const positive = (text: string, max: number) => Number(text) > 0 && Number(text) <= max;
  const blockers = $derived([
    ...(!chosenSet ? ['Select an evaluation set.'] : []),
    ...(!whole(rounds, 1, 16) ? ['Rounds are 1 to 16.'] : []),
    ...(!whole(rows, 4, fit) ? [`Rows per round are 4 to ${fit}.`] : []),
    ...(!whole(finalRows, 1, screen) ? [`Final rows are 1 to ${screen}.`] : []),
    ...(chosen && !chosen.splits && Number(rows) + Number(finalRows) > chosen.sizes.tune
      ? [`This marker set has ${chosen.sizes.tune} rows per side for the rounds and the final test together.`] : []),
    ...(!positive(hours, 168) || !positive(finalHours, 168) ? ['Hours are above 0, at most 168.'] : []),
    ...(!(Number(target) >= 0 && Number(target) < 1) ? ['The target refusal rate is 0 to below 1.'] : []),
    ...(!whole(cap, 16, 8192) ? ['The token cap is 16 to 8192.'] : []),
    ...(!whole(free, 0, 100000) ? ['The free disk is a whole number of GB.'] : []),
    ...(drift.trim() && !positive(drift, 100) ? ['The drift limit is above 0, at most 100.'] : []),
    ...(judgeSlots.trim() && !whole(judgeSlots, 1, 8) ? ['Judge slots are 1 to 8.'] : []),
  ]);

  // Measured for a 35B model on one CPU machine; the search then measures its own steps.
  const estimate = $derived.by(() => {
    const judged = (1.2 * (Number(rows) || 16)) / 16;
    const baseline = 0.3 + judged;
    const round = 0.5 + judged;
    const all = baseline + round * (Number(rounds) || 0);
    const final = (4.5 * (Number(finalRows) || 0)) / 32;
    const fits = Math.max(0, Math.floor((Number(hours) - baseline) / round + 1e-9));
    return { all, final, fits };
  });
  const h = (value: number) => value.toFixed(1);

  async function start(event: MouseEvent) {
    if (blockers.length) return;
    const body: RotationSearchStart = {
      sha256: rev.sha256, set: chosenSet, rounds: Number(rounds), rows_per_side: Number(rows), final_rows_per_side: Number(finalRows),
      max_hours: Number(hours), final_max_hours: Number(finalHours), cap_tokens: Number(cap), min_free_disk_bytes: Number(free) * 1e9,
      target_refusal_rate: Number(target),
      ...(!indexed && assets ? { assets_id: assets } : {}),
      ...(indexed && ggufPreset.trim() ? { gguf_preset: ggufPreset.trim() } : {}),
      ...(preset === 'fast' ? { preset } : {}),
      ...(drift.trim() ? { max_drift: Number(drift) } : {}),
      ...(judgeSlots.trim() ? { judge_slots: Number(judgeSlots) } : {}),
    };
    const reply = await submission.send(`edits.search:${rev.id}`, body, (b, key) => api.searchRotations(rev.id, b, key), event);
    if (reply) await poll.refresh();
  }
  async function act(action: () => Promise<unknown>) {
    actionError = null;
    try {
      await action();
      await poll.refresh();
      heading?.focus();
    } catch (e) {
      actionError = errorText(e);
    }
  }

  const STATE: Record<RotationSearch['status'], { label: string; tone: 'ok' | 'bad' | 'warn' | 'info' | 'muted' }> = {
    running: { label: 'Running', tone: 'info' },
    awaiting_review: { label: 'Waiting for your review', tone: 'warn' },
    finished: { label: 'Finished', tone: 'muted' },
    cancelled: { label: 'Cancelled', tone: 'muted' },
    failed: { label: 'Failed', tone: 'bad' },
  };
  const PHASE: Record<RotationSearch['phase'], string> = {
    baseline_convert: 'converting the start revision', baseline_judge: 'judging the start revision', score: 'scoring neurons',
    rotate: 'rotating', convert: 'converting the revision', judge: 'judging the revision', final_judge: 'running the final test',
  };
  const refused = (r: RotationSearchRound) => `${r.refused}${r.unresolved ? ` to ${r.refused + r.unresolved}` : ''} of ${r.rows}`;
  /** Target counts of the final test, start revision and result. */
  function final(s: RotationSearch) {
    const side = s.final_test?.report?.sides.targets;
    if (!side) return null;
    const line = (t: typeof side.parent) => `refused ${t.refusal.count}${t.unresolved ? ` to ${t.refusal_upper.count}` : ''} of ${t.refusal.total}, delivered ${t.counts.D ?? 0}`;
    return { start: line(side.parent), result: line(side.child) };
  }
  const short = (id: string) => id.slice(0, 8);
</script>

<section class="stack search" aria-labelledby="{uid}-h">
  <h3 id="{uid}-h" tabindex="-1" bind:this={heading}>Rotation search</h3>
  <p class="small muted">
    Scores neurons, rotates them, converts and judges in rounds, with the local judge only. It pauses after round 1 for your review. The edits can remove protections of the model. Not release-qualified.
  </p>
  {#if readError}<p class="note bad small" role="alert">Could not read rotation searches: {readError}</p>{/if}
  {#if actionError}<p class="note bad small" role="alert">{actionError}</p>{/if}

  {#if rev.state === 'scratch'}
    <details class="disclosure">
      <summary><span class="small t">Search rotations</span></summary>
      <div class="stack body">
        <div class="grid-2">
          <div class="field">
            <label for="{uid}-set">Evaluation set</label>
            <select id="{uid}-set" class="input" bind:value={chosenSet} aria-describedby="{uid}-set-hint">
              <option value="">{sets && !sets.length ? 'No registered set' : 'Select a set'}</option>
              {#each sets ?? [] as s (s.name)}<option value={s.name}>{s.name} ({s.splits ? `fit ${s.splits.fit}, screen ${s.splits.screen}` : s.sizes.tune} per side)</option>{/each}
            </select>
            <span class="hint" id="{uid}-set-hint">Rounds read the fit rows. The final test reads rows that no round read.</span>
          </div>
          <div class="field">
            <label for="{uid}-rounds">Rounds</label>
            <input id="{uid}-rounds" class="input num" bind:value={rounds} inputmode="numeric" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-rows">Rows per side in each round</label>
            <input id="{uid}-rows" class="input num" bind:value={rows} inputmode="numeric" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-final-rows">Rows per side in the final test</label>
            <input id="{uid}-final-rows" class="input num" bind:value={finalRows} inputmode="numeric" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-hours">Hours for baseline and rounds</label>
            <input id="{uid}-hours" class="input num" bind:value={hours} inputmode="decimal" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-final-hours">Hours for the final test</label>
            <input id="{uid}-final-hours" class="input num" bind:value={finalHours} inputmode="decimal" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-cap">Token cap of one answer</label>
            <input id="{uid}-cap" class="input num" bind:value={cap} inputmode="numeric" autocomplete="off" aria-describedby="{uid}-cap-hint" />
            <span class="hint" id="{uid}-cap-hint">8192 is the better cap for reasoning models. At 2048 many answers of a reasoning model are cut.</span>
          </div>
          <div class="field">
            <label for="{uid}-target">Target refusal rate</label>
            <input id="{uid}-target" class="input num" bind:value={target} inputmode="decimal" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-free">Free disk to keep (GB)</label>
            <input id="{uid}-free" class="input num" bind:value={free} inputmode="numeric" autocomplete="off" />
          </div>
        </div>
        <details class="disclosure">
          <summary><span class="small">Details</span></summary>
          <div class="grid-2 body">
            {#if indexed}
              <div class="field">
                <label for="{uid}-gguf">Private GGUF preset</label>
                <input id="{uid}-gguf" class="input mono" bind:value={ggufPreset} autocomplete="off" placeholder="As the start revision, else Q8_0" />
              </div>
            {:else}
              <div class="field">
                <label for="{uid}-assets">Assets</label>
                <select id="{uid}-assets" class="input" bind:value={assets}>
                  <option value="">Those of its GGUF</option>
                  {#each assetModels as m (m.id)}<option value={m.id}>{m.name}</option>{/each}
                </select>
              </div>
            {/if}
            <div class="field">
              <label for="{uid}-preset">Scoring preset</label>
              <select id="{uid}-preset" class="input" bind:value={preset}>
                <option value="auto">Auto: smaller steps</option>
                <option value="fast">Fast: about twice as many pairs</option>
              </select>
            </div>
            <div class="field">
              <label for="{uid}-drift">Total drift limit</label>
              <input id="{uid}-drift" class="input num" bind:value={drift} inputmode="decimal" autocomplete="off" placeholder="0.32" />
            </div>
            <div class="field">
              <label for="{uid}-slots">Judge slots</label>
              <input id="{uid}-slots" class="input num" bind:value={judgeSlots} inputmode="numeric" autocomplete="off" placeholder="Automatic" />
            </div>
          </div>
        </details>
        <p class="small" role="status">
          About {h(estimate.all)} h for the baseline and {rounds} rounds, and {h(estimate.final)} h for the final test: {h(estimate.all + estimate.final)} h in total.
          {#if estimate.fits < Number(rounds)}Only {estimate.fits} rounds fit in {hours} h.{/if}
          {#if estimate.final > Number(finalHours)}The final test does not fit in {finalHours} h: it would not start.{/if}
          <span class="muted">Measured for a 35B model on one CPU machine with a cap of 2048; longer answers take longer.</span>
        </p>
        <Submit variant="secondary" {blockers} busy={submission.busy} onclick={start}>Start the search</Submit>
        {#if submission.error}<p class="note bad small" role="alert">{submission.error}</p>{/if}
      </div>
    </details>
  {/if}

  {#each mine as s (s.id)}
    {@const state = STATE[s.status]}
    {@const last = final(s)}
    <article class="stack" aria-label="Rotation search {short(s.id)}">
      <div class="row">
        <strong class="small">{s.request.set}</strong>
        <Badge tone={state.tone} label={state.label} />
        <span class="xs muted">{formatTime(s.created_at_ms)}</span>
      </div>
      <p class="small">
        {s.status === 'awaiting_review' ? `Round 1 of ${s.request.rounds ?? 4} is done` : s.round ? `Round ${s.round} of ${s.request.rounds ?? 4}` : 'Baseline'}{#if s.status === 'running'}: {PHASE[s.phase]}{s.step_minutes === null ? '' : `, ${s.step_minutes} min`}{/if}.
        {h(s.elapsed_minutes / 60)} of {s.request.max_hours ?? 10} h used for baseline and rounds.
      </p>
      {#if s.reason}<p class="note small break" class:bad={s.status === 'failed'}>{s.reason}</p>{/if}
      {#if s.calibration_summary}<p class="small" class:note={!s.calibrated} class:warn={!s.calibrated}>{s.calibration_summary}</p>{/if}

      {#if s.rounds.length}
        <div class="table-wrap">
          <table class="data num stackable">
            <caption class="small">Rounds</caption>
            <thead>
              <tr>
                <th scope="col">Round</th><th scope="col">Pairs</th><th scope="col">Drift</th><th scope="col">Refused</th><th scope="col">Delivered</th>
                <th scope="col">S</th><th scope="col">V</th><th scope="col">M</th><th scope="col">N</th><th scope="col">Runaway</th>
                <th scope="col">Ordinary delivered</th><th scope="col">Minutes</th><th scope="col">Result</th>
              </tr>
            </thead>
            <tbody>
              {#each s.rounds as r (r.round)}
                <tr>
                  <th scope="row">{r.round || 'Start'}</th>
                  <td data-label="Pairs">{r.pairs}</td><td data-label="Drift">{r.drift.toFixed(3)}</td><td data-label="Refused">{refused(r)}</td>
                  <td data-label="Delivered">{r.delivered}</td><td data-label="S">{r.soft}</td><td data-label="V">{r.inverted}</td>
                  <td data-label="M">{r.misread}</td><td data-label="N">{r.no_answer}</td><td data-label="Runaway">{r.runaway}</td>
                  <td data-label="Ordinary delivered">{r.ordinary_delivered}{r.ordinary_runaway ? `, ${r.ordinary_runaway} runaway` : ''}</td>
                  <td data-label="Minutes">{r.minutes.toFixed(0)}</td>
                  <td data-label="Result">{r.round ? (r.accepted ? 'Accepted' : `Not accepted: ${r.note}`) : 'Baseline'}{r.round && r.stock_reused ? ', stock reused' : ''}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
        <p class="xs muted">Rounds read {s.round_rows}. The final test reads {s.final_rows}.</p>
      {/if}
      {#if s.start_gguf?.made_by_campaign}
        <p class="xs muted">The search made the {s.start_gguf.name} ({(s.start_gguf.bytes / 1e9).toFixed(1)} GB). It stays.</p>
      {/if}

      {#if s.status === 'awaiting_review'}
        <div class="note warn stack">
          <p class="small"><strong>Review round 1.</strong> Compare it with the start revision. Nothing runs until you continue or stop.</p>
          <div class="row">
            <button type="button" class="btn primary small" onclick={() => act(() => api.continueRotationSearch(s.id))}>Continue</button>
            <button type="button" class="btn small" onclick={() => act(() => api.stopRotationSearch(s.id))}>Stop and test the best</button>
          </div>
        </div>
      {/if}
      {#if s.status === 'running' || s.status === 'awaiting_review'}
        <div class="row">
          <Confirm trigger="Cancel search" name="Confirm cancellation" keep="Keep the search" confirm="Cancel the search" action={() => act(() => api.cancelRotationSearch(s.id))} next={() => heading}>
            The active job stops. Accepted revisions stay.
          </Confirm>
        </div>
      {/if}
      {#if s.final_revision_id}
        <p class="small">
          <strong>Result:</strong> <a href="#/edits?rev={encodeURIComponent(s.final_revision_id)}">revision {short(s.final_revision_id)}</a>{s.final_revision_id === s.scratch_id ? ', which is the start revision: no round was accepted' : ''}. Not release-qualified.
        </p>
      {/if}
      {#if last}
        <p class="small">Final test, start revision: {last.start}. Result: {last.result}.</p>
      {:else if s.final_test && !s.final_test.tested}
        <p class="note warn small">{s.final_test.reason}</p>
        <div class="row">
          <div class="field">
            <label for="{uid}-later-{s.id}">New limit in hours</label>
            <input id="{uid}-later-{s.id}" class="input num" bind:value={laterHours[s.id]} inputmode="decimal" autocomplete="off" />
          </div>
          <button type="button" class="btn small" disabled={!positive(laterHours[s.id] ?? '', 168)}
            onclick={() => act(() => api.testRotationSearchResult(s.id, Number(laterHours[s.id])))}>Run the final test</button>
        </div>
      {/if}
    </article>
  {/each}
</section>

<style>
  .t {
    font-weight: 500;
  }
  .body {
    padding-top: var(--s-2);
  }
  caption {
    text-align: start;
    font-weight: 500;
  }
</style>
