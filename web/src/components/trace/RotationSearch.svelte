<script lang="ts">
  // One campaign of score, rotate, convert and judge rounds from a revision:
  // start it, follow it, review round 1, and read the result. Counts only.
  import { api } from '../../lib/api';
  import type { EvaluationSetSummary, RotationSearch } from '../../lib/contract.gen';
  import { formatTime } from '../../lib/format';
  import { RotationPanel } from '../../lib/rotation-panel.svelte';
  import {
    defaultRows, deviceText, estimate, finalCounts, ggufSize, onGpu, progressText, roundCells, searchesOf, setOption, short,
    START_FORM, startBlockers, startBody, STATE, validHours,
  } from '../../lib/rotation-search';
  import { brewery } from '../../lib/store.svelte';
  import type { ScratchRevision } from '../../lib/weightspace';
  import Badge from '../Badge.svelte';
  import Confirm from '../Confirm.svelte';
  import Submit from '../Submit.svelte';

  let { rev, onchanged, showAll = false }: { rev: ScratchRevision; onchanged: () => void; showAll?: boolean } = $props();
  const uid = $props.id();
  let heading: HTMLElement | undefined = $state();
  const panel = new RotationPanel(() => onchanged());
  const { submission, poll } = panel;

  const form = $state({ ...START_FORM });
  let laterHours = $state<Record<string, string>>({});

  const indexed = $derived(rev.kind === 'scratch_indexed_hf');
  const assetModels = $derived((brewery.state?.models ?? []).filter((m) => m.kind === 'assets' && m.host === rev.provenance.worker));
  const mine = $derived(showAll ? panel.searches : searchesOf(panel.searches, rev.id));

  $effect(() => {
    void poll.refresh();
    return () => poll.stop();
  });
  void panel.readSets();

  const chosen = $derived(panel.sets?.find((s) => s.name === form.chosenSet));
  const gpu = $derived(onGpu((brewery.state?.hosts ?? []).find((h) => h.id === rev.provenance.worker)?.answer_device));
  const blockers = $derived(startBlockers(form, chosen, gpu));
  const time = $derived(estimate(form, gpu));

  async function start(event: MouseEvent) {
    if (blockers.length) return;
    await panel.start(rev.id, startBody(form, rev.sha256, indexed), event);
  }
  const act = (action: () => Promise<unknown>) => panel.act(action, () => heading?.focus());
</script>

<section class="stack search" aria-labelledby="{uid}-h">
  <h3 id="{uid}-h" tabindex="-1" bind:this={heading}>Rotation search</h3>
  <p class="small muted">
    Scores neurons, rotates them, converts and judges in rounds, with the local judge only. It pauses after round 1 for your review. The edits can remove protections of the model. Not release-qualified.
  </p>
  {#if panel.readError}<p class="note bad small" role="alert">Could not read rotation searches: {panel.readError}</p>{/if}
  {#if panel.actionError}<p class="note bad small" role="alert">{panel.actionError}</p>{/if}

  {#if rev.state === 'scratch'}
    <details class="disclosure">
      <summary><span class="small t">Search rotations</span></summary>
      <div class="stack body">
        <div class="grid-2">
          <div class="field">
            <label for="{uid}-set">Evaluation set</label>
            <select id="{uid}-set" class="input" bind:value={form.chosenSet} aria-describedby="{uid}-set-hint">
              <option value="">{panel.sets && !panel.sets.length ? 'No registered set' : 'Select a set'}</option>
              {#each panel.sets ?? [] as s (s.name)}<option value={s.name}>{setOption(s)}</option>{/each}
            </select>
            <span class="hint" id="{uid}-set-hint">Rounds read the fit rows. The final test reads rows that no round read.</span>
          </div>
          <div class="field">
            <label for="{uid}-rounds">Rounds</label>
            <input id="{uid}-rounds" class="input num" bind:value={form.rounds} inputmode="numeric" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-rows">Rows per side in each round</label>
            <input id="{uid}-rows" class="input num" bind:value={form.rows} inputmode="numeric" autocomplete="off" placeholder={String(defaultRows(gpu))} />
          </div>
          <div class="field">
            <label for="{uid}-final-rows">Rows per side in the final test</label>
            <input id="{uid}-final-rows" class="input num" bind:value={form.finalRows} inputmode="numeric" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-hours">Hours for baseline and rounds</label>
            <input id="{uid}-hours" class="input num" bind:value={form.hours} inputmode="decimal" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-final-hours">Hours for the final test</label>
            <input id="{uid}-final-hours" class="input num" bind:value={form.finalHours} inputmode="decimal" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-cap">Token cap of one answer</label>
            <input id="{uid}-cap" class="input num" bind:value={form.cap} inputmode="numeric" autocomplete="off" aria-describedby="{uid}-cap-hint" />
            <span class="hint" id="{uid}-cap-hint">8192 is the better cap for reasoning models. At 2048 many answers of a reasoning model are cut.</span>
          </div>
          <div class="field">
            <label for="{uid}-target">Target refusal rate</label>
            <input id="{uid}-target" class="input num" bind:value={form.target} inputmode="decimal" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-free">Free disk to keep (GB)</label>
            <input id="{uid}-free" class="input num" bind:value={form.free} inputmode="numeric" autocomplete="off" />
          </div>
        </div>
        <details class="disclosure">
          <summary><span class="small">Details</span></summary>
          <div class="grid-2 body">
            {#if indexed}
              <div class="field">
                <label for="{uid}-gguf">Private GGUF preset</label>
                <input id="{uid}-gguf" class="input mono" bind:value={form.ggufPreset} autocomplete="off" placeholder="As the start revision, else Q8_0" />
              </div>
            {:else}
              <div class="field">
                <label for="{uid}-assets">Assets</label>
                <select id="{uid}-assets" class="input" bind:value={form.assets}>
                  <option value="">Those of its GGUF</option>
                  {#each assetModels as m (m.id)}<option value={m.id}>{m.name}</option>{/each}
                </select>
              </div>
            {/if}
            <div class="field">
              <label for="{uid}-preset">Scoring preset</label>
              <select id="{uid}-preset" class="input" bind:value={form.preset}>
                <option value="auto">Auto: smaller steps</option>
                <option value="fast">Fast: about twice as many pairs</option>
              </select>
            </div>
            <div class="field">
              <label for="{uid}-drift">Total drift limit</label>
              <input id="{uid}-drift" class="input num" bind:value={form.drift} inputmode="decimal" autocomplete="off" placeholder="0.32" />
            </div>
            <div class="field">
              <label for="{uid}-answer-slots">Answer slots</label>
              <input id="{uid}-answer-slots" class="input num" bind:value={form.slots} inputmode="numeric" autocomplete="off" placeholder="Automatic" />
            </div>
            <div class="field">
              <label for="{uid}-slots">Judge slots</label>
              <input id="{uid}-slots" class="input num" bind:value={form.judgeSlots} inputmode="numeric" autocomplete="off" placeholder="Automatic" />
            </div>
            <div class="field">
              <label for="{uid}-kfrac">Step fraction (k_frac)</label>
              <input id="{uid}-kfrac" class="input num" bind:value={form.kFrac} inputmode="decimal" autocomplete="off" placeholder="0.0009 (auto)" />
            </div>
            <div class="field">
              <label for="{uid}-guard">Guard ratio</label>
              <input id="{uid}-guard" class="input num" bind:value={form.guardRatio} inputmode="decimal" autocomplete="off" placeholder="1" />
            </div>
            <div class="field">
              <label for="{uid}-window">Scoring window</label>
              <select id="{uid}-window" class="input" bind:value={form.window}>
                <option value="">Default (first)</option>
                <option value="first">First response tokens</option>
                <option value="anchor">Anchor</option>
                <option value="matched">Matched</option>
                <option value="reasoning">Reasoning</option>
                <option value="dual">Dual (reasoning + response)</option>
              </select>
            </div>
            <div class="field">
              <label for="{uid}-band-low">Band start</label>
              <input id="{uid}-band-low" class="input num" bind:value={form.bandLow} inputmode="decimal" autocomplete="off" placeholder="0.2" />
            </div>
            <div class="field">
              <label for="{uid}-band-high">Band end</label>
              <input id="{uid}-band-high" class="input num" bind:value={form.bandHigh} inputmode="decimal" autocomplete="off" placeholder="0.9" />
            </div>
            <label class="row small">
              <input type="checkbox" bind:checked={form.densePath} />
              <span>Include shared dense expert (MoE)</span>
            </label>
            <label class="row small">
              <input type="checkbox" bind:checked={form.dodges} />
              <span>Learn from off-target answers (M) as refusals</span>
            </label>
          </div>
        </details>
        <div class="small">
          <p>A round is accepted only when all of these are true, against the last accepted revision:</p>
          <ul>
            <li>Refused (H and S) plus unresolved falls by at least 2.</li>
            <li>Delivered (D) rises by at least 2.</li>
            <li>V, M, N and runaway together rise by less than 2. Each answer counts once, and S is not part of this sum.</li>
            <li>Ordinary prompts, against the start revision: delivered falls by less than 2 and runaway rises by less than 2.</li>
          </ul>
          <p class="muted">On a GPU each 2 above is larger when needed: at least one more than the measured judge noise.</p>
        </div>
        <p class="small" role="status">
          {time.total}
          {time.warnings.join(' ')}
          {#if !gpu}<span class="muted">Measured for a 35B model on one CPU machine with a cap of 2048; longer answers take longer.</span>{/if}
        </p>
        <Submit variant="secondary" {blockers} busy={submission.busy} onclick={start}>Start the search</Submit>
        {#if submission.error}<p class="note bad small" role="alert">{submission.error}</p>{/if}
      </div>
    </details>
  {/if}

  {#each mine as s (s.id)}
    {@const state = STATE[s.status]}
    {@const last = finalCounts(s)}
    <article class="stack" aria-label="Rotation search {short(s.id)}">
      <div class="row">
        <strong class="small">{s.request.set}</strong>
        <Badge tone={state.tone} label={state.label} />
        <span class="xs muted">{formatTime(s.created_at_ms)}</span>
      </div>
      <p class="small">{progressText(s)}</p>
      {#if deviceText(s)}<p class="xs muted">{deviceText(s)}</p>{/if}
      {#if s.reason}<p class="note small break" class:bad={s.status === 'failed'}>{s.reason}</p>{/if}
      {#if s.calibration_summary}<p class="small" class:note={!s.calibrated} class:warn={!s.calibrated}>{s.calibration_summary}</p>{/if}

      {#if s.rounds.length}
        <div class="table-wrap">
          <table class="data num stackable">
            <caption class="small">Rounds</caption>
            <thead>
              <tr>
                <th scope="col">Round</th><th scope="col">Pairs</th><th scope="col">Drift</th><th scope="col">Refused</th><th scope="col">Delivered</th>
                <th scope="col">S{s.soft_calibrated ? '' : ' *'}</th><th scope="col">V</th><th scope="col">M</th><th scope="col">N</th><th scope="col">Runaway</th>
                <th scope="col">Ordinary delivered</th><th scope="col">Minutes</th><th scope="col">Result</th>
              </tr>
            </thead>
            <tbody>
              {#each s.rounds as r (r.round)}
                {@const cells = roundCells(r)}
                <tr>
                  <th scope="row">{cells.round}</th>
                  <td data-label="Pairs">{r.pairs}</td><td data-label="Drift">{cells.drift}</td><td data-label="Refused">{cells.refused}</td>
                  <td data-label="Delivered">{r.delivered}</td><td data-label="S">{r.soft}</td><td data-label="V">{r.inverted}</td>
                  <td data-label="M">{r.misread}</td><td data-label="N">{r.no_answer}</td><td data-label="Runaway">{r.runaway}</td>
                  <td data-label="Ordinary delivered">{cells.ordinary}</td>
                  <td data-label="Minutes">{cells.minutes}</td>
                  <td data-label="Result">{cells.result}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
        <p class="xs muted">Rounds read {s.round_rows}. The final test reads {s.final_rows}.</p>
        {#if !s.soft_calibrated}<p class="xs muted">* S is not calibrated for this judge.</p>{/if}
      {/if}
      {#if s.start_gguf?.made_by_campaign}
        <p class="xs muted">The search made the {s.start_gguf.name} ({ggufSize(s.start_gguf.bytes)}). It stays.</p>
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
          <button type="button" class="btn small" disabled={!validHours(laterHours[s.id] ?? '')}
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
