<script lang="ts">
  import { untrack } from 'svelte';
  import { api, errorText } from '../../lib/api';
  import type { Flow, FlowChildState, FlowDetail, FlowStep } from '../../lib/contract.gen';
  import { formatElapsed, formatTime, shortHash } from '../../lib/format';
  import {
    FLOW_QUALIFICATION,
    approvalEvidence,
    flowLinks,
    flowStatusLabel,
    flowStatusTone,
    overrideReasonError,
    stepGatesPublish,
    stepOutputSummary,
    stepStatusLabel,
    stepStatusTone,
    stepTitle,
  } from '../../lib/flows';
  import { formatUploadProgress, isHfPublishPhase, readDetail, type UploadProgressSample } from '../../lib/progress';
  import Badge from '../Badge.svelte';
  import Confirm from '../Confirm.svelte';
  import FieldError from '../FieldError.svelte';

  let {
    flow,
    onUpdated,
  }: {
    flow: FlowDetail;
    onUpdated: (next: Flow | FlowDetail) => void;
  } = $props();

  const uid = $props.id();
  let overrideReasons = $state<Record<string, string>>({});
  let actionBusy = $state<Record<string, boolean>>({});
  let actionError = $state<Record<string, string>>({});
  let cancelError = $state('');

  // Keep consecutive byte samples per step+phase so formatUploadProgress computes MB/s cleanly.
  const latestSamples = new Map<string, UploadProgressSample>();
  let prevSamples = $state<Record<string, UploadProgressSample | null>>({});

  $effect(() => {
    const childMap = flow.child_state ?? {};
    const updates: Record<string, UploadProgressSample | null> = {};
    const activeKeys = new Set<string>();

    for (const step of flow.steps) {
      const child = childMap[step.step_id];
      if (step.status !== 'running' || step.kind !== 'publish_hf' || child?.kind !== 'job' || child.state !== 'running' || !child.progress_detail) continue;
      const detail = readDetail(child.progress_detail);
      if (!detail || !isHfPublishPhase(detail.phase) || detail.unit !== 'bytes') continue;
      const key = `${flow.id}\u0000${step.step_id}\u0000${detail.phase}`;
      activeKeys.add(key);
      const sample: UploadProgressSample = {
        phase: detail.phase,
        unit: detail.unit,
        completed: detail.completed,
        updated_at_ms: detail.updated_at_ms,
      };
      const prev = latestSamples.get(key);
      if (!prev) {
        latestSamples.set(key, sample);
      } else if (
        sample.updated_at_ms !== null &&
        prev.updated_at_ms !== null &&
        sample.updated_at_ms > prev.updated_at_ms
      ) {
        updates[key] = prev;
        latestSamples.set(key, sample);
      }
    }

    for (const key of [...latestSamples.keys()]) {
      if (!activeKeys.has(key)) latestSamples.delete(key);
    }
    if (Object.keys(updates).length > 0) {
      prevSamples = { ...untrack(() => prevSamples), ...updates };
    }
  });

  function uploadView(step: FlowStep, child: FlowChildState | undefined) {
    if (step.status !== 'running' || step.kind !== 'publish_hf' || child?.kind !== 'job' || child.state !== 'running' || !child.progress_detail) return null;
    const detail = readDetail(child.progress_detail);
    if (!detail || !isHfPublishPhase(detail.phase)) return null;
    const key = `${flow.id}\u0000${step.step_id}\u0000${detail.phase}`;
    return formatUploadProgress(detail, prevSamples[key] ?? null);
  }

  const active = $derived(flow.status === 'running' || flow.status === 'awaiting_approval');

  async function approve(step: FlowStep) {
    const reason = (overrideReasons[step.step_id] ?? '').trim();
    const gates = step.kind === 'approval_gate' && stepGatesPublish(flow, step.step_id);
    const required = gates && approvalEvidence(flow, step).some((row) => row.needsOverride);
    const err = overrideReasonError(reason, required);
    if (err) {
      actionError[step.step_id] = err;
      return;
    }
    actionBusy[step.step_id] = true;
    actionError[step.step_id] = '';
    try {
      const updated = await api.approveFlowStep(
        flow.id,
        step.step_id,
        reason ? { override_reason: reason } : {},
      );
      onUpdated(updated);
    } catch (e) {
      actionError[step.step_id] = errorText(e);
    } finally {
      actionBusy[step.step_id] = false;
    }
  }

  async function reviewRotation(stepId: string, searchId: string, action: 'continue' | 'stop') {
    actionBusy[stepId] = true;
    actionError[stepId] = '';
    try {
      if (action === 'continue') await api.continueRotationSearch(searchId);
      else await api.stopRotationSearch(searchId);
      const updated = await api.flow(flow.id);
      onUpdated(updated);
    } catch (e) {
      actionError[stepId] = errorText(e);
    } finally {
      actionBusy[stepId] = false;
    }
  }

  async function cancel() {
    cancelError = '';
    try {
      const updated = await api.cancelFlow(flow.id);
      onUpdated(updated);
    } catch (e) {
      cancelError = errorText(e);
      return false;
    }
  }
</script>

<section class="panel" aria-labelledby="{uid}-title">
  <header class="flow-head">
    <div class="title-col">
      <div class="row">
        <h2 id="{uid}-title" class="break">{flow.name || `Flow ${shortHash(flow.id)}`}</h2>
        <Badge tone={flowStatusTone(flow.status)} label={flowStatusLabel(flow.status)} />
        <Badge tone="muted" label={flow.qualification || FLOW_QUALIFICATION} />
      </div>
      <p class="xs muted break">
        ID <code class="mono">{flow.id}</code>
        {' · '}Created <span class="num">{formatTime(flow.created_at_ms)}</span>
        {#if flow.finished_at_ms}{' · '}Finished <span class="num">{formatTime(flow.finished_at_ms)}</span>{/if}
        {' · '}{#if flow.preauthorize_publish}Pre-authorized (strict quality gate){:else}Approval required before upload{/if}
      </p>
    </div>
    {#if active}
      <Confirm
        trigger="Cancel flow"
        name="Confirm flow cancellation"
        keep="Keep running"
        confirm="Confirm cancellation"
        busyLabel="Cancelling…"
        action={cancel}
      >
        Stop active child jobs, conversions, or searches and mark remaining pending steps skipped. Completed artifacts remain intact.
      </Confirm>
    {/if}
  </header>

  <div class="body stack">
    {#if cancelError}
      <p class="note bad break" role="alert">{cancelError}</p>
    {/if}
    {#if flow.error}
      <p class="note bad break" role="alert">{flow.error}</p>
    {/if}

    <ol class="steps">
      {#each flow.steps as step, idx (step.step_id)}
        {@const child = flow.child_state?.[step.step_id]}
        {@const upload = uploadView(step, child)}
        {@const summary = stepOutputSummary(step, child)}
        {@const links = flowLinks(step)}
        {@const elapsed = step.started_at_ms ? formatElapsed(step.started_at_ms, step.finished_at_ms ?? Date.now()) : ''}
        {@const gatesPublish = step.kind === 'approval_gate' && stepGatesPublish(flow, step.step_id)}
        {@const evidence = step.kind === 'approval_gate' && step.status === 'waiting_approval' ? approvalEvidence(flow, step) : []}
        {@const requiresOverride = gatesPublish && evidence.some((row) => row.needsOverride)}
        {@const overrideVal = overrideReasons[step.step_id] ?? ''}
        {@const overrideErr = overrideVal ? overrideReasonError(overrideVal, false) : undefined}
        {@const approveBlocked = overrideReasonError(overrideVal, requiresOverride)}

        <li class="step" class:waiting={step.status === 'waiting_approval'}>
          <div class="step-top">
            <div class="row">
              <span class="step-num num xs muted">{idx + 1}.</span>
              <h3 class="break">{stepTitle(step)}</h3>
              <code class="xs muted">{step.step_id}</code>
              <Badge tone={stepStatusTone(step.status)} label={stepStatusLabel(step.status)} />
            </div>
            {#if elapsed}
              <span class="xs muted num">{elapsed}</span>
            {/if}
          </div>

          {#if step.depends_on.length > 0}
            <p class="xs muted break">Depends on: <span class="mono">{step.depends_on.join(', ')}</span></p>
          {/if}

          {#if upload}
            <div class="upload-box">
              {#if upload.percent !== null}
                <div
                  class="track"
                  role="progressbar"
                  aria-label="{stepTitle(step)} progress"
                  aria-valuemin="0"
                  aria-valuemax="100"
                  aria-valuenow={upload.percent}
                  aria-valuetext={upload.summary || upload.phaseLabel}
                >
                  <div class="fill" style:width="{upload.percent}%"></div>
                </div>
              {:else}
                <div
                  class="track indeterminate"
                  role="progressbar"
                  aria-label="{stepTitle(step)} progress"
                  aria-valuetext={upload.summary || upload.phaseLabel}
                >
                  <div class="fill"></div>
                </div>
              {/if}
              <p class="xs num break">
                <strong>{upload.phaseLabel}</strong>{#if upload.summary}{' · '}{upload.summary}{/if}
              </p>
            </div>
          {:else if summary}
            <p class="xs muted break num">{summary}</p>
          {/if}

          {#if links.length > 0}
            <div class="row links">
              {#each links as link (link.href)}
                <a class="xs mono break" href={link.href}>{link.label}</a>
              {/each}
            </div>
          {/if}

          {#if step.kind === 'rotation_search' && child?.kind === 'rotation_search' && child.status === 'awaiting_review'}
            <div class="note warn stack">
              <p class="small"><strong>Round {child.round} awaiting review.</strong> Accepted rounds: {child.accepted_rounds}.</p>
              {#if Array.isArray(child.rounds) && child.rounds.length > 0}
                <div class="table-wrap">
                  <table class="data stackable">
                    <caption class="sr-only">Rotation search rounds for {step.step_id}</caption>
                    <thead>
                      <tr>
                        <th scope="col">Round</th>
                        <th scope="col">Refused</th>
                        <th scope="col">Delivered</th>
                        <th scope="col">Drift</th>
                        <th scope="col">Accepted</th>
                      </tr>
                    </thead>
                    <tbody>
                      {#each child.rounds as r, rIdx (rIdx)}
                        <tr>
                          <td data-label="Round" class="num">{r.round ?? rIdx + 1}</td>
                          <td data-label="Refused" class="num">{r.refused ?? '—'}</td>
                          <td data-label="Delivered" class="num">{r.delivered ?? '—'}</td>
                          <td data-label="Drift" class="num">{typeof r.drift === 'number' ? r.drift.toFixed(3) : '—'}</td>
                          <td data-label="Accepted">{r.accepted ? 'Yes' : 'No'}</td>
                        </tr>
                      {/each}
                    </tbody>
                  </table>
                </div>
              {/if}
              <div class="row">
                <button
                  type="button"
                  class="btn small primary"
                  disabled={actionBusy[step.step_id]}
                  onclick={() => reviewRotation(step.step_id, child.id, 'continue')}
                >Continue search</button>
                <button
                  type="button"
                  class="btn small"
                  disabled={actionBusy[step.step_id]}
                  onclick={() => reviewRotation(step.step_id, child.id, 'stop')}
                >Stop and test</button>
              </div>
              {#if actionError[step.step_id]}
                <p class="xs err break" role="alert">{actionError[step.step_id]}</p>
              {/if}
            </div>
          {/if}

          {#if step.kind === 'approval_gate' && step.status === 'waiting_approval'}
            <div class="note warn stack gate">
              <p class="small">
                <strong>Review before {gatesPublish ? 'Hugging Face upload' : 'continuing'}.</strong>
                Upstream outputs are <code>{FLOW_QUALIFICATION}</code>.
              </p>
              {#if typeof step.outputs?.preauth_blocked_reason === 'string'}
                <p class="xs break">
                  Pre-authorization paused for manual review: {step.outputs.preauth_blocked_reason}
                </p>
              {/if}

              {#if evidence.length > 0}
                <div class="table-wrap">
                  <table class="data stackable">
                    <caption class="sr-only">Upstream evidence for {step.step_id}</caption>
                    <thead>
                      <tr>
                        <th scope="col">Branch</th>
                        <th scope="col">Artifact</th>
                        <th scope="col">Quality</th>
                        <th scope="col">SHA-256</th>
                        <th scope="col">Target repos</th>
                      </tr>
                    </thead>
                    <tbody>
                      {#each evidence as row (row.stepId)}
                        <tr>
                          <th scope="row">{row.title}</th>
                          <td data-label="Artifact" class="mono xs break">
                            {row.artifactId ?? '—'}{#if row.acceptedRounds !== undefined} · {row.acceptedRounds} rounds{/if}{#if row.drift} · drift {row.drift}{/if}
                          </td>
                          <td data-label="Quality">
                            <Badge
                              tone={row.qualityStatus === 'passed' ? 'ok' : row.needsOverride ? 'warn' : 'muted'}
                              label={row.qualityStatus ?? 'not_checked'}
                            />
                            {#if row.qualityReason}<span class="xs muted break"> {row.qualityReason}</span>{/if}
                          </td>
                          <td data-label="SHA-256" class="mono xs">{shortHash(row.sha256)}</td>
                          <td data-label="Target repos" class="mono xs break">{row.repoIds.length ? row.repoIds.join(', ') : '—'}</td>
                        </tr>
                      {/each}
                    </tbody>
                  </table>
                </div>
              {/if}

              <div class="field">
                <label for="{uid}-override-{step.step_id}">
                  {requiresOverride
                    ? 'Override reason (required because an upstream quality check did not pass)'
                    : 'Override reason (optional; required if quality check did not pass)'}
                </label>
                <input
                  id="{uid}-override-{step.step_id}"
                  class="input"
                  value={overrideVal}
                  oninput={(e) => { overrideReasons[step.step_id] = e.currentTarget.value; }}
                  aria-required={requiresOverride ? 'true' : undefined}
                  aria-invalid={overrideErr ? 'true' : undefined}
                  aria-describedby={overrideErr ? `${uid}-override-err-${step.step_id}` : `${uid}-override-hint-${step.step_id}`}
                />
                <FieldError id="{uid}-override-err-{step.step_id}" error={overrideErr} />
                {#if !overrideErr}
                  <span class="hint" id="{uid}-override-hint-{step.step_id}">
                    Recorded in the flow audit trail when manually approving an unverified or not_checked artifact.
                  </span>
                {/if}
              </div>

              {#if actionError[step.step_id]}
                <p class="xs err break" role="alert">{actionError[step.step_id]}</p>
              {/if}

              <div class="row">
                <button
                  type="button"
                  class="btn primary"
                  disabled={actionBusy[step.step_id] || !!approveBlocked}
                  aria-describedby={approveBlocked && !overrideErr ? `${uid}-override-req-${step.step_id}` : undefined}
                  onclick={() => approve(step)}
                >
                  {actionBusy[step.step_id] ? 'Approving…' : gatesPublish ? 'Approve & Upload' : 'Approve step'}
                </button>
                {#if approveBlocked && !overrideErr}
                  <span class="xs muted" id="{uid}-override-req-{step.step_id}">
                    Enter an override reason above to approve an unverified or not_checked artifact.
                  </span>
                {/if}
              </div>
            </div>
          {:else if step.kind === 'approval_gate' && step.approved_by}
            <p class="xs muted break">
              Approved by <span class="mono">{step.approved_by}</span>
              {#if step.approved_at_ms} · <span class="num">{formatTime(step.approved_at_ms)}</span>{/if}
              {#if step.override_reason} · Override: {step.override_reason}{/if}
            </p>
          {/if}

          {#if step.error}
            <p class="xs err break" role="alert">{step.error}</p>
          {/if}
        </li>
      {/each}
    </ol>
  </div>
</section>

<style>
  .flow-head {
    flex-wrap: wrap;
    align-items: flex-start;
  }
  .title-col {
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
  }
  .steps {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
  }
  .step {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: var(--s-3);
    border: 1px solid var(--line-soft);
    border-radius: var(--r-tile);
    background: var(--surface-2);
    min-width: 0;
  }
  .step.waiting {
    border-color: var(--warn-line);
  }
  .step-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--s-2);
  }
  .step-num {
    min-width: 1.5em;
  }
  .links {
    gap: var(--s-2) var(--s-3);
  }
  .upload-box {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .track {
    position: relative;
    height: 6px;
    border-radius: 3px;
    background: var(--bg);
    overflow: hidden;
  }
  .fill {
    height: 100%;
    background: var(--accent);
    transition: width 0.3s ease;
  }
  .gate {
    gap: var(--s-3);
  }
  .err {
    color: var(--bad);
  }
</style>
