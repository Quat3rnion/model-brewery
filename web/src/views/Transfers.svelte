<script lang="ts">
  import { untrack } from 'svelte';
  import { brewery } from '../lib/store.svelte';
  import { Submitter } from '../lib/submit.svelte';
  import { capability, hostName, kindLabel, entryLabel } from '../lib/format';
  import { transfersDraft } from '../lib/form-drafts.svelte';
  import { jobPrefill } from '../lib/job-prefill.svelte';
  import HostSelect from '../components/HostSelect.svelte';
  import Combobox from '../components/Combobox.svelte';
  import Blockers from '../components/Blockers.svelte';
  import WorkflowGate from '../components/WorkflowGate.svelte';
  import { hostOptions, visibleChecklist } from '../lib/pickers';
  import SelectionReview from '../components/SelectionReview.svelte';
  import { globalJobEligibility, hostWorkflowEligibility } from '../lib/eligibility';
  import type { Blocker } from '../lib/blockers';
  import type { Host, NewJob } from '../lib/types';
  import SubmitStatus from '../components/SubmitStatus.svelte';
  import RecentJobs from '../components/RecentJobs.svelte';
  import Confirm from '../components/Confirm.svelte';

  const models = $derived(brewery.state?.models ?? []);
  const jobs = $derived(brewery.jobs);
  const hosts = $derived(brewery.state?.hosts ?? []);
  type CopyKind = 'transfer_preview' | 'transfer';
  const MAX_COPY_INPUTS = 32; // Controller limit for POST /api/jobs inputs.
  const decision = (h: Host, kind: CopyKind) => hostWorkflowEligibility(brewery.state?.eligibility, h.id, kind);
  const allows = (h: Host, kind: CopyKind) => decision(h, kind)?.eligible ?? capability(h, kind).allowed;
  const destinationOptions = $derived(hostOptions(hosts.filter((h) => allows(h, 'transfer') || allows(h, 'transfer_preview'))));
  const setup = $derived.by(() => {
    const copy = globalJobEligibility(brewery.state, 'transfer');
    const preview = globalJobEligibility(brewery.state, 'transfer_preview');
    // Preview and copy share the form; either action can make it useful.
    if (copy?.eligible === false && preview?.eligible === false) {
      const reasons = [...copy.reasons, ...preview.reasons];
      return { eligible: false, reasons: [...new Map(reasons.map((r) => [`${r.text}\n${r.fix_anchor}`, r])).values()] };
    }
    return { eligible: true, reasons: [] };
  });

  const draft = transfersDraft;
  const selection = draft.selection;
  $effect(() => () => draft.flushSubmitted());
  $effect(() => {
    if (jobPrefill.pending?.target !== 'transfers') return;
    const p = untrack(() => jobPrefill.take('transfers'));
    if (!p) return;
    untrack(() => {
      draft.resetCopy();
      if (p.dest !== undefined) draft.dest = p.dest;
      if (p.inputIds?.length) {
        for (const id of p.inputIds) {
          const m = models.find((x) => x.id === id);
          selection.set(id, m ? entryLabel(m, jobs) : id, true);
        }
      }
    });
  });

  const destHost = $derived(hosts.find((h) => h.id === draft.dest));
  const candidates = $derived(models.filter((m) => m.host !== draft.dest && m.available !== false));
  const missing = $derived(selection.missing(candidates));
  const selected = $derived(selection.ids.filter(id => !missing.some(item => item.id === id)));
  let checklist: HTMLFieldSetElement | undefined = $state();
  const listed = $derived(
    visibleChecklist(
      candidates.map((m) => ({ id: m.id, m, text: `${entryLabel(m, jobs)} ${m.name ?? ''} ${m.kind} ${kindLabel(m.kind)} ${m.host} ${hostName(hosts, m.host)} ${m.path} ${m.id}` })),
      draft.txFilter,
      selected,
    ),
  );

  function blockers(): Blocker[] {
    const out: Blocker[] = [];
    if (!destHost) out.push({ text: 'Select a destination host.' });
    if (selected.length === 0) out.push({ text: 'Select at least one entry to copy.' });
    if (missing.length) out.push({ text: 'Review the change to the selection.' });
    if (selected.length > MAX_COPY_INPUTS) out.push({ text: `Select at most ${MAX_COPY_INPUTS} entries to copy.` });
    if (candidates.some(m => m.host === 'backend-hf' && selection.has(m.id))) {
      out.push({ text: 'Backend files are only available for local weight jobs.' });
    }
    return out;
  }

  function hostBlockers(kind: CopyKind): Blocker[] {
    if (!destHost || allows(destHost, kind)) return [];
    const name = hostName(hosts, destHost.id);
    const reasons = decision(destHost, kind)?.reasons ?? [];
    const action = kind === 'transfer' ? 'Transfer' : 'Preview';
    if (reasons.length) {
      return reasons.map((r) => ({ host: name, text: `${action}: ${r.text}`, fixAnchor: r.fix_anchor }));
    }
    const reason = destHost.capability_reasons?.[kind];
    return [{ host: name, text: `${action}: ${reason?.text ?? capability(destHost, kind).reason ?? 'This action is not available.'}`, fixAnchor: reason?.fix_anchor }];
  }

  const copyBlockers = $derived(blockers());
  const previewHostBlockers = $derived(hostBlockers('transfer_preview'));
  const transferHostBlockers = $derived(hostBlockers('transfer'));
  const preview = new Submitter('transfers.preview');
  const transfer = new Submitter('transfers.transfer');

  // Cleanup
  let cleanStatus: HTMLElement | undefined = $state();
  const cleaner = new Submitter('transfers.cleanup');
  const digestProblem = $derived(draft.digest.trim() && !/^[0-9a-f]{64}$/.test(draft.digest.trim()) ? 'Use a 64-character lowercase SHA-256 hex digest.' : null);
  const cleanBlockers = $derived.by(() => {
    const out: Blocker[] = [];
    if (!draft.cleanHost) out.push({ text: 'Select a host.' });
    else {
      const c = capability(hosts.find((h) => h.id === draft.cleanHost), 'cache_cleanup');
      if (!c.allowed && c.reason) out.push({ text: c.reason });
    }
    if (digestProblem) out.push({ text: digestProblem });
    return out;
  });

  const previewJob = $derived<NewJob>({ kind: 'transfer_preview', host: draft.dest, input_ids: selected });
  const transferJob = $derived<NewJob>({ kind: 'transfer', host: draft.dest, input_ids: selected });
  const cleanupJob = $derived<NewJob>({
    kind: 'cache_cleanup', host: draft.cleanHost, input_ids: [],
    options: draft.digest.trim() ? { bundle_sha256: draft.digest.trim() } : undefined,
  });

  async function queueCopy(kind: CopyKind, event: MouseEvent) {
    if (copyBlockers.length) return;
    if (kind === 'transfer_preview' && !previewHostBlockers.length) {
      if (await preview.submit(previewJob, event)) draft.copySubmitted = true;
    }
    if (kind === 'transfer' && !transferHostBlockers.length) {
      if (await transfer.submit(transferJob, event)) draft.copySubmitted = true;
    }
  }

  async function runCleanup(event: MouseEvent) {
    const ok = !!await cleaner.submit(cleanupJob, event, false);
    if (ok) draft.cleanupSubmitted = true;
    return ok;
  }
</script>

<div class="stack">
  <div class="head">
    <h1 tabindex="-1">Transfers</h1>
    <p class="muted small">
      Copy library entries to a worker cache. Preview shows missing bytes and free space first. Interrupted copies resume; copies are hash-verified, and a verified copy on the worker is reused.
    </p>
  </div>

  <section class="panel" aria-labelledby="tx-h">
    <header><h2 id="tx-h">Copy to a host</h2></header>
    <WorkflowGate workflow="transfer" decision={setup}>
    <div class="body stack" oninput={() => { draft.copySubmitted = false; }} onchange={() => { draft.copySubmitted = false; }}>
      <div class="grid-2">
        <Combobox id="tx-host" bind:value={draft.dest} options={destinationOptions} label="Destination host" placeholder="Select or type a host" emptyText="No eligible destination matches." />
      </div>
      <fieldset class="pick" bind:this={checklist}>
        <legend class="small" tabindex="-1">Entries to copy</legend>
        {#if !draft.dest}
          <p class="xs muted">Select a destination first.</p>
        {:else if candidates.length === 0}
          <p class="xs muted">No entry on another host. Register sources in Library.</p>
        {:else}
          <div class="tx-filter">
            <label class="sr-only" for="tx-filter">Filter entries to copy</label>
            <input id="tx-filter" class="input" type="search" bind:value={draft.txFilter} placeholder="Filter by name, host or path…" autocomplete="off" spellcheck="false" aria-describedby="tx-filter-hint" />
            <span class="xs muted" id="tx-filter-hint" aria-live="polite">{selected.length} selected (maximum {MAX_COPY_INPUTS}){draft.txFilter.trim() ? ` · ${listed.length} of ${candidates.length} shown; selected entries stay listed` : ''}</span>
          </div>
          <ul>
            {#each listed as { m } (m.id)}
              <li>
                <label>
                  <input type="checkbox" checked={selection.has(m.id)}
                    onchange={(event) => { draft.copySubmitted = false; selection.set(m.id, entryLabel(m, jobs), event.currentTarget.checked); }} />
                  <span class="entry">
                    <span>{entryLabel(m, jobs)}</span>
                    <span class="xs muted">{kindLabel(m.kind)} · from {hostName(hosts, m.host)}</span>
                    {#if m.host === 'backend-hf'}<span class="xs muted">Local weight jobs only</span>{/if}
                  </span>
                </label>
              </li>
            {/each}
          </ul>
          {#if listed.length === 0}<p class="xs muted">No entry matches the filter.</p>{/if}
        {/if}
      </fieldset>
      <SelectionReview {missing} acknowledge={(shown) => selection.remove(shown)}
        focusRestored={() => checklist?.querySelector('legend')}
        focusRemaining={() => checklist?.querySelector<HTMLElement>('input:checked') ?? checklist?.querySelector('legend')} />
      <div class="row actions">
        <button type="button" class="btn" aria-describedby={copyBlockers.length || previewHostBlockers.length ? 'copy-blockers' : undefined} aria-busy={preview.busy}
          disabled={preview.busy || copyBlockers.length > 0 || previewHostBlockers.length > 0}
          onclick={(event) => queueCopy('transfer_preview', event)}>{preview.busy ? 'Submitting…' : 'Preview'}</button>
        <button type="button" class="btn primary" aria-describedby={copyBlockers.length || transferHostBlockers.length ? 'copy-blockers' : undefined} aria-busy={transfer.busy}
          disabled={transfer.busy || copyBlockers.length > 0 || transferHostBlockers.length > 0}
          onclick={(event) => queueCopy('transfer', event)}>{transfer.busy ? 'Submitting…' : 'Transfer'}</button>
      </div>
      {#if copyBlockers.length || previewHostBlockers.length || transferHostBlockers.length}
        <Blockers id="copy-blockers" blockers={[...copyBlockers, ...previewHostBlockers, ...transferHostBlockers]} />
      {/if}
      <SubmitStatus s={preview} />
      <SubmitStatus s={transfer} />
      <p class="xs muted">Preview and transfer are queued jobs. Open a job to see the preview result, progress and cancel.</p>
    </div>
    </WorkflowGate>
  </section>

  <RecentJobs kinds={['transfer_preview', 'transfer']} title="Recent previews and transfers" />

  <section class="panel" aria-labelledby="cl-h">
    <header><h2 id="cl-h">Cache cleanup</h2></header>
    <div class="body stack" oninput={() => { draft.cleanupSubmitted = false; }} onchange={() => { draft.cleanupSubmitted = false; }}>
      <p class="small muted">Removes worker-owned cached copies only. Registered originals and produced bundles in the library are not touched.</p>
      <div class="grid-2">
        <HostSelect id="cl-host" bind:value={draft.cleanHost} kind="cache_cleanup" />
        <div class="field">
          <label for="cl-digest">Bundle SHA-256 <span class="muted">(optional)</span></label>
          <input id="cl-digest" class="input mono" bind:value={draft.digest} autocomplete="off" spellcheck="false" aria-invalid={digestProblem ? 'true' : undefined} aria-describedby="cl-digest-h" />
          <span class="hint" id="cl-digest-h">{digestProblem ?? 'Leave empty to remove every cached copy that no job uses.'}</span>
        </div>
      </div>
      <Confirm trigger="Clean cache…" triggerClass="" name="Confirm cleanup" keep="Keep cache" confirm="Queue cleanup" busyLabel="Submitting…"
        small={false} boxed disabled={cleanBlockers.length > 0} blocked={cleanBlockers.length > 0}
        describedby={cleanBlockers.length ? 'cleanup-blockers' : undefined} action={runCleanup}
        next={() => cleanStatus?.querySelector<HTMLElement>('a, [role="alert"]')}>
        Remove {draft.digest.trim() ? 'this cached bundle' : 'all unused cached copies'} on {hostName(hosts, draft.cleanHost)}? Later jobs copy the files again.
      </Confirm>
      <Blockers id="cleanup-blockers" blockers={cleanBlockers} />
      <div bind:this={cleanStatus}><SubmitStatus s={cleaner} /></div>
    </div>
  </section>

  <RecentJobs kinds={['cache_cleanup']} title="Recent cleanups" limit={3} />
</div>

<style>
  .head {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .pick {
    border: 1px solid var(--line);
    border-radius: var(--r-md);
    padding: var(--s-2) var(--s-3) var(--s-3);
    margin: 0;
    min-width: 0;
  }
  .pick legend {
    padding: 0 4px;
    color: var(--text-2);
    font-weight: 500;
  }
  .tx-filter {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s-2) var(--s-3);
    margin-bottom: var(--s-2);
  }
  .tx-filter .input {
    flex: 1 1 220px;
    min-height: 32px;
  }
  .pick ul {
    list-style: none;
    margin: 0;
    padding: 0;
    max-height: 280px;
    overflow: auto;
  }
  .pick li label {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr);
    align-items: start;
    gap: 10px;
    padding: 6px 4px;
    min-height: 36px;
    cursor: pointer;
    border-radius: var(--r-sm);
  }
  .pick li label:hover {
    background: var(--surface-2);
  }
  .entry {
    display: flex;
    flex-direction: column;
    overflow-wrap: anywhere;
  }
  .actions {
    align-items: flex-start;
    gap: var(--s-3);
  }
</style>
