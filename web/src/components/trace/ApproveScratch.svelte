<script lang="ts">
  // Operator approval of one publish request. The dialog repeats the exact
  // SHA-256, the edit, the check results and the measured values. The request
  // sends that hash, so a revision that changed after the page loaded is
  // refused by the controller. A failed check needs an acknowledgement.
  import Badge from '../Badge.svelte';
  import { api } from '../../lib/api';
  import { Submission } from '../../lib/submit.svelte';
  import { keyed } from '../../lib/keyed.svelte';
  import { editSummary, parseScratchRevision } from '../../lib/scratch';
  import CheckMetrics from './CheckMetrics.svelte';
  import RegisteredMarker from './RegisteredMarker.svelte';
  import { approvalState, checkRows, type ScratchRevision } from '../../lib/weightspace';

  let { rev, name, onapproved }: { rev: ScratchRevision; name?: (id: string) => string; onapproved?: (r: ScratchRevision) => void } = $props();

  const uid = $props.id();
  const gate = $derived(approvalState(rev));
  const checks = $derived(checkRows(rev.check_bundle));
  const named = (status: string) => checks.filter((c) => c.status === status).map((c) => c.name).join(' and ');
  const failed = $derived(named('failed'));
  const measured = $derived(named('measured'));
  const other = $derived(checks.filter((c) => !['passed', 'failed', 'measured'].includes(c.status)).map((c) => c.name).join(' and '));
  let acknowledged = $state(false);
  // Another check bundle needs another review.
  keyed(() => `${rev.id}\u0000${rev.check_bundle?.id ?? ''}`, () => { acknowledged = false; });
  let dialog: HTMLDialogElement | undefined = $state();
  let opener: HTMLButtonElement | undefined = $state();
  const submission = new Submission();

  function open() {
    submission.error = null;
    acknowledged = false;
    dialog?.showModal();
  }
  function close() {
    dialog?.close();
  }
  async function approve(event: MouseEvent) {
    if (failed && !acknowledged) return;
    const bundle = rev.check_bundle;
    const r = await submission.send('edits.approve', { id: rev.id, sha256: rev.sha256, ...(failed && bundle ? { acknowledge_bundle: bundle.id } : {}) },
      ({ id, ...body }, key) => api.approveScratch(id, body, key.replace(/^conv-/, 'approve-')) as Promise<unknown>, event);
    if (r) {
      close();
      onapproved?.(parseScratchRevision(r) ?? { ...rev, state: 'approved' });
    }
  }
</script>

<div class="approve">
  <button type="button" class="btn primary" bind:this={opener} disabled={!gate.can} aria-describedby={gate.can ? undefined : `${uid}-why`} onclick={open}>Approve publication…</button>
  {#if !gate.can}<span class="xs muted" id="{uid}-why">{gate.reason}</span>{/if}
</div>

<dialog bind:this={dialog} aria-labelledby="{uid}-h" aria-describedby="{uid}-d" onclose={() => opener?.focus()}>
  <form method="dialog" class="stack" onsubmit={(e) => e.preventDefault()}>
    <h2 id="{uid}-h">Approve publication</h2>
    <p id="{uid}-d" class="small">
      This registers the exact revision below as a SafeTensors model in the Library. It does not qualify or deploy the model. The model stays not release-qualified.
    </p>
    <div class="field">
      <span>SHA-256</span>
      <code class="mono hash break">{rev.sha256}</code>
    </div>
    <div class="field">
      <span>Edit</span>
      <p class="small break">{editSummary(rev, name)}</p>
    </div>
    <div class="field">
      <span>Check bundle <span class="mono xs muted">{rev.check_bundle?.id ?? '—'}</span></span>
      <ul class="checks">
        {#each checks as c (c.name)}
          <li><Badge tone={c.tone} label="{c.name}: {c.label}" />{#if c.reason}<span class="xs muted">{c.reason}</span>{/if}</li>
        {/each}
      </ul>
    </div>
    {#if rev.check_bundle}<CheckMetrics bundle={rev.check_bundle} />{/if}
    {#if rev.check_bundle?.registered_marker}<RegisteredMarker report={rev.check_bundle.registered_marker} />{/if}
    {#if measured}
      <p class="note info small">{measured}: measured, with no limit set. Measured is not a pass. Compare the values before you approve.</p>
    {/if}
    {#if other}
      <p class="note warn small">{other}: no pass or fail result.{#if rev.check_bundle?.acknowledged_at_ms}{' The requester acknowledged this bundle.'}{/if}</p>
    {/if}
    {#if failed}
      <label class="note bad small ack">
        <input type="checkbox" bind:checked={acknowledged} disabled={submission.busy} />
        <span>{failed} failed. I read the results and approve this revision with the failed {failed.includes(' and ') ? 'checks' : 'check'}.</span>
      </label>
    {/if}
    {#if submission.error}<p class="note bad" role="alert">{submission.error}</p>{/if}
    <div class="row actions">
      {#if failed && !acknowledged}<span class="xs muted" id="{uid}-ack">Acknowledge the failed result first.</span>{/if}
      <button type="button" class="btn ghost" disabled={submission.busy} onclick={close}>Keep pending</button>
      <button type="button" class="btn primary" disabled={submission.busy || (!!failed && !acknowledged)} aria-busy={submission.busy} aria-describedby={failed && !acknowledged ? `${uid}-ack` : undefined} onclick={approve}>{submission.busy ? 'Approving…' : 'Approve this hash'}</button>
    </div>
  </form>
</dialog>

<style>
  .approve {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px var(--s-3);
  }
  dialog {
    width: min(720px, calc(100vw - 2 * var(--s-4)));
    padding: var(--s-5);
    border: 1px solid var(--line);
    border-radius: var(--r-card);
    background: var(--surface);
    color: var(--text);
  }
  dialog::backdrop {
    background: rgba(0, 0, 0, 0.55);
  }
  h2 {
    font-size: var(--fs-lg);
    font-weight: 600;
  }
  .hash {
    display: block;
    padding: var(--s-2);
    background: var(--bg);
    border: 1px solid var(--line-soft);
    border-radius: var(--r-sm);
    font-size: var(--fs-xs);
  }
  .checks {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin: 0;
    padding: 0;
    list-style: none;
  }
  .checks li {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px var(--s-2);
  }
  .ack {
    display: flex;
    align-items: flex-start;
    gap: var(--s-2);
    cursor: pointer;
  }
  .ack input {
    flex: none;
    margin-top: 2px;
  }
  .actions {
    justify-content: flex-end;
  }
</style>
