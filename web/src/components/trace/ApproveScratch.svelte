<script lang="ts">
  // Operator approval of one publish request. The dialog repeats the exact
  // SHA-256, the edit, the check results and the measured values. The request
  // sends that hash, so a revision that changed after the page loaded is
  // refused by the controller. A failed check needs an acknowledgement.
  // The dialog opens when it is mounted. It stays open and says so when another
  // client changes the revision.
  import { tick } from 'svelte';
  import Badge from '../Badge.svelte';
  import { api } from '../../lib/api';
  import { Submission } from '../../lib/submit.svelte';
  import { keyed } from '../../lib/keyed.svelte';
  import { editSummary, parseScratchRevision } from '../../lib/scratch';
  import CheckMetrics from './CheckMetrics.svelte';
  import RegisteredMarker from './RegisteredMarker.svelte';
  import { checkRows, scratchState, type ScratchRevision } from '../../lib/weightspace';

  let { rev: opened, live, name, onapproved, onclose, next }: {
    /** The revision when the dialog opened. */
    rev: ScratchRevision;
    /** The same revision in the current list, or null when it is gone. */
    live: ScratchRevision | null;
    name?: (id: string) => string;
    onapproved?: (r: ScratchRevision) => void;
    onclose: () => void;
    /** Focus target when the button that opened the dialog is gone. */
    next: () => HTMLElement | null | undefined;
  } = $props();

  const uid = $props.id();
  const pending = $derived(live?.state === 'publish_requested');
  const rev = $derived(live && pending ? live : opened);
  const checks = $derived(checkRows(rev.check_bundle));
  const named = (status: string) => checks.filter((c) => c.status === status).map((c) => c.name).join(' and ');
  const failed = $derived(named('failed'));
  const measured = $derived(named('measured'));
  const other = $derived(checks.filter((c) => !['passed', 'failed', 'measured'].includes(c.status)).map((c) => c.name).join(' and '));
  let acknowledged = $state(false);
  // Another check bundle needs another review.
  keyed(() => `${rev.id}\u0000${rev.check_bundle?.id ?? ''}`, () => { acknowledged = false; });
  let dialog: HTMLDialogElement | undefined = $state();
  const submission = new Submission();

  $effect(() => { dialog?.showModal(); });
  let done = false;
  // The close event comes later. Do not wait for it: the operator can open the dialog again at once.
  function close() {
    if (submission.busy) return;
    dialog?.close();
    void closed();
  }
  async function closed() {
    if (done) return;
    done = true;
    onclose();
    await tick();
    // The browser returns focus to the button that opened the dialog, if it is still there.
    if (document.activeElement === document.body) next()?.focus();
  }
  async function approve(event: MouseEvent) {
    if (submission.busy || !pending || (failed && !acknowledged)) return;
    const bundle = rev.check_bundle;
    const r = await submission.send('edits.approve', { id: rev.id, sha256: rev.sha256, ...(failed && bundle ? { acknowledge_bundle: bundle.id } : {}) },
      ({ id, ...body }, key) => api.approveScratch(id, body, key.replace(/^conv-/, 'approve-')) as Promise<unknown>, event);
    if (r) {
      onapproved?.(parseScratchRevision(r) ?? { ...rev, state: 'approved' });
      await tick();
      close();
    }
  }
</script>

<dialog bind:this={dialog} aria-labelledby="{uid}-h" aria-describedby="{uid}-d" onclose={closed} oncancel={(e) => { if (submission.busy) e.preventDefault(); }}>
  <form method="dialog" onsubmit={(e) => e.preventDefault()}>
    <h2 id="{uid}-h">Approve publication</h2>
    <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users must be able to scroll the evidence.) -->
    <div class="evidence stack" tabindex="0" role="region" aria-label="What you approve">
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
    </div>
    <div class="decide">
    {#if failed && pending}
      <label class="note bad small ack">
        <input type="checkbox" bind:checked={acknowledged} disabled={submission.busy} />
        <span>{failed} failed. I read the results and approve this revision with the failed {failed.includes(' and ') ? 'checks' : 'check'}.</span>
      </label>
    {/if}
    {#if submission.error}<p class="note bad" role="alert">{submission.error}</p>{/if}
    <div role="status" class="moved">
      {#if !pending && !submission.busy}<p class="note warn small">{live ? `The state is now ${scratchState(live).label}.` : 'This revision was discarded.'} Another client changed it while this dialog was open. You cannot approve it here.</p>{/if}
    </div>
    <div class="actions">
      {#if failed && pending && !acknowledged}<span class="xs muted" id="{uid}-ack">Acknowledge the failed result first.</span>{/if}
      <button type="button" class="btn" aria-disabled={submission.busy} onclick={close}>{pending || submission.busy ? 'Keep pending' : 'Close'}</button>
      <button type="button" class="btn primary" disabled={!!failed && !acknowledged} aria-disabled={submission.busy || !pending} aria-busy={submission.busy} aria-describedby={failed && !acknowledged ? `${uid}-ack` : undefined} onclick={approve}>{submission.busy ? 'Approving…' : 'Approve this hash'}</button>
    </div>
    </div>
  </form>
</dialog>

<style>
  dialog {
    width: min(720px, calc(100vw - 2 * var(--s-4)));
    max-width: none;
    max-height: calc(100dvh - 2 * var(--s-4));
    overflow: hidden;
    padding: 0;
    border: 1px solid var(--line);
    border-radius: var(--r-card);
    background: var(--surface);
    color: var(--text);
  }
  dialog::backdrop {
    background: rgba(0, 0, 0, 0.55);
  }
  /* The evidence scrolls. The decision stays in view. */
  form {
    display: flex;
    flex-direction: column;
    max-height: inherit;
  }
  h2 {
    font-size: var(--fs-lg);
    font-weight: 600;
    padding: var(--s-4) var(--s-5) var(--s-3);
  }
  .evidence {
    min-height: 0;
    overflow-y: auto;
    padding: 2px var(--s-5) var(--s-4);
  }
  .evidence:focus-visible {
    outline-offset: -2px;
  }
  .decide {
    display: flex;
    flex-direction: column;
    gap: var(--s-3);
    padding: var(--s-3) var(--s-5) var(--s-4);
    border-top: 1px solid var(--line);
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
  .moved:not(:has(p)) {
    margin-bottom: calc(-1 * var(--s-3));
  }
  .actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: flex-end;
    gap: var(--s-2);
  }
  /* A phone needs the width for the values: use the whole screen. */
  @media (max-width: 640px) {
    dialog {
      width: 100vw;
      height: 100dvh;
      max-height: 100dvh;
      margin: 0;
      border: 0;
      border-radius: 0;
    }
    form {
      height: 100%;
    }
    h2,
    .evidence,
    .decide {
      padding-inline: var(--s-4);
    }
    .evidence {
      flex: 1;
    }
    .actions .btn {
      flex: 1 1 40%;
      min-height: 44px;
    }
    .actions span {
      flex: 1 0 100%;
    }
  }
</style>
