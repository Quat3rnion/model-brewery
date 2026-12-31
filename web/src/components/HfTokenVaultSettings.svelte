<script lang="ts">
  import { onMount } from 'svelte';
  import { api, ApiError } from '../lib/api';
  import type { HfTokenVaultStatus } from '../lib/contract.gen';
  import { formatTime } from '../lib/format';
  import { keepFocus } from '../lib/focus';
  import Confirm from './Confirm.svelte';

  let { confirmRefresh, onDirty }: { confirmRefresh: () => boolean; onDirty: (dirty: boolean) => void } = $props();
  const uid = $props.id();
  let status = $state<HfTokenVaultStatus | null>(null);
  let field = $state<HTMLInputElement>(null!);
  let loading = $state(true);
  let busy = $state(false);
  let notice = $state('');
  let error = $state('');

  function clear() {
    if (field) field.value = '';
    onDirty(false);
  }

  function safeError(err: unknown, remove: boolean): string {
    if (err instanceof ApiError) {
      const advice: Record<number, string> = {
        400: remove
          ? 'Could not clear the publishing token. Refresh the status and try again.'
          : 'Check the token format (must start with hf_) and paste only the token.',
        401: 'Sign in to the workbench again, then retry.',
        403: 'Access denied. Open Settings from the workbench address.',
        413: 'The request is too large. Paste only the Hugging Face token.',
        415: 'Unexpected request format. Reload Settings and try again.',
        422: 'The controller could not process the token. Paste only a valid hf_ token.',
        503: 'The controller cannot open its encrypted token vault key file (mode 0600 in the controller data directory).',
      };
      return `HTTP ${err.status}: ${advice[err.status] ?? 'Refresh the publishing token status. If the problem continues, check the controller log.'}`;
    }
    return 'Could not confirm the change. Refresh the publishing token status.';
  }

  async function load() {
    loading = true;
    error = '';
    try {
      const next = await api.hfTokenStatus();
      if (typeof next?.configured !== 'boolean') throw new Error('Invalid status response.');
      status = next;
    } catch {
      status = null;
      error = 'Publishing token vault status is unavailable.';
    } finally {
      loading = false;
    }
  }

  onMount(() => { void load(); });

  async function save() {
    if (status === null || busy) return;
    // Never store the plaintext token in reactive state or persistent storage.
    const token = field?.value.trim() ?? '';
    if (!token) {
      error = 'Enter a publishing token.';
      field?.focus();
      return;
    }
    busy = true;
    notice = error = '';
    try {
      const pending = api.setHfToken(token);
      clear();
      const next = await pending;
      if (typeof next?.configured !== 'boolean' || !next.configured) throw new Error('Unexpected status.');
      status = next;
      notice = 'Encrypted publishing token saved.';
    } catch (err) {
      error = safeError(err, false);
    } finally {
      clear();
      busy = false;
    }
  }

  async function remove() {
    if (status === null || busy) return;
    busy = true;
    notice = error = '';
    try {
      const next = await api.deleteHfToken();
      if (typeof next?.configured !== 'boolean' || next.configured) throw new Error('Unexpected status.');
      status = next;
      notice = 'Encrypted publishing token cleared.';
    } catch (err) {
      error = safeError(err, true);
    } finally {
      busy = false;
    }
  }
</script>

<svelte:window onpagehide={clear} />
<section class="panel" aria-labelledby="{uid}-heading">
  <header><h2 id="{uid}-heading" tabindex="-1">Encrypted Hugging Face publishing token</h2></header>
  <div class="body stack">
    <p class="small muted">
      Stored encrypted at rest (AES-256-GCM) on the controller and synced on demand to eligible publishing workers when a worker token is not already configured.
      The plaintext token is never shown after saving and is not exposed to MCP tools.
    </p>
    {#if loading}
      <p role="status" class="small">Checking publishing token status…</p>
    {/if}
    {#if status !== null}
      <p class="small" aria-live="polite">
        Vault status: <strong>{status.configured ? 'Configured' : 'Not configured'}</strong>
        {#if status.configured && status.hint}
          {' · '}Hint: <code>{status.hint}</code>
        {/if}
        {#if status.configured && status.updated_at_ms}
          {' · '}Updated <span class="num">{formatTime(status.updated_at_ms)}</span>
        {/if}
      </p>
      <form class="stack" onsubmit={(e) => { e.preventDefault(); void keepFocus(save, () => field); }}>
        <div class="field">
          <label for="{uid}-input">New publishing token</label>
          <input
            bind:this={field}
            class="input"
            id="{uid}-input"
            type="password"
            autocomplete="off"
            spellcheck="false"
            autocapitalize="none"
            disabled={busy}
            aria-describedby="{uid}-hint"
            oninput={(e) => onDirty(!!e.currentTarget.value)}
          />
          <span class="hint" id="{uid}-hint">Use a fine-grained Hugging Face write token starting with <code>hf_</code>.</span>
        </div>
        <div class="row">
          <button class="btn primary" type="submit" disabled={busy}>
            {status.configured ? 'Replace publishing token' : 'Save publishing token'}
          </button>
          {#if status.configured}
            <Confirm
              trigger="Clear publishing token"
              triggerClass=""
              small={false}
              name="Confirm publishing token removal"
              keep="Keep token"
              confirm="Confirm clear"
              busyLabel="Clearing…"
              blocked={busy}
              action={remove}
              next={() => field}
            >
              Remove the encrypted publishing token from the controller vault? Flows that publish to Hugging Face will be blocked until a new token is saved.
            </Confirm>
          {/if}
        </div>
      </form>
    {/if}
    {#if notice}<p role="status" class="small">{notice}</p>{/if}
    {#if error}<p class="note warn" role="alert">{error}</p>{/if}
    {#if !loading && (error || status === null)}
      <div>
        <button class="btn small" type="button" disabled={busy} onclick={() => {
          if (confirmRefresh()) {
            clear();
            void keepFocus(load, () => field ?? document.getElementById(`${uid}-heading`));
          }
        }}>Refresh publishing token status</button>
      </div>
    {/if}
  </div>
</section>
