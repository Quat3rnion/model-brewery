<script lang="ts">
  import { api, ApiError, errorText } from '../lib/api';
  import { onMount, tick, untrack } from 'svelte';
  import { SvelteMap } from 'svelte/reactivity';
  import { adminActionAllowed, parseAdminState, type AdminAction, type AdminState } from '../lib/admin';
  import { focusAfterRemoval, keepFocus } from '../lib/focus';
  import { formatTime } from '../lib/format';
  import { brewery } from '../lib/store.svelte';
  import type { PolicyAction } from '../lib/host-policy';
  import type { AdminAction as LaneAction } from '../lib/contract.gen';
  import { keyed } from '../lib/keyed.svelte';
  import { Poller } from '../lib/poller';
  import { hashParam, route } from '../lib/route.svelte';
  import { drafts } from '../lib/worker-drafts.svelte';
  import { settingsLink } from '../lib/worker-settings';
  import WorkerSettings from './worker/WorkerSettings.svelte';
  import WeightEditorSettings from './WeightEditorSettings.svelte';
  import ModelDirectories from './ModelDirectories.svelte';
  import { directoryReceipt, type DirectoryChange } from '../lib/model-directories';
  import HostPolicy from './HostPolicy.svelte';
  import Confirm from './Confirm.svelte';
  import SshHosts from './SshHosts.svelte';
  import Badge from '../components/Badge.svelte';

  let { hostId, selectHost, confirmRefresh, trackDraft, focusRequest, clearFocus, settingsLoaded, refreshReadiness }:
    { hostId: string; selectHost: (id: string) => boolean; confirmRefresh: () => boolean;
      trackDraft: (id: string, host: string, dirty: boolean) => void; focusRequest: string;
      clearFocus: () => void; settingsLoaded: boolean; refreshReadiness: () => Promise<void> } = $props();
  let st = $state<AdminState | null>(null);
  let status = $state<'idle' | 'loading' | 'ok' | 'unavailable' | 'error'>('idle');
  let error = $state<string | null>(null);
  let busy = $state<string | null>(null);
  /** The result of the last action. It shows in the section with the button. */
  let outcome = $state<{ section: Section; host: string; error?: boolean; text: string } | null>(null);
  let pollError = $state<string | null>(null);
  /** Hosts with unsaved local sub-component edits (HostPolicy / ModelDirectories / WeightEditorSettings). */
  const dirtyLocal = new SvelteMap<string, Set<string>>();
  let directoryStatus = $state<{host:string;message:string;error?:boolean}|null>(null);
  let mounted = false;
  function trackHostDraft(id: string, host: string, dirty: boolean) {
    untrack(() => {
      trackDraft(id, host, dirty);
      const current = dirtyLocal.get(host);
      const had = current?.has(id) ?? false;
      if (had === dirty) return;
      const next = new Set(current);
      if (dirty) next.add(id);
      else next.delete(id);
      if (next.size) dirtyLocal.set(host, next);
      else dirtyLocal.delete(host);
    });
  }
  type Section = 'policy' | 'weights' | 'enrollment' | 'runtimes';
  const SECTION: Record<string, Section> = { set_host_policy: 'policy', set_host_resources: 'policy', set_weight_editor: 'weights', setup_weight_editor: 'weights',
    install_runtime: 'runtimes', enable_runtime: 'runtimes', disable_runtime: 'runtimes' };
  /** The focus target of each section link. The first one that is there and enabled gets focus. */
  const sections: Record<string, string[]> = { infrastructure: ['infrastructure'], weights: ['weight-settings-h'],
    policy: ['host-policy-h'], directories: ['model-directories-h'], runtimes: ['wk-h'],
    'worker-status': ['worker-status-h'], resources: ['resources-h'], 'job-limits': ['job-limits-h'], tools: ['tools-h'],
    'weight-reading': ['weight-reading-h'] };
  function destination(section: string) {
    const ids = section === 'weight-reading' && hashParam(route.hash, 'model') ? ['prepare-weights', 'weights-update', 'prepare-h', ...sections[section]] : sections[section];
    return ids.map(id => document.getElementById(id)).find(el => el && !el.matches(':disabled')) ?? null;
  }
  const policy = $derived(hostId ? st?.hosts?.find(h => h.id === hostId) : st?.hosts?.[0]);
  const mountedHosts = $derived((st?.hosts ?? []).filter(h => h.id === policy?.id || dirtyLocal.has(h.id)));
  $effect(() => {
    if (settingsLoaded && !hostId && st) {
      const firstHost = policy?.id ?? st.workers[0]?.id;
      if (firstHost) selectHost(firstHost);
    }
  });
  let deferredRequest: string | undefined;
  $effect(() => {
    if (!focusRequest || !Object.hasOwn(sections, focusRequest)) {
      deferredRequest = undefined;
      return;
    }
    const section = focusRequest;
    const hash = route.hash;
    const request = `${hash}\n${section}`;
    const deferred = deferredRequest === request;
    const initialFocus = document.activeElement;
    const allowed = (el: Element | null) => el === document.body || (el instanceof HTMLAnchorElement && el.hash === hash);
    const ready = focusRequest === 'infrastructure' ||
      (settingsLoaded && (!!st || status === 'unavailable' || status === 'error'));
    const visit = route.capture();
    const cancel = (event: FocusEvent) => {
      if (event.target instanceof Element && !allowed(event.target)) clearFocus();
    };
    document.addEventListener('focusin', cancel);
    void tick().then(() => {
      if (!visit.current() || focusRequest !== section) return;
      const heading = destination(section) ?? (ready ? document.getElementById('infrastructure') : null);
      const focused = document.activeElement;
      if (heading) {
        clearFocus();
        if (allowed(focused) || (!deferred && focused === initialFocus)) {
          // A button alone at the edge of the window has no context.
          if (heading.matches('button')) heading.scrollIntoView({ block: 'center' });
          heading.focus({ preventScroll: heading.matches('button') });
        }
      } else if (allowed(focused)) {
        deferredRequest = request;
      } else {
        clearFocus();
      }
    });
    return () => document.removeEventListener('focusin', cancel);
  });
  const selectedWorker = $derived(st?.workers.find(w => w.id === hostId));
  const blocked = $derived(!!busy || status !== 'ok');

  async function load() {
    if (busy || status === 'loading') return;
    status = 'loading';
    try {
      const s = parseAdminState(await api.adminState());
      if (!s) throw new Error('The controller answered without admin state.');
      st = s;
      status = 'ok';
      error = null;
      pollError = null;
    } catch (e) {
      handle(e);
    }
  }
  function refresh() { if (confirmRefresh()) void keepFocus(load, () => document.getElementById('refresh-infrastructure')); }
  function handle(e: unknown) {
    if (e instanceof ApiError && (e.status === 503 || e.status === 404 || e.status === 405)) {
      status = 'unavailable';
      error = e.status === 503 ? errorText(e) : 'Infrastructure settings are not available on this controller.';
    } else {
      status = 'error';
      error = errorText(e);
    }
  }
  onMount(() => {
    mounted = true;
    void load();
    return () => { mounted = false; poll.stop(); };
  });

  // ---- Worker settings. ----
  const checking = $derived(!!st?.hosts?.some(h => h.lanes?.some(l => l.status === 'checking' || l.draft?.status === 'checking')));
  // The controller answers before a long check or update ends. Follow it. Nothing else on this page needs a loop.
  const poll = new Poller<unknown>({
    load: (signal) => api.adminState(signal),
    done: (raw) => {
      pollError = null;
      if (!busy) st = parseAdminState(raw) ?? st;
    },
    failed: (e) => { pollError = errorText(e); },
    every: () => checking && !busy ? 2000 : null,
  });
  keyed(() => checking && !busy, (on) => {
    if (on) poll.start();
    else {
      poll.stop();
      pollError = null;
    }
  });
  /** Read the state again without a change of the page around it. */
  async function reread() {
    if (busy) return;
    try {
      const next = parseAdminState(await api.adminState());
      if (next && mounted && !busy) {
        st = next;
        pollError = null;
      }
    } catch { /* The page keeps the last values. Refresh infrastructure shows the error. */ }
  }
  async function sendLane(action: LaneAction): Promise<unknown> {
    if (blocked) throw new Error('Another change is in progress. Try again.');
    busy = action.action;
    try {
      const raw = await api.adminAction(action);
      const next = parseAdminState(raw);
      if (!next) throw new Error('Invalid infrastructure settings response. Refresh to check the outcome.');
      st = next;
      pollError = null;
      void brewery.refresh();
      void refreshReadiness();
      return raw;
    } finally { busy = null; }
  }
  const drafted = $derived(st?.hosts?.filter(h => h.id !== policy?.id && drafts.hosts().includes(h.id)) ?? []);

  async function saveDirectory(change:DirectoryChange) {
    if (blocked || !policy?.directories?.available || policy.id !== change.worker || policy.revision !== change.revision) return false;
    busy='directory';
    directoryStatus={host:change.worker,message:'Checking the directory change…'};
    try {
      const receipt=directoryReceipt(await api.planDirectory(change),change);
      if (!mounted || !receipt || policy?.id!==change.worker || policy.revision!==change.revision) throw new Error('The validation did not match the reviewed change. Refresh infrastructure before trying again.');
      const result=parseAdminState(await api.confirmDirectory({worker:change.worker, revision:change.revision, confirmation:receipt.confirmation}));
      if (!result?.hosts?.some(h=>h.id===change.worker && h.revision>change.revision)) throw new Error('Refresh infrastructure to check whether the change was saved.');
      void focusAfterRemoval(() => { st = result; }, () => document.getElementById('model-directories-h'));
      directoryStatus={host:change.worker,message:`Directory change saved for ${change.worker}.`};
      void brewery.refresh();
      return true;
    } catch(e) {
      directoryStatus={host:change.worker,error:true,message:`${errorText(e)}${e instanceof ApiError && e.status===409 ? ' Refresh infrastructure, review the current paths, then save again.' : ''}`};
      return false;
    } finally { busy=null; }
  }

  function act(a: AdminAction | PolicyAction, label: string): Promise<boolean> {
    const heading = document.getElementById(SECTION[a.action] === 'policy' ? 'host-policy-h' : SECTION[a.action] === 'weights' ? 'weight-settings-h' : 'wk-h');
    return keepFocus(() => perform(a, label), () => ('runtime' in a ? document.getElementById(`runtime-${a.runtime}`) : null) ?? heading);
  }
  async function perform(a: AdminAction | PolicyAction, label: string): Promise<boolean> {
    if (!st || blocked) return false;
    busy = label;
    const section = SECTION[a.action] ?? 'enrollment';
    outcome = { section, host: a.worker, text: `${label}…` };
    try {
      const s = parseAdminState(await api.adminAction(a));
      if (!s) throw new Error('Invalid infrastructure settings response. Refresh to check the outcome.');
      st = s;
      const text = a.action === 'set_resource_policy' ? `Pool membership saved for ${a.worker}.`
        : a.action === 'set_host_policy' ? `Admission policy saved for ${a.worker}.`
        : a.action === 'set_host_resources' ? `Resource limits saved for ${a.worker}.`
        : `${label}: complete.`;
      outcome = { section, host: a.worker, text };
      void brewery.refresh();
      void refreshReadiness();
      return true;
    } catch (e) {
      if (e instanceof ApiError && [401,403].includes(e.status)) { handle(e); outcome = null; }
      else outcome = { section, host: a.worker, error: true, text: `${label}: ${errorText(e)}${e instanceof ApiError && e.status === 409 ? ' Refresh infrastructure and review the latest settings before retrying.' : ''}` };
      return false;
    } finally {
      busy = null;
    }
  }
  const STATUS_TONE: Record<string, 'ok' | 'warn' | 'muted' | 'info'> = { active: 'ok', pending: 'warn', unregistered: 'muted', inactive: 'muted' };
</script>

<section class="stack" aria-labelledby="infrastructure">
  <div class="head">
    <h2 id="infrastructure" tabindex="-1">Infrastructure</h2>
    <p class="muted small">Change how each worker reads weights, its folders, limits, tools and job types. Manage worker enrollment, runtimes and conversion pool membership. The audit log records changes.</p>
  </div>
  <SshHosts {confirmRefresh} onDirty={(dirty) => trackDraft('ssh', '', dirty)} />
  <div><button id="refresh-infrastructure" type="button" class="btn small" onclick={refresh} disabled={!!busy || status === 'loading'}>Refresh infrastructure</button></div>
    {#if status === 'loading' && !st}<p class="muted">Loading…</p>{/if}
    {#if status === 'unavailable'}<p class="note warn">Infrastructure settings unavailable: {error}</p>{/if}
    {#if status === 'error'}<div class="note bad" role="alert"><p>{error}{#if st} The page shows the last loaded values. You cannot change them until a refresh succeeds.{/if}</p><button type="button" class="btn small" onclick={refresh}>Retry</button></div>{/if}
    {#if pollError}<p class="note bad small" role="alert">Could not check worker status: {pollError}</p>{/if}

    {#if st}
      <section class="panel" aria-labelledby="host-controls-h">
        <header><h3 id="host-controls-h">Host controls</h3></header>
        <div class="body stack">
          {#if st.hosts?.length}
            <div class="field"><label for="infra-policy-host">Defined host</label>
              <select id="infra-policy-host" class="input" value={hostId || policy?.id} disabled={blocked}
                onchange={(e) => { if (!selectHost(e.currentTarget.value)) e.currentTarget.value = hostId; }}>
                {#if hostId && !policy}<option value={hostId}>{hostId} (not defined)</option>{/if}
                {#each st.hosts as h (h.id)}<option value={h.id}>{h.name === h.id ? h.id : `${h.name} · ${h.id}`}</option>{/each}
              </select>
            </div>
            {#if drafted.length}
              <p class="note warn small">{#each drafted as h, i (h.id)}{i ? ', ' : ''}<a href={settingsLink(h.id, 'resources')}
                onclick={(e) => { if (e.currentTarget.hash === route.hash) void focusAfterRemoval(() => selectHost(h.id), () => document.getElementById('resources-h')); }}>Unsaved settings of {h.name}</a>{/each}</p>
            {/if}
            {#each mountedHosts as host (host.id)}
              {@const active = host.id === policy?.id}
              <div class:stack={active} hidden={!active}>
                <WorkerSettings {host} {active} busy={blocked} {pollError} send={sendLane} reload={reread}>
                  {#snippet editor()}
                    <WeightEditorSettings {host} {active} policies={st?.hosts ?? []} busy={blocked} save={act} formatsBelow={!!host.lanes?.some(l => l.fields.some(f => f.name.startsWith('formats.')))}
                      onDirty={(dirty) => trackHostDraft(`editor:${host.id}`, host.id, dirty)} />
                    {@render result('weights', host.id)}
                  {/snippet}
                  {#snippet directories()}
                    <ModelDirectories {host} {active} busy={blocked} save={saveDirectory}
                      onDirty={(dirty) => trackHostDraft(`directory:${host.id}`, host.id, dirty)} />
                    {#if directoryStatus?.host===host.id}<p class="note small" class:bad={directoryStatus.error} role={directoryStatus.error?'alert':'status'}>{directoryStatus.message}</p>{/if}
                  {/snippet}
                  {#snippet policy()}
                    <HostPolicy {host} {active} busy={blocked} save={act} resourcesAbove={!!host.lanes?.some(l => l.fields.some(f => f.name === 'cpu_threads'))}
                      onDirty={(dirty) => trackHostDraft(`policy:${host.id}`, host.id, dirty)} />
                    {@render result('policy', host.id)}
                  {/snippet}
                </WorkerSettings>
              </div>
            {/each}
          {/if}
          {#if !policy}<p class="muted small">{hostId && st.hosts ? `The selected host (${hostId}) is not defined here.` : st.hosts ? 'No defined hosts reported.' : 'This controller did not report editable host policies.'}</p>{/if}
        </div>
      </section>
      <section class="panel" aria-labelledby="wk-h">
        <header><h3 id="wk-h" tabindex="-1">Runtime enrollment</h3></header>
        {#if !selectedWorker}<p class="empty">The selected host is not in the runtime enrollment catalog.</p>{/if}
        <ul class="workers">
          {#each selectedWorker ? [selectedWorker] : [] as w (w.id)}
            <li class="w">
              <div class="wh">
                <span class="wn">{w.name ?? w.id}</span>
                {#if w.name && w.name !== w.id}<span class="mono xs muted">{w.id}</span>{/if}
                <Badge tone={STATUS_TONE[w.status] ?? 'muted'} label={w.status} />
              </div>
              <div class="row acts">
                {#each [['enroll', 'Enroll', w.can_enroll], ['approve', 'Approve', w.can_approve]] as const as [a, label, can] (a)}
                  {#if can}<button type="button" class="btn small" disabled={blocked} onclick={() => act({ action: a, worker: w.id }, `${label} ${w.id}`)}>{busy === `${label} ${w.id}` ? `${label}…` : label}</button>{/if}
                {/each}
                {#if w.can_deactivate}
                  <Confirm trigger="Deactivate" name="Confirm deactivation of {w.name ?? w.id}" keep="Keep active" confirm="Confirm deactivate" busyLabel="Deactivating…"
                    {blocked} action={() => act({ action: 'deactivate', worker: w.id }, `Deactivate ${w.id}`)} next={() => document.getElementById('wk-h')} />
                {/if}
                {#if !w.can_enroll && !w.can_approve && !w.can_deactivate}<span class="xs muted">No enrollment action is possible now.</span>{/if}
              </div>
              <p class="small"><strong>Conversion pool:</strong> {w.allow_pool ? 'Member' : 'Not a member'}</p>
              <span class="xs muted" id="pool-help">{!w.pool_ceiling && !w.allow_pool ? adminActionAllowed(w, { action: 'set_resource_policy', worker: w.id, allow_pool: true }) : 'The controller can assign conversions to pool members when you do not specify a worker.'}</span>
              {#if w.allow_pool || w.pool_ceiling}
                <div><Confirm trigger="Review pool membership" triggerClass="" describedby="pool-help" name="Change pool membership of {w.name ?? w.id}" keep="Cancel pool change" confirm="Confirm pool membership" busyLabel="Saving…"
                  {blocked} action={() => act({ action: 'set_resource_policy', worker: w.id, allow_pool: !w.allow_pool }, `Change pool membership for ${w.id}`)}
                  next={() => document.getElementById('wk-h')}>{w.allow_pool ? 'Remove' : 'Add'} {w.name ?? w.id} {w.allow_pool ? 'from' : 'to'} the conversion pool?</Confirm></div>
              {/if}
              {@render result('enrollment', w.id)}
              {#if w.runtimes.length}
                <div class="table-wrap">
                  <table class="data">
                    <caption class="sr-only">Runtimes on {w.name ?? w.id}</caption>
                    <thead><tr><th scope="col">Runtime</th><th scope="col">State</th><th scope="col"><span class="sr-only">Action</span></th></tr></thead>
                    <tbody>
                      {#each w.runtimes as r (r.id)}
                        {@const usable = r.enabled && r.installed && r.available}
                        {@const why = adminActionAllowed(w, { action: r.enabled ? 'disable_runtime' : 'enable_runtime', worker: w.id, runtime: r.id })}
                        {@const installWhy = adminActionAllowed(w, { action: 'install_runtime', worker: w.id, runtime: r.id })}
                        <tr>
                          <th scope="row">{r.label ?? r.id}{#if r.label && r.label !== r.id}{' '}<span class="mono xs muted">{r.id}</span>{/if}</th>
                          <td class="st"><Badge tone={usable ? 'ok' : r.enabled ? 'warn' : 'muted'} label={usable ? 'Ready' : r.enabled ? 'Enabled, not usable' : 'Disabled'} /><Badge tone="muted" label={r.installed ? 'Installed' : 'Not installed'} />{#if !r.available}{' '}<span class="xs muted">{r.reason ?? 'Not available on the worker'}</span>{/if}</td>
                          <td class="r">
                            {#if !r.installed && !installWhy}
                              <button id="runtime-{r.id}" type="button" class="btn small" disabled={blocked && busy !== `Install ${r.id} on ${w.id}`} aria-busy={busy === `Install ${r.id} on ${w.id}`} onclick={() => act({ action: 'install_runtime', worker: w.id, runtime: r.id }, `Install ${r.id} on ${w.id}`)}>{busy === `Install ${r.id} on ${w.id}` ? 'Installing…' : 'Install'}</button>
                            {:else if why && r.available}<span class="xs muted">{why}</span>{:else if why}<span class="xs muted">Cannot enable</span>
                            {:else}<button id="runtime-{r.id}" type="button" class="btn small" disabled={blocked} onclick={() => act({ action: r.enabled ? 'disable_runtime' : 'enable_runtime', worker: w.id, runtime: r.id }, `${r.enabled ? 'Disable' : 'Enable'} ${r.id} on ${w.id}`)}>{r.enabled ? 'Disable' : 'Enable'}</button>{/if}
                          </td>
                        </tr>
                      {/each}
                    </tbody>
                  </table>
                </div>
                {@render result('runtimes', w.id)}
                <p class="xs muted">Install runs only the operator-provisioned helper on the worker for that runtime; it accepts no paths or commands. Enabling uses an installed runtime and installs nothing. Install results appear in the audit log.</p>
              {/if}
            </li>
          {/each}
        </ul>
      </section>

      {#if st.unavailable.length}
        <section class="panel" aria-labelledby="na-h">
          <header><h3 id="na-h">Not available from the browser</h3></header>
          <ul class="body na">{#each st.unavailable as u (u.what)}<li><strong>{u.what}:</strong> <span class="muted">{u.reason}</span></li>{/each}</ul>
        </section>
      {/if}

      <section class="panel" aria-labelledby="au-h">
        <header><h3 id="au-h">Audit log</h3></header>
        {#if st.audit.length === 0}<p class="empty">No infrastructure actions yet.</p>
        {:else}
          <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users must be able to scroll the audit table.) -->
          <div class="table-wrap" role="region" aria-label="Audit table" tabindex="0">
            <table class="data">
              <caption class="sr-only">Infrastructure actions, newest first</caption>
              <thead><tr><th scope="col">Time</th><th scope="col">Action</th><th scope="col">Worker</th><th scope="col">Detail</th><th scope="col">Outcome</th></tr></thead>
              <tbody>
                {#each st.audit as a (a.id)}
                  <tr><td class="xs num">{a.at ? formatTime(a.at) : '—'}</td><td>{a.action.replace(/_/g, ' ')}</td><td class="mono xs">{a.worker ?? '—'}</td><td class="xs break">{a.detail ?? '—'}</td><td>{#if a.outcome}<Badge tone={a.outcome === 'applied' ? 'ok' : a.outcome === 'failed' ? 'bad' : 'info'} label={a.outcome} />{:else}<span class="xs muted">—</span>{/if}</td></tr>
                {/each}
              </tbody>
            </table>
          </div>
        {/if}
      </section>
    {/if}
</section>

{#snippet result(section: Section, host: string)}
  {#if outcome?.section === section && outcome.host === host}
    <p class="note small" class:bad={outcome.error} class:info={!outcome.error} role={outcome.error ? 'alert' : 'status'}>{outcome.text}</p>
  {/if}
{/snippet}

<style>
  .head {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .workers {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  .w {
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
    padding: var(--s-3) var(--s-4);
    border-bottom: 1px solid var(--line-soft);
  }
  .w:last-child {
    border-bottom: none;
  }
  .wh {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 10px;
  }
  .wn {
    font-weight: 600;
  }
  .r {
    text-align: right;
  }
  .st {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px 6px;
  }
  th[scope='row'] {
    color: var(--text);
    background: transparent;
    position: static;
    font-weight: 500;
  }
  .na {
    margin: 0;
    padding-left: 2.2em;
    font-size: var(--fs-sm);
  }
</style>
