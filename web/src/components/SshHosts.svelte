<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { fieldError, visibleBlockers } from '../lib/blockers';
  import { focusAfterRemoval, keepFocus } from '../lib/focus';
  import Badge from './Badge.svelte';
  import FieldError from './FieldError.svelte';
  import { listHosts, listIdentities, permitted, probeHostKey, problems, refusal, removeHost, saveHost, sshAction, validEndpoint, type Action, type Definition, type HostKey, type SshHost } from '../lib/ssh-hosts';
  let { confirmRefresh, onDirty }: { confirmRefresh: () => boolean; onDirty: (dirty: boolean) => void } = $props();
  const blank = ():Definition => ({id:'',name:'',host:'',user:'',port:22,fingerprint:''});
  let hosts = $state<SshHost[]>([]);
  let available = $state(false), ready = $state(false), busy = $state(false);
  let error = $state(''), note = $state('');
  let editing = $state(false), revision = $state<number>();
  let draft = $state<Definition>(blank());
  let inventory = $state<Awaited<ReturnType<typeof listIdentities>>>();
  let choice = $state(''), custom = $state('');
  const selection = $derived(choice === 'custom' ? custom : choice || (draft.identity_file ? null : undefined));
  const issues = $derived(problems({...draft,identity_file:selection}));
  let endpointChanged = $state(false);
  let touched = $state<Record<string,boolean>>({});
  let acting = $state('');
  /** The host whose action gave the note or error. Its result shows beside its buttons. */
  let result = $state('');
  let candidate = $state<HostKey>(), probing = $state(false);
  const shown = $derived(visibleBlockers(issues, touched));
  const STATUS = { defined: ['muted', 'Defined'], verified: ['info', 'Connection verified'], planned: ['warn', 'Plan ready for review'], installed: ['ok', 'Installed'] } as const;
  const WORKING = { test: 'Testing the connection…', plan: 'Preparing the installation plan…', install: 'Installing the worker. This can take some minutes…' } as const;
  let removing = $state(''), approved = $state('');
  let firstField = $state<HTMLInputElement>();
  let heading = $state<HTMLElement>();
  let original = $state('');
  const fields = (d: Definition, login: string | null | undefined) =>
    JSON.stringify([d.id, d.name, d.host, d.user, d.port, d.fingerprint, login ?? '']);
  const dirty = $derived(editing && fields(draft, selection) !== original);
  $effect(() => {
    onDirty(dirty);
    return () => onDirty(false);
  });
  function check(field: string, help = '') {
    const bad = !!fieldError(shown, field);
    return {
      onblur: () => { touched[field] = true; },
      'aria-invalid': bad ? 'true' as const : undefined,
      'aria-describedby': [bad ? `ssh-${field}-error` : '', help].filter(Boolean).join(' ') || undefined,
    };
  }
  const reason = (h: SshHost, a: 'test' | 'plan') => refusal(h, a) || (available ? '' : 'The SSH helper is unavailable.');
  const reasons = (h: SshHost) => [...new Set([reason(h, 'test'), reason(h, 'plan')].filter(Boolean))];
  const key = (h:SshHost) => JSON.stringify([h.id,h.revision,h.confirmation]);
  async function run(work:()=>Promise<void>) {
    if (busy) return;
    busy = true; error = note = approved = removing = '';
    if (!acting) result = '';
    try { await work(); } catch(e) { error = e instanceof Error ? e.message : 'Request failed. Refresh the list.'; }
    finally { busy = false; acting = ''; }
  }
  function refresh() { return run(async () => {
    const [state, keys] = await Promise.all([listHosts(),listIdentities().catch(()=>undefined)]);
    inventory = keys;
    hosts = state.hosts; available = state.available; ready = true;
  }); }
  onMount(()=>{ void refresh(); });
  async function edit(h?:SshHost) {
    candidate = undefined; endpointChanged = false; touched = {};
    draft = h ? {...h} : blank(); revision = h?.revision; editing = true;
    custom = h?.identity_file ?? '';
    choice = custom && !inventory?.identities.some(i=>i.path === custom) ? 'custom' : custom;
    original = fields(draft, h?.identity_file);
    error = note = removing = approved = '';
    await tick();
    firstField?.focus();
  }
  function changedAddress() {
    candidate = undefined;
    draft.fingerprint = '';
    endpointChanged = true;
    error = note = '';
  }
  function probe() { return keepFocus(() => run(async () => {
    candidate = undefined; probing = true;
    try { candidate = await probeHostKey(draft.host,draft.port); }
    finally { probing = false; }
  }), () => document.getElementById('ssh-host-key')); }
  function accept() {
    if (!candidate || candidate.host !== draft.host || candidate.port !== draft.port) return;
    void focusAfterRemoval(() => {
      draft.fingerprint = candidate!.fingerprint;
      endpointChanged = false;
      candidate = undefined;
    }, () => document.getElementById('ssh-host-key'));
    note = 'Fingerprint added to the draft. Save the definition to keep it.';
  }
  function update(h:SshHost) { hosts = [...hosts.filter(x=>x.id !== h.id),h].sort((a,b)=>a.id.localeCompare(b.id)); }
  function closeEdit() {
    return focusAfterRemoval(() => editing = false, () => document.getElementById('add-ssh-host') ?? heading);
  }
  function save() { return keepFocus(() => run(async () => {
    update(await saveHost({...draft,identity_file:selection === draft.identity_file ? undefined : selection},revision));
    await closeEdit();
    note = 'Host definition saved.';
  }), () => document.getElementById('add-ssh-host') ?? heading); }
  function action(h:SshHost,a:Action) {
    if (busy) return;
    const confirmed = approved === key(h);
    acting = `${a}:${h.id}`;
    result = h.id;
    return keepFocus(() => run(async () => { update(await sshAction(h,a,confirmed)); note = {test:'Connection verified.',plan:'Installation plan ready for review.',install:'Installation complete.'}[a]; }),
      () => document.getElementById(`ssh-host-${h.id}`));
  }
  function remove(h:SshHost) {
    if (removing !== key(h)) return;
    return keepFocus(() => run(async () => {
      await removeHost(h);
      await focusAfterRemoval(() => hosts = hosts.filter(x=>x.id!==h.id), () => heading);
      note = 'Host definition removed. Remote files were not changed.';
    }), () => document.getElementById(`ssh-remove-${h.id}`) ?? heading);
  }
</script>

<section class="panel" aria-labelledby="ssh-hosts-heading">
  <header><h3 bind:this={heading} id="ssh-hosts-heading" tabindex="-1">SSH hosts</h3></header>
  <div class="body stack">
    <p class="small muted">Define a remote host, verify its SSH identity, then review the installation plan. Saving a definition does not connect to the host.</p>
    <div class="row">
      <button type="button" class="btn small" disabled={busy} onclick={() => { if (confirmRefresh()) void keepFocus(refresh, () => heading); }}>Refresh SSH hosts</button>
      {#if ready && !editing}<button id="add-ssh-host" type="button" class="btn small" disabled={busy} onclick={()=>edit()}>Add SSH host</button>{/if}
    </div>
    {#if !ready && busy}<p role="status">Loading SSH hosts…</p>{/if}
    {#if ready}
      {#if !available}<p class="note warn">The SSH helper is unavailable. You can probe host keys and save definitions, but cannot test connections or install workers.</p>{/if}
      {#if editing}
        <form class="stack" novalidate onsubmit={(e)=>{e.preventDefault(); if (!issues.length) void save();}}>
          <fieldset disabled={busy} class="stack">
            <legend>{revision === undefined ? 'New SSH host' : 'Edit SSH host'}</legend>
            <div class="grid-2">
              <div class="field"><label for="ssh-id">Host ID</label><input id="ssh-id" class="input" required disabled={revision !== undefined} bind:value={draft.id} {...check('id')} />{@render fieldNote('id')}</div>
              <div class="field"><label for="ssh-name">Display name</label><input id="ssh-name" bind:this={firstField} class="input" required bind:value={draft.name} {...check('name')} />{@render fieldNote('name')}</div>
              <div class="field"><label for="ssh-address">Host address</label><input id="ssh-address" class="input" required oninput={changedAddress} bind:value={draft.host} autocomplete="off" spellcheck="false" {...check('host')} />{@render fieldNote('host')}</div>
              <div class="field"><label for="ssh-port">SSH port</label><input id="ssh-port" class="input" required type="number" min="1" max="65535" oninput={changedAddress} bind:value={draft.port} {...check('port')} />{@render fieldNote('port')}</div>
              <div class="field"><label for="ssh-user">SSH account</label><input id="ssh-user" class="input" required bind:value={draft.user} autocomplete="off" spellcheck="false" {...check('user')} />{@render fieldNote('user')}</div>
              <div class="field"><label for="ssh-host-key">Host key fingerprint</label><input id="ssh-host-key" class="input mono" required oninput={()=>{candidate=undefined; note='';}} bind:value={draft.fingerprint} placeholder="SHA256:…" autocomplete="off" spellcheck="false" {...check('fingerprint', 'ssh-pin-help')} />{@render fieldNote('fingerprint')}</div>
            </div>
            <p id="ssh-pin-help" class="xs muted">Read the expected SHA256 fingerprint on the host console with <code>ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub</code>, or get it through another trusted channel. Do not enter a password or private key.</p>
            {#if endpointChanged}<p class="note warn small">The address or port changed. Verify the fingerprint for this new address and port before saving.</p>{/if}
              <div class="row">
                <button class="btn" type="button" disabled={!validEndpoint(draft.host,draft.port)} onclick={probe}>Probe host key</button>
                <span class="xs muted" role="status">{probing ? 'Reading host key…' : 'Reads the key without signing in.'}</span>
              </div>
              {#if candidate}
                <div class="note warn stack" aria-label="Host key review" role="region">
                  <strong>Untrusted host key</strong>
                  <div class="small break">{candidate.host} · port {candidate.port} · {candidate.algorithm}</div>
                  <code class="small break">{candidate.fingerprint}</code>
                  <p class="small">Compare the full fingerprint with the one that you read on the host console. Accept only if every character matches.</p>
                  <div><button class="btn" type="button" onclick={accept}>Accept fingerprint</button></div>
                </div>
              {/if}
            <div class="field"><label for="ssh-login-identity">SSH login identity</label>
              <select id="ssh-login-identity" class="input" bind:value={choice} disabled={!inventory} aria-describedby="ssh-identity-help">
                <option value="">Use controller default</option>
                {#each inventory?.identities ?? [] as i}<option value={i.path}>{i.label} · {i.path}</option>{/each}
                <option value="custom">Custom controller path</option>
              </select>
            </div>
            {#if choice === 'custom'}
              <div class="field"><label for="ssh-identity-path">Identity file path</label><input id="ssh-identity-path" class="input mono" bind:value={custom} disabled={!inventory} autocomplete="off" spellcheck="false" {...check('identity_file', 'ssh-identity-help')} />{@render fieldNote('identity_file')}</div>
            {/if}
            <p id="ssh-identity-help" class="xs muted">
              {#if !inventory}The controller did not report login identities. Refresh SSH hosts to try again.
              {:else if !choice && !inventory.default_configured}No default login identity is configured. Select a key or enter its path before testing the connection.
              {:else}The controller uses this key to sign in to the SSH account.{/if}
              Enter only a file path on the controller, never a password or key contents.
            </p>
            <div class="row">
              <button class="btn primary" disabled={issues.length > 0} aria-describedby={issues.length ? 'ssh-needed' : undefined} type="submit">Save definition</button>
              <button class="btn" type="button" onclick={closeEdit}>Cancel edit</button>
              {#if issues.length}<span class="xs muted" id="ssh-needed"><strong>Needed:</strong> {issues.map(i => i.label).join(', ')}.</span>{/if}
            </div>
          </fieldset>
        </form>
      {:else if !hosts.length}<p class="small muted">No SSH hosts defined.</p>{/if}
      {#each hosts as h (h.id)}
        <article class="stack">
          <h4 class="break" id="ssh-host-{h.id}" tabindex="-1">{h.name}{#if h.name !== h.id}{' '}<span class="small muted">({h.id})</span>{/if}</h4>
          <div class="small break"><Badge tone={STATUS[h.status][0]} label={STATUS[h.status][1]} /> {h.user}@{h.host} · port {h.port} · revision {h.revision}</div>
          <div class="xs mono break">{h.fingerprint}</div>
          {#if !editing}
            {#if h.identity_file}
              <div class="xs break">SSH login identity: <code>{h.identity_file}</code></div>
            {:else if inventory && !inventory.default_configured}
              <p class="small">No SSH login identity. Edit this definition to select a key before testing.</p>
            {/if}
            <div class="row">
              <button class="btn small" type="button" disabled={busy} onclick={()=>edit(h)}>Edit definition</button>
              {#each [['test', 'Test connection'], ['plan', 'Plan installation']] as const as [a, label] (a)}
                {@const why = reason(h, a)}
                <!-- The running button stays focusable, so the keyboard position is not lost. -->
                <button class="btn small" type="button" disabled={(busy && acting !== `${a}:${h.id}`) || !!why} aria-busy={acting === `${a}:${h.id}`} aria-describedby={why ? `ssh-why-${h.id}` : undefined} onclick={()=>action(h,a)}>{label}</button>
              {/each}
              <button id="ssh-remove-{h.id}" class="btn small ghost" type="button" disabled={busy} onclick={()=>{approved='';removing=key(h);}}>Remove definition</button>
            </div>
            {#if reasons(h).length}<p class="xs muted" id="ssh-why-{h.id}">{reasons(h).join(' ')}</p>{/if}
            {#if h.status === 'installed'}
              <p class="small">Next: <a href="#/settings/infrastructure?host={encodeURIComponent(h.id)}&section=policy">set the admission policy and limits</a>, or <a href="#/settings/infrastructure?host={encodeURIComponent(h.id)}&section=runtimes">review the runtimes</a> of this host.</p>
            {/if}
            {#if removing === key(h)}
              <p class="small">Remove this definition from the controller? No remote software or data will be deleted.</p>
              <div class="row"><button class="btn danger" type="button" onclick={()=>remove(h)}>Confirm removal</button><button class="btn" type="button" onclick={()=>focusAfterRemoval(()=>removing='', ()=>document.getElementById(`ssh-remove-${h.id}`))}>Keep host</button></div>
            {:else if permitted(h,'install')}
              <div class="note info stack">
                <strong>Installation plan</strong>
                <p class="small">Install the verified Brewery worker, engine and worker configuration in the home directory of {h.user} on {h.host}. No system services or accounts are changed.</p>
                <div class="xs break">Plan ID (identifies this installation plan): <span class="mono">{h.confirmation}</span></div>
                <label><input type="checkbox" disabled={!available || busy} checked={approved === key(h)} onchange={(e)=>approved=e.currentTarget.checked ? key(h) : ''} /> I confirm this plan for {h.name}.</label>
                <div><button class="btn primary" type="button" disabled={(busy && acting !== `install:${h.id}`) || !available || (!busy && approved !== key(h))} aria-busy={acting === `install:${h.id}`} onclick={()=>action(h,'install')}>{acting === `install:${h.id}` ? 'Installing…' : 'Install on host'}</button></div>
              </div>
            {/if}
            {#if result === h.id}{@render outcome(acting ? WORKING[acting.split(':')[0] as Action] : '')}{/if}
          {/if}
        </article>
      {/each}
    {/if}
    {#if !result}{@render outcome('')}{/if}
  </div>
</section>

{#snippet fieldNote(field: string)}<FieldError id="ssh-{field}-error" error={fieldError(shown, field)} />{/snippet}
{#snippet outcome(working: string)}
  {#if working}<p class="small muted" role="status">{working}</p>{/if}
  {#if note}<p class="note info small" role="status">{note}</p>{/if}
  {#if error}<p class="note bad" role="alert">{error}</p>{/if}
{/snippet}

<style>
  fieldset { min-width: 0; border: 1px solid var(--line-soft); padding: var(--s-3); border-radius: var(--r-tile); }
  article { min-width: 0; padding-top: var(--s-3); border-top: 1px solid var(--line-soft); }
</style>
