<script module lang="ts">
  // Keep the registration draft in this tab when the router unmounts this view.
  const draft = $state({ host: '', path: '', kind: 'gguf', name: '' });
</script>

<script lang="ts">
  import { tick, untrack } from 'svelte';
  import { api, errorText } from '../lib/api';
  import { brewery } from '../lib/store.svelte';
  import { BUNDLE_KINDS, WEIGHT_SOURCES, MODEL_KINDS, basename, formatBytes, hostName, isActive, kindLabel, modelLabel, entryLabel } from '../lib/format';
  import { weightAccess } from '../lib/weight-access';
  import HostSelect from '../components/HostSelect.svelte';
  import HfDownload from '../components/HfDownload.svelte';
  import QsaTrainer from '../components/QsaTrainer.svelte';
  import PortableInspector from '../components/PortableInspector.svelte';
  import Lineage from '../components/Lineage.svelte';
  import { hashParam, route } from '../lib/route.svelte';
  import Combobox from '../components/Combobox.svelte';
  import { hostOptions, nameSuggestions } from '../lib/pickers';
  import { completionText, IDLE, PathSuggester, type PathState } from '../lib/paths';
  import type { ComboOption } from '../lib/combobox';
  import Confirm from '../components/Confirm.svelte';
  import FieldError from '../components/FieldError.svelte';
  import Badge from '../components/Badge.svelte';
  import WorkflowGate from '../components/WorkflowGate.svelte';
  import { hostWorkflowEligibility } from '../lib/eligibility';
  import { focusAfterRemoval } from '../lib/focus';
  import { unsavedChanges } from '../lib/unsaved-changes.svelte';
  import { jobPrefill, prefillHash, quickActionsForModel } from '../lib/job-prefill.svelte';
  import type { JobSummary, Model, Prompt } from '../lib/types';

  const models = $derived(brewery.state?.models ?? []);
  const prompts = $derived(brewery.state?.prompts ?? []);
  const hosts = $derived(brewery.state?.hosts ?? []);
  const jobs = $derived(brewery.jobs);
  let inspecting = $state('');
  const inspected = $derived(models.find(m => m.id === inspecting));
  let inspector = $state<PortableInspector>();
  let launcher: HTMLElement | null = null;
  async function inspect(event: MouseEvent, id: string) {
    launcher = event.currentTarget as HTMLElement;
    inspecting = id;
    await tick();
    inspector?.open(event);
  }
  function closeInspector() {
    void focusAfterRemoval(() => { inspecting = ''; }, () =>
      launcher?.isConnected ? launcher : document.getElementById('lib-filter'));
  }
  let teacherId = $state('');
  const teacher = $derived(models.find(m => m.id === teacherId && m.kind === 'hf'));
  async function openTrainer(id: string) {
    teacherId = id;
    await tick();
    document.getElementById('qsa-heading')?.focus();
  }

  // Register form
  let regBusy = $state(false);
  let regError = $state<string | null>(null);
  let regDone = $state<string | null>(null);
  const pathProblem = $derived(draft.path.trim() === '' ? null : draft.path.trim().startsWith('/') ? null : 'Use an absolute path that starts with /.');
  // Path suggestions from the selected worker. They only help typing:
  // a manual absolute path is valid when the worker is offline.
  let paths = $state<PathState>(IDLE);
  const suggester = new PathSuggester((h, prefix, signal) => api.suggestPaths(h, prefix, signal), (s) => (paths = s));
  $effect(() => () => suggester.cancel());
  $effect(() => {
    // A host change drops the old host's results.
    const h = draft.host;
    suggester.cancel();
    paths = { ...IDLE, host: h };
    if (document.activeElement?.id === 'reg-path') untrack(() => suggester.request(h, draft.path));
  });
  const pathOptions = $derived<ComboOption[]>(
    paths.host === draft.host
      ? paths.items.map((it) => ({ value: completionText(it), label: completionText(it), detail: it.kind === 'directory' ? 'Directory' : 'File' }))
      : [],
  );
  const pathStatus = $derived.by(() => {
    if (!draft.host) return 'Select a host to list paths on it. You can also type the full path.';
    if (paths.status === 'loading') return `Listing ${paths.prefix || 'roots'} on ${hostName(hosts, draft.host)}…`;
    if (paths.status === 'error' || paths.status === 'unavailable' || (paths.status === 'idle' && paths.message)) return `${paths.message} You can still type the full path.`;
    if (paths.status === 'ready' && paths.truncated) return 'More entries exist. Type more of the name to narrow the list.';
    return null;
  });
  const nameOptions = $derived(nameSuggestions(draft.path, models));
  const nameInUse = $derived(draft.name.trim() !== '' && models.some((m) => m.name === draft.name.trim()));

  const registration = $derived(hostWorkflowEligibility(brewery.state?.eligibility, draft.host, 'register_manual'));
  const regBlockers = $derived([
    ...(!draft.host ? ['Select a host.'] : registration?.eligible === false
      ? [...registration.reasons.map((reason) => reason.text), 'Select a different host.'] : []),
    ...(draft.path.trim() ? [] : ['Enter the path on that host.']),
    ...(pathProblem ? [pathProblem] : []),
  ]);

  async function register(e: SubmitEvent) {
    e.preventDefault();
    if (regBlockers.length) return;
    regBusy = true;
    regError = null;
    regDone = null;
    try {
      const m = await api.addModel({ host: draft.host, path: draft.path.trim(), kind: draft.kind, ...(draft.name.trim() ? { name: draft.name.trim() } : {}) });
      regDone = `Registered ${modelLabel(m)}. The file is not read or copied until a job uses it.`;
      draft.path = '';
      draft.name = '';
      await brewery.refresh();
    } catch (err) {
      regError = errorText(err);
    } finally {
      regBusy = false;
    }
  }

  // Filter
  let filter = $state('');
  let hostFilter = $state('');
  let entriesHeading: HTMLElement | undefined = $state();
  // An entry link shows one entry and brings the list into view.
  const entry = $derived(hashParam(route.hash, 'entry'));
  $effect(() => {
    if (!entry) return;
    void route.entry;
    filter = '';
    hostFilter = '';
    void tick().then(() => {
      entriesHeading?.scrollIntoView({ block: 'start' });
      entriesHeading?.focus({ preventScroll: true });
    });
  });
  function showAll() {
    route.replaceQuery('#/library');
    entriesHeading?.focus();
  }
  const shown = $derived(
    models.filter(
      (m) =>
        (!entry || m.id === entry) &&
        (!hostFilter || m.host === hostFilter) &&
        (!filter || m.id === filter || `${entryLabel(m, jobs)} ${m.path} ${m.kind}`.toLowerCase().includes(filter.toLowerCase())),
    ),
  );

  // Pre-index host lookups, job lookups, and active job counts once instead of scanning per row.
  const hostById = $derived(new Map(hosts.map((h) => [h.id, h])));
  const jobById = $derived(new Map(jobs.map((j) => [j.id, j])));
  const activeByModel = $derived.by(() => {
    const map = new Map<string, JobSummary[]>();
    for (const j of jobs) {
      if (!isActive(j.state)) continue;
      for (const id of j.input_ids) {
        let list = map.get(id);
        if (!list) {
          list = [];
          map.set(id, list);
        }
        list.push(j);
      }
    }
    return map;
  });

  // Removal
  function usedBy(m: Model) {
    return activeByModel.get(m.id) ?? [];
  }
  async function remove(m: Model) {
    if (usedBy(m).length) return false;
    await api.removeModel(m.id);
    await brewery.refresh();
  }

  // Prompts
  let pName = $state('');
  let pText = $state('');
  let pBusy = $state(false);
  let pError = $state<string | null>(null);
  let openPrompt = $state<string | null>(null);
  let editing = $state<Prompt | null>(null);
  let pSaved = $state('');
  let pTried = $state(false);
  const pNameError = $derived(pTried && !pName.trim() ? 'Enter a name.' : undefined);
  const pTextError = $derived(pTried && !pText ? 'Enter the prompt text.' : undefined);
  const promptToggleId = (id: string) => `prompt-${encodeURIComponent(id)}`;
  const promptGuard = unsavedChanges(() => (editing?.name ?? '') !== pName || (editing?.text ?? '') !== pText);
  async function editPrompt(p: Prompt) {
    if (pBusy || !promptGuard.confirm()) return;
    editing = p;
    pName = p.name;
    pText = p.text;
    pError = null;
    pSaved = '';
    pTried = false;
    await tick();
    document.getElementById('p-name')?.focus();
  }
  function resetPrompt() {
    editing = null;
    pName = '';
    pText = '';
    pError = null;
    pTried = false;
  }
  function cancelPromptEdit() {
    if (!editing || !promptGuard.confirm()) return;
    const id = editing.id;
    void focusAfterRemoval(resetPrompt, () => document.getElementById(promptToggleId(id)));
  }
  async function deletePrompt(id: string) {
    await api.deletePrompt(id);
    await brewery.refresh();
  }
  async function savePrompt(e: SubmitEvent) {
    e.preventDefault();
    if (pBusy) return;
    pTried = true;
    pSaved = '';
    if (!pName.trim() || !pText) {
      document.getElementById(pName.trim() ? 'p-text' : 'p-name')?.focus();
      return;
    }
    pBusy = true;
    pError = null;
    try {
      const input = { name: pName.trim(), text: pText };
      if (editing) {
        const id = editing.id;
        await api.updatePrompt(id, input);
        openPrompt = id;
        await focusAfterRemoval(resetPrompt, () => document.getElementById(promptToggleId(id)));
      } else {
        await api.addPrompt(input);
        resetPrompt();
      }
      pSaved = `Saved prompt “${input.name}”.`;
      await brewery.refresh();
    } catch (err) {
      pError = errorText(err);
    } finally {
      pBusy = false;
    }
  }

  const selectedKind = $derived(MODEL_KINDS.find((k) => k.value === draft.kind));
</script>

<div class="stack">
  <div class="head">
    <h1 tabindex="-1">Library</h1>
    <p class="muted small">Entries point to files on a host. Adding or removing an entry never changes or deletes the original files.</p>
    <div class="row">
      <a class="btn small" href="#/weights">Open weight editor</a>
      <span class="muted small">Edit a GGUF, native HGN, SafeTensors file or indexed Hugging Face checkpoint on its registered host.</span>
    </div>
  </div>

  <HfDownload />
  <Lineage {models} />
  {#if teacher}{#key teacher.id}<QsaTrainer {teacher} />{/key}{/if}
  <section class="panel" aria-labelledby="reg-h">
    <header><h2 id="reg-h">Register an entry</h2></header>
    <WorkflowGate workflow="register_manual">
    <form class="body stack" onsubmit={register} novalidate>
      <div class="reg">
        <HostSelect bind:value={draft.host} id="reg-host" workflow="register_manual" hideIneligible />
        <div class="field grow">
          <Combobox
            bind:value={draft.path}
            id="reg-path"
            label="Path on host"
            free
            filter={false}
            mono
            options={pathOptions}
            loading={paths.status === 'loading'}
            status={pathStatus}
            emptyText={paths.status === 'ready' ? 'No entries with this prefix.' : ''}
            placeholder="/models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf…"
            invalid={!!pathProblem}
            describedby="reg-path-hint"
            onfocus={() => {
              if (paths.status === 'idle' || paths.host !== draft.host) suggester.request(draft.host, draft.path);
            }}
            ontextinput={(t) => suggester.request(draft.host, t)}
            onpick={(o) => o.detail === 'Directory'}
          />
          <span class="hint" id="reg-path-hint">{pathProblem ?? 'Absolute path. Pick a directory to list it. The worker checks access and hashes the file when a job uses it.'}</span>
        </div>
        <div class="field">
          <label for="reg-kind">Kind</label>
          <select id="reg-kind" class="input" bind:value={draft.kind} aria-describedby="reg-kind-hint">
            {#each MODEL_KINDS as k (k.value)}<option value={k.value}>{k.label}</option>{/each}
          </select>
          <span class="hint" id="reg-kind-hint">{selectedKind?.hint}</span>
        </div>
        <div class="field">
          <Combobox
            bind:value={draft.name}
            id="reg-name"
            label="Name (optional)"
            free
            options={nameOptions}
            placeholder={draft.path ? basename(draft.path) : 'Defaults to file name'}
            emptyText="No suggestion. Type any name."
            describedby="reg-name-hint"
          />
          <span class="hint" id="reg-name-hint">{nameInUse ? 'Another entry uses this name. Pickers add the entry ID to tell them apart.' : 'Leave empty to use the file or directory name.'}</span>
        </div>
      </div>
      <div class="row">
        <button type="submit" class="btn primary" disabled={regBusy || regBlockers.length > 0} aria-describedby={regBlockers.length ? 'reg-why' : undefined}>
          {regBusy ? 'Registering…' : 'Register'}
        </button>
        {#if regBlockers.length}<span class="xs muted" id="reg-why">{regBlockers.join(' ')}</span>{/if}
      </div>
      <div aria-live="polite">
        {#if regError}<p class="note bad" role="alert">{regError}</p>{/if}
        {#if regDone}<p class="note info">{regDone}</p>{/if}
      </div>
    </form>
    </WorkflowGate>
  </section>

  {#if inspected}
    {#key inspected.id}<PortableInspector source={inspected} close={closeInspector} bind:this={inspector} />{/key}
  {/if}
  <section class="panel" aria-labelledby="models-h">
    <header>
      <h2 id="models-h" tabindex="-1" bind:this={entriesHeading}>Library entries <span class="muted num small">({models.length})</span></h2>
      <div class="filters">
        <label class="sr-only" for="lib-filter">Filter entries</label>
        <input id="lib-filter" class="input" type="search" bind:value={filter} placeholder="Filter…" autocomplete="off" />
        <Combobox bind:value={hostFilter} id="lib-host" label="Host filter" labelHidden optional optionalLabel="All hosts" options={hostOptions(hosts)} emptyText="No host matches." />
      </div>
    </header>
    {#if entry}
      <div class="row only small">
        <span>{shown.length ? 'Showing 1 entry from a link.' : 'This entry is not in the Library.'}</span>
        <button type="button" class="btn small" onclick={showAll}>Show all entries</button>
      </div>
    {/if}
    {#if models.length === 0}
      <p class="empty">No entries yet. Register a GGUF, checkpoint or bundle above.</p>
    {:else if shown.length === 0 && entry}
      <p class="empty">It was removed, or the link is not correct.</p>
    {:else if shown.length === 0}
      <p class="empty">No entry matches the filter.</p>
    {:else}
      <div class="table-wrap">
        <table class="data stackable">
          <caption class="sr-only">Library entries{#if entry || filter || hostFilter}{' '}matching the filter ({shown.length} of {models.length}){/if}</caption>
          <thead>
            <tr>
              <th scope="col">Name</th>
              <th scope="col">Kind</th>
              <th scope="col">Host</th>
              <th scope="col">Path</th>
              <th scope="col">Identity</th>
              <th scope="col"><span class="sr-only">Actions</span></th>
            </tr>
          </thead>
          <tbody>
            {#each shown as m (m.id)}
              {@const busyJobs = usedBy(m)}
              {@const hostObj = hostById.get(m.host)}
              {@const edit = WEIGHT_SOURCES.includes(m.kind) ? weightAccess(m, hostObj) : null}
              {@const sourceJob = m.job_id ? jobById.get(m.job_id) : undefined}
              {@const quick = quickActionsForModel(m)}
              <tr>
                <td>
                  <div class="name break">{entryLabel(m, jobs)}</div>
                  {#if quick.length}
                    <div class="quick-actions">
                      {#each quick as action (action.label)}
                        <a class="quick-link xs" href={prefillHash(action.prefill)} aria-label="{action.label} {modelLabel(m)}"
                          onclick={() => { jobPrefill.stage(action.prefill); }}>{action.label}</a>
                      {/each}
                    </div>
                  {/if}
                </td>
                <td class="nowrap" data-label="Kind">{kindLabel(m.kind)}</td>
                <td class="break" data-label="Host">{hostObj?.name ?? (m.host || 'no host')}</td>
                <td class="mono xs break path" data-label="Path">{m.path}</td>
                <td class="xs identity" data-label="Identity">
                  <Badge tone={m.available === true ? 'ok' : m.available === false ? 'warn' : 'muted'} label={m.available === true ? 'Available' : m.available === false ? 'Unavailable' : 'Unknown'} />
                  {#if m.reason || m.available !== true}<div class="muted break">{m.reason || (m.available === false ? 'The source file is not available.' : 'The controller has not checked this file.')}</div>{/if}
                  {#if m.sha256}<div class="break">SHA-256 <span class="mono">{m.sha256}</span></div>{:else}<div class="muted">Not yet hashed</div>{/if}
                  {#if m.quality_status === 'not_checked'}<div class="muted">{m.quality_reason ?? 'Quality not checked.'}</div>
                  {:else if m.quality_status === 'passed'}<div>Runtime check passed.</div>{/if}
                  {#if typeof m.bytes === 'number'}<div class="num muted" title={`${m.bytes} bytes`}>{formatBytes(m.bytes)}</div>{/if}
                  {#if m.job_id}<a class="break" href="#/jobs/{encodeURIComponent(m.job_id)}">Output of job <span class="mono">{m.job_id}</span></a>{/if}
                </td>
                <td class="actions">
                    {#if m.kind === 'weights' || WEIGHT_SOURCES.includes(m.kind) || BUNDLE_KINDS.has(m.kind)}
                      <button class="btn ghost small" type="button" aria-label="Inspect weights of {modelLabel(m)}" onclick={e => inspect(e, m.id)}>Inspect weights</button>
                    {/if}
                    {#if m.kind === 'hf'}
                      <button class="btn ghost small" type="button" aria-label="Train QSA indexer for {modelLabel(m)}" onclick={() => openTrainer(m.id)}>Train QSA indexer</button>
                    {/if}
                    {#if edit?.allowed}
                      <a class="btn ghost small" href="#/weights?source={encodeURIComponent(m.id)}" aria-label="Edit weights of {modelLabel(m)}">Edit weights</a>
                    {:else if edit}
                      <div class="xs muted edit-reason">
                        <button type="button" class="btn ghost small" disabled aria-describedby="edit-why-{m.id}">Edit weights</button>
                        <div id="edit-why-{m.id}">{edit.reason}</div>
                        {#if m.available !== false}<a class="btn ghost small" href={edit.fixAnchor}>Host settings</a>{/if}
                      </div>
                    {/if}
                    <Confirm trigger="Remove…" triggerClass="ghost" triggerLabel="Remove {modelLabel(m)} from library" name="Confirm removal"
                      keep="Keep entry" confirm="Remove entry" busyLabel="Removing…" disabled={busyJobs.length > 0} blocked={busyJobs.length > 0}
                      title={busyJobs.length ? `Used by active job ${busyJobs[0].id}` : undefined}
                      action={() => remove(m)} next={() => document.getElementById('lib-filter')}>
                      This removes only the entry. The files stay on the host.
                      {#if m.host === 'backend-hf'}
                        You cannot register it again by hand.
                        {#if m.kind === 'weight-calibration'}
                          Upload the calibration batch again in Weights.
                        {:else if sourceJob?.kind === 'weight_apply'}
                          You cannot restore this revision. A new Apply needs the input files and creates a new entry.
                        {:else if m.job_id && brewery.hasOlder && !brewery.missing.has(m.job_id) && !sourceJob}
                          The page could not read the job that made this entry. Open that job first.
                        {:else}
                          Download the source again to add the entry.
                        {/if}
                      {/if}
                    </Confirm>
                    {#if busyJobs.length}<div class="xs muted">In use by an active job</div>{/if}
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
  </section>

  <div class="grid-2">
    <section class="panel" aria-labelledby="prompt-h">
      <header><h2 id="prompt-h">{editing ? 'Edit prompt' : 'Save a prompt'}</h2></header>
      <form class="body stack" onsubmit={savePrompt} aria-busy={pBusy} novalidate>
        <div class="field">
          <label for="p-name">Name</label>
          <input id="p-name" class="input" bind:value={pName} autocomplete="off" required
            aria-invalid={pNameError ? 'true' : undefined} aria-describedby={pNameError ? 'p-name-error' : undefined} />
          <FieldError id="p-name-error" error={pNameError} />
        </div>
        <div class="field">
          <label for="p-text">Prompt text</label>
          <textarea id="p-text" class="input" bind:value={pText} rows="5" required
            aria-invalid={pTextError ? 'true' : undefined} aria-describedby={pTextError ? 'p-text-error' : undefined}></textarea>
          <FieldError id="p-text-error" error={pTextError} />
          <span class="hint num">{pText.length.toLocaleString()} characters. Saved exactly as typed.</span>
        </div>
        <div class="row">
          {#if editing}
            <button type="submit" class="btn primary" aria-disabled={pBusy}>{pBusy ? 'Saving…' : 'Save changes'}</button>
            <button type="button" class="btn ghost" disabled={pBusy} onclick={cancelPromptEdit}>Cancel edit</button>
          {:else}
            <button type="submit" class="btn primary" aria-disabled={pBusy}>{pBusy ? 'Saving…' : 'Save prompt'}</button>
          {/if}
        </div>
        <div aria-live="polite">{#if pError}<p class="note bad" role="alert">{pError}</p>{:else if pSaved}<p class="note info">{pSaved}</p>{/if}</div>
      </form>
    </section>

    <section class="panel" aria-labelledby="prompts-h">
      <header><h2 id="prompts-h" tabindex="-1">Saved prompts <span class="muted num small">({prompts.length})</span></h2></header>
      {#if prompts.length === 0}
        <p class="empty">No saved prompts.</p>
      {:else}
        <ul class="prompts">
          {#each prompts as p (p.id)}
            <li>
              <button id={promptToggleId(p.id)} type="button" class="ptoggle" aria-expanded={openPrompt === p.id} onclick={() => { openPrompt = openPrompt === p.id ? null : p.id; }}>
                <span class="truncate">{p.name}</span>
                <span class="xs muted truncate">{p.text.slice(0, 80)}</span>
              </button>
              {#if openPrompt === p.id}
                <div class="body stack">
                  <pre class="block">{p.text}</pre>
                  <div class="row">
                    <button type="button" class="btn small" disabled={pBusy} onclick={() => editPrompt(p)}>Edit prompt</button>
                    <Confirm trigger="Delete prompt" triggerClass="ghost" name="Confirm prompt deletion" keep="Keep prompt" confirm="Delete prompt"
                      busyLabel="Deleting…" disabled={editing?.id === p.id} action={() => deletePrompt(p.id)}
                      next={() => document.getElementById('prompts-h')}>Delete this saved prompt? You cannot undo this action.</Confirm>
                  </div>
                </div>
              {/if}
            </li>
          {/each}
        </ul>
      {/if}
    </section>
  </div>
</div>

<style>
  .head {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .reg {
    display: grid;
    grid-template-columns: minmax(140px, 0.8fr) minmax(220px, 2.2fr) minmax(160px, 1fr) minmax(140px, 1fr);
    gap: var(--s-3);
    align-items: start;
  }
  @media (max-width: 1000px) {
    .reg {
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    }
    .grow {
      grid-column: 1 / -1;
    }
  }
  @media (max-width: 560px) {
    .reg {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  .filters {
    display: flex;
    gap: var(--s-2);
  }
  .filters :global(.input) {
    min-height: 32px;
    width: 180px;
    max-width: 100%;
  }
  .name {
    font-weight: 500;
  }
  .quick-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 2px 10px;
    margin-top: 4px;
  }
  .quick-link {
    display: inline-flex;
    align-items: center;
    min-height: 24px;
    color: var(--text-2);
    text-decoration: none;
  }
  .quick-link:hover {
    color: var(--accent);
    text-decoration: underline;
  }
  .path {
    max-width: 360px;
    min-width: 160px;
  }
  .actions {
    text-align: right;
  }
  .edit-reason {
    max-width: 220px;
    margin-left: auto;
  }
  .identity {
    min-width: 125px;
  }
  @media (max-width: 640px) {
    .actions, .edit-reason {
      text-align: left;
      margin-left: 0;
    }
  }
  .only {
    padding: var(--s-3) var(--s-4) 0;
  }
  h2:focus {
    outline: none;
  }
  .prompts {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  .prompts li {
    border-bottom: 1px solid var(--line);
  }
  .prompts li:last-child {
    border-bottom: none;
  }
  .ptoggle {
    display: flex;
    flex-direction: column;
    gap: 2px;
    width: 100%;
    padding: 10px var(--s-4);
    background: none;
    border: none;
    text-align: left;
    cursor: pointer;
  }
  .ptoggle:hover {
    background: var(--surface-2);
  }
  .prompts pre {
    margin: 0;
    overflow-wrap: anywhere;
  }
  @media (max-width: 760px) {
    header {
      flex-wrap: wrap;
    }
    .filters {
      width: 100%;
    }
    .filters .input {
      max-width: none;
      flex: 1;
      min-width: 0;
    }
  }
</style>
