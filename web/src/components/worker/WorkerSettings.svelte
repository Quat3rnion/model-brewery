<script lang="ts">
  // All settings of one worker, in one order: status, weights, folders, resources, limits, tools, admission.
  import { onDestroy, tick, untrack, type Snippet } from 'svelte';
  import { ApiError, errorText } from '../../lib/api';
  import type { AdminAction, WorkerDirectoryState, WorkerDraftCheck, WorkerLane, WorkerOverrides, WorkerToolChoice, WorkerToolState } from '../../lib/contract.gen';
  import { focusAfterRemoval, keepFocus } from '../../lib/focus';
  import { formatTime, kindLabel, modelLabel } from '../../lib/format';
  import type { HostPolicy } from '../../lib/host-policy';
  import { hashParam, route } from '../../lib/route.svelte';
  import { brewery } from '../../lib/store.svelte';
  import { drafts } from '../../lib/worker-drafts.svelte';
  import {
    changedFields, compose, isCheckOf, isPreparable, laneForSection, LANE_STATUS, lanesOf, matches, PREPARATION, preparation, savedValue, SETTINGS, settingLabel, tooOld, TOO_OLD,
    toolAnswer, toolFamilies, toolId, toolLabel, uncheckedTools, weightLane, type Edit, type SettingSection,
  } from '../../lib/worker-settings';
  import Badge from '../Badge.svelte';
  import DirectoryField from './DirectoryField.svelte';
  import SettingField from './SettingField.svelte';
  import ToolField from './ToolField.svelte';
  import WeightPreparation from './WeightPreparation.svelte';

  let { host, active, busy, pollError = null, send, reload, editor, directories, policy }: {
    host: HostPolicy; active: boolean;
    /** Another change on this page is in progress. */
    busy: boolean;
    /** Last error while polling admin state for a pending check. */
    pollError?: string | null;
    send: (action: AdminAction) => Promise<unknown>;
    reload: () => Promise<unknown>;
    editor: Snippet; directories: Snippet; policy: Snippet;
  } = $props();
  const uid = $props.id();
  /** Section links use these IDs, so only the visible host has them. */
  const id = (name: string) => active ? name : `${uid}-${name}`;
  const el = (name: string) => document.getElementById(id(name));

  const lanes = $derived(host.lanes ?? []);
  let laneId = $state(untrack(() => (lanes.find((l) => Object.keys(drafts.of(host.id, l.id)).length) ?? weightLane(lanes) ?? lanes[0])?.id));
  const lane = $derived(lanes.find((l) => l.id === laneId) ?? lanes[0]);
  let query = $state('');
  let modelId = $state('');
  // Follow a link to a section: show the lane that has it, and the model that it names.
  const link = $derived(active ? `${route.entry} ${route.hash}` : '');
  $effect.pre(() => {
    if (!link) return;
    const hash = route.hash;
    untrack(() => {
      const named = hashParam(hash, 'host');
      if (named && named !== host.id) return;
      const section = hashParam(hash, 'section');
      if (section) {
        query = '';
        laneId = laneForSection(lanes, section, lane?.id ?? '')?.id ?? laneId;
      }
      modelId = hashParam(hash, 'model') ?? modelId;
    });
  });

  // ---- Draft of the shown lane. ----
  const edits = $derived(lane ? drafts.of(host.id, lane.id) : {});
  const changed = $derived(lane ? changedFields(lane, edits) : []);
  let attempted = $state(false);
  /** Refusals and answers count only for the exact draft that they are about. */
  let refusals = $state<Record<string, { text: string; about: string }>>({});
  let toolAnswers = $state<Record<string, WorkerToolState>>({});
  let folderAnswers = $state<WorkerDirectoryState[]>([]);
  let outcome = $state<{ error?: boolean; text: string } | null>(null);
  let working = $state<string | null>(null);
  let statusNote = $state<{ place: string; text: string } | null>(null);
  let bar = $state<HTMLElement>();
  const blocked = $derived(busy || !!working);
  const about = (name: string) => JSON.stringify(edits[name] ?? null);
  const refused = (name: string) => refusals[name]?.about === about(name) ? refusals[name].text : undefined;
  const answerOf = (name: string) => {
    const edit = edits[name] as WorkerToolChoice | null | undefined;
    const answer = toolAnswers[name];
    return edit && answer?.requested_path === edit.path ? answer : undefined;
  };
  function forget() {
    attempted = false;
    refusals = {};
    toolAnswers = {};
    folderAnswers = [];
    outcome = null;
    statusNote = null;
  }
  function change(name: string, edit: Edit) {
    outcome = null;
    drafts.set(host.id, lane.id, name, edit);
  }
  /** Drop drafts that ask for the saved value. */
  const settle = () => { const now = changedFields(lane, edits); drafts.keep(host.id, lane.id, (name) => now.includes(name)); };
  function chooseLane(next: WorkerLane['id']) { laneId = next; forget(); }
  async function discard() {
    await focusAfterRemoval(() => { drafts.keep(host.id, lane.id, () => false); forget(); }, () => el('resources-h'));
  }

  let openFamilies = $state<Record<string, boolean>>({});
  async function focusProblem() {
    for (const { family, tools: names } of families) if (names.some((name) => refused(name) || compose(lane, edits).errors[name])) openFamilies[family] = true;
    query = '';
    await tick();
    root?.querySelector<HTMLElement>('[aria-invalid="true"]')?.focus();
  }
  let root = $state<HTMLElement>();

  // A check can end after its reply. Then the answer comes with a later read of the state.
  const PROBE_TIMEOUT_MS = 60_000;
  let waiting: {
    lane: string;
    overrides: WorkerOverrides;
    timer: ReturnType<typeof setTimeout>;
    resolve: (check: WorkerDraftCheck | undefined) => void;
    reject: (error: Error) => void;
  } | null = null;
  let waitingCheck = $state(false);
  function clearWaiting() {
    if (!waiting) return null;
    const current = waiting;
    waiting = null;
    waitingCheck = false;
    clearTimeout(current.timer);
    return current;
  }
  function cancelWaiting(reason = 'Check cancelled.') {
    clearWaiting()?.reject(new Error(reason));
  }
  function follow() {
    if (!waiting) return;
    const check = lanes.find((l) => l.id === waiting!.lane)?.draft;
    const mine = isCheckOf(check, waiting.overrides);
    if (mine && check!.status === 'checking') return;
    clearWaiting()?.resolve(mine ? check : undefined);
  }
  $effect(() => { void lanes; follow(); });
  $effect(() => {
    if (pollError && waiting) cancelWaiting(`Could not check worker status: ${pollError}`);
  });
  onDestroy(() => cancelWaiting('Settings view closed before the check finished.'));
  function refuse(name: string, text: string) { refusals[name] = { text, about: about(name) }; }
  /** Ask the worker about the draft of these fields. False when it refuses one of them. */
  async function ask(names: string[]): Promise<boolean> {
    const subject = Object.fromEntries(names.map((name) => [name, edits[name]]));
    const { overrides } = compose(lane, subject);
    await send({ action: 'probe_worker_settings', worker: host.id, lane: lane.id, revision: lane.revision, overrides });
    await tick();
    const answer = await new Promise<WorkerDraftCheck | undefined>((resolve, reject) => {
      const timer = setTimeout(() => cancelWaiting('The worker check timed out. Try again.'), PROBE_TIMEOUT_MS);
      waiting = { lane: lane.id, overrides, timer, resolve, reject };
      waitingCheck = true;
      follow();
    });
    // Without an answer about the paths, a save could store a path that does not work.
    if (!answer?.effective) throw new Error(answer?.reason ?? 'The controller did not keep the answer of the worker. Try again.');
    let ok = true;
    for (const name of names) {
      const edit = subject[name];
      if (name === 'directories' && Array.isArray(edit)) {
        folderAnswers = answer.effective.directories;
        const wrong = folderAnswers.find((d) => !d.ok && (edit as string[]).includes(d.path));
        if (wrong) { ok = false; refuse(name, `${wrong.path}: ${wrong.reason ?? 'the worker cannot read this folder.'}`); }
      }
      if (!name.startsWith('tools.') || !edit) continue;
      const { path } = edit as WorkerToolChoice;
      const state = toolAnswer(answer, name, path);
      if (!state) continue;
      toolAnswers[name] = state;
      if (!state.ok) { ok = false; refuse(name, state.reason ?? 'The worker cannot use this path.'); }
      // Save the measured hash with the path.
      else if (state.sha256 && (drafts.of(host.id, lane.id)[name] as WorkerToolChoice | null)?.path === path) drafts.set(host.id, lane.id, name, { path, sha256: state.sha256 });
    }
    return ok;
  }
  async function failed(e: unknown) {
    if (e instanceof ApiError && e.code === 'invalid_setting' && e.field) {
      if (edits[e.field] !== undefined) {
        refuse(e.field, e.message);
        outcome = { error: true, text: `Nothing was saved. ${settingLabel(e.field)}: see the message at the field.` };
        await focusProblem();
        return;
      }
    }
    if (e instanceof ApiError && e.code === 'revision_conflict') {
      await reload();
      outcome = { error: true, text: 'Another change was saved first. Your changes are kept and nothing was saved. Compare them with the new saved values, then save again.' };
      return;
    }
    outcome = { error: true, text: `Not saved. ${errorText(e)}` };
  }
  async function checkTool(name: string) {
    working = name;
    outcome = null;
    try { await ask([name]); }
    catch (e) {
      if (e instanceof ApiError && e.code === 'invalid_setting') refuse(name, e.message);
      else await failed(e);
    }
    finally { working = null; }
  }
  async function save() {
    if (blocked) return;
    attempted = true;
    outcome = null;
    if (Object.keys(compose(lane, edits).errors).length) { await focusProblem(); return; }
    working = 'save';
    try {
      const paths = [...uncheckedTools(lane, edits), ...(changed.includes('directories') && edits.directories ? ['directories'] : [])];
      if (paths.length && !await ask(paths)) {
        outcome = { error: true, text: 'Nothing was saved. The worker cannot use a path. See the message at the field.' };
        working = null;
        await tick();
        await focusProblem();
        return;
      }
      const sent = JSON.parse(JSON.stringify(edits)) as Record<string, Edit>;
      const target = lane.id;
      const reply = await send({ action: 'set_worker_settings', worker: host.id, lane: target, revision: lane.revision, overrides: compose(lane, edits).overrides });
      drafts.keep(host.id, target, (name) => JSON.stringify(drafts.of(host.id, target)[name]) !== JSON.stringify(sent[name]));
      const now = lanesOf(reply, host.id).find((l) => l.id === target);
      forget();
      outcome = now?.status === 'verified' ? { text: 'Saved and verified.' }
        : now?.status === 'checking' ? { text: 'Saved. The worker checks the settings now.' }
        : { error: true, text: `Saved, but not verified. ${now?.reason ?? 'The worker did not confirm the settings.'}` };
    } catch (e) {
      working = null;
      await failed(e);
    } finally { working = null; }
  }

  // ---- Status and update. ----
  /** The section of the last update click. The cause of a failure belongs there too. */
  let updatePlace = $state('status');
  const updateFailure = $derived(lane?.update?.can_update ? lane.update.reason : undefined);
  async function operate(action: 'probe_worker_settings' | 'update_worker' | 'rollback_worker', place = 'status') {
    if (blocked) return;
    working = `${action} ${place}`;
    statusNote = null;
    const update = action !== 'probe_worker_settings';
    if (update) updatePlace = place;
    try { await send({ action, worker: host.id, lane: lane.id, revision: lane.revision }); }
    catch (e) {
      if (update || (e instanceof ApiError && e.code === 'revision_conflict')) await reload();
      // The lane keeps the cause of a failed update. Do not show it two times.
      const text = errorText(e);
      if (!update || !lane.update?.reason?.includes(text)) statusNote = { place, text };
    } finally { working = null; }
  }
  const BUNDLED = 'This part of the worker belongs to the controller release. It updates with the controller.';
  const canUpdate = $derived(!!lane?.update?.can_update && (lane.update.available || lane.status === 'unsupported'));

  // ---- Weight preparation. ----
  const models = $derived((brewery.state?.models ?? []).filter((m) => m.host === host.id && isPreparable(m)));
  const linked = $derived(brewery.state?.models.find((m) => m.id === modelId));
  const model = $derived(models.find((m) => m.id === modelId) ?? (linked ? undefined : models[0]));

  // ---- Search. ----
  const q = $derived(query.trim());
  const editable = $derived(new Set(lane?.fields.filter((f) => f.editable).map((f) => f.name)));
  const SECTIONS: Record<SettingSection, string> = { 'weight-reading': 'Weight reading and editing', resources: 'Resources', 'job-limits': 'Job limits' };
  const settings = (section: SettingSection) => SETTINGS.filter((s) => s.section === section && editable.has(s.name) && (!q || matches(q, s.label, s.name, s.words)));
  const reading = $derived(settings('weight-reading'));
  const resources = $derived(settings('resources'));
  const limits = $derived(settings('job-limits'));
  const toolNames = $derived([...editable].filter((name) => name.startsWith('tools.')));
  const tools = $derived(toolNames.filter((name) => !q || matches(q, toolLabel(toolId(name)), name, 'tool path')));
  const families = $derived(toolFamilies(tools));
  const known = new Set([...SETTINGS.map((s) => s.name), 'directories']);
  const fixed = $derived((lane?.fields ?? []).filter((f) => !f.editable || !(known.has(f.name) || f.name.startsWith('tools.')))
    .filter((f) => !q || matches(q, settingLabel(f.name), f.name)));
  // Saved before the worker changed. No field shows them, so offer the way out here.
  const stuck = $derived(lane ? lane.fields.filter((f) => !f.editable && savedValue(lane.requested, f.name) !== undefined && edits[f.name] === undefined).map((f) => f.name) : []);
  const part = (...words: string[]) => !q || matches(q, ...words);
  const showStatus = $derived(part('Worker status and update build version protocol check roll back'));
  const showEditor = $derived(part('Weight editing enable disable switch setup'));
  const showPrepare = $derived(part('Prepare a model for weight reading record hash'));
  const showFolders = $derived(part('Model source directories folders paths'));
  const showPolicy = $derived(part('Admission and resource limits pause schedule restrict job types'));
  const laneFolders = $derived(!!lane && editable.has('directories') && (!host.directories?.available || savedValue(lane.requested, 'directories') !== undefined || edits.directories !== undefined));
  const grantFolders = $derived(!laneFolders || !!host.directories?.available);
  const found = $derived(q ? [showStatus && lane, showEditor, showPrepare && lane, showFolders, showPolicy].filter(Boolean).length + reading.length + resources.length + limits.length + tools.length + fixed.length : 0);
</script>

{#snippet oldNote(place: string)}
  {#if lane && tooOld(lane)}
    <div class="note warn old">
      <p>{TOO_OLD}</p>
      {#if canUpdate}<button id={place === 'weights' ? id('weights-update') : undefined} type="button" class="btn small" disabled={blocked && working !== `update_worker ${place}`} aria-busy={working === `update_worker ${place}`}
        onclick={() => keepFocus(() => operate('update_worker', place), () => el(place === 'weights' ? 'weight-reading-h' : `${place}-h`))}>{working === `update_worker ${place}` ? 'Updating…' : 'Update worker'}</button>
      {:else}<p class="small">{lane.update ? lane.update.reason ?? 'This page cannot update this worker. Install the worker again.' : BUNDLED}</p>{/if}
    </div>
    {#if updatePlace === place}{@render cause()}{/if}
    {@render note(place)}
  {/if}
{/snippet}
{#snippet cause()}
  {#if updateFailure && !blocked && lane?.status !== 'checking'}<p class="note bad small break" role="alert">{updateFailure}</p>{/if}
{/snippet}
{#snippet note(place: string)}
  {#if statusNote?.place === place}<p class="note bad small break" role="alert">{statusNote.text}</p>{/if}
{/snippet}
{#snippet fields(list: typeof SETTINGS)}
  <div class="list">
    {#each list as s (`${lane.id} ${s.name}`)}
      <SettingField {lane} setting={s} edit={edits[s.name]} dirty={changed.includes(s.name)} refused={refused(s.name)} {attempted} disabled={blocked} set={(edit) => change(s.name, edit)} {settle} />
    {/each}
  </div>
{/snippet}

<div class="settings" id={id('worker-settings')} bind:this={root}>
  <div class="tools-row">
    <div class="field find">
      <label for="{uid}-find">Find a setting</label>
      <input id="{uid}-find" type="search" class="input" bind:value={query} autocomplete="off" placeholder="For example: RAM, timeout, quantizer" />
    </div>
    {#if lanes.length > 1}
      <div class="field">
        <span id="{uid}-lane">Part of this worker</span>
        <div class="segmented" role="radiogroup" aria-labelledby="{uid}-lane">
          {#each lanes as l (l.id)}
            <label class:on={l.id === lane.id}><input type="radio" name="{uid}-lane" checked={l.id === lane.id} disabled={!!working} onchange={() => chooseLane(l.id)} /> {l.label}</label>
          {/each}
        </div>
      </div>
    {/if}
  </div>
  <p class="xs muted count" role="status">{q ? found ? `${found} ${found === 1 ? 'setting' : 'settings'} found` : 'No setting of this worker has this name.' : ''}</p>
  {#if !lane}<p class="note warn">The controller did not report worker settings for this host. It offers only the controls below.</p>{/if}

  {#if lane && showStatus}
    {@const at = LANE_STATUS[lane.status]}
    <section aria-labelledby={id('worker-status-h')}>
      <div class="row"><h4 id={id('worker-status-h')} tabindex="-1">Worker status and update</h4><Badge tone={at.tone} label={at.label} /></div>
      {#if lane.reason}<p class="small break">{lane.reason}</p>{/if}
      <dl class="facts small">
        <dt>Build</dt><dd class="mono break">{lane.build ?? lane.verified?.effective.worker_build ?? 'Not reported'}</dd>
        {#if lane.verified}<dt>Protocol</dt><dd class="num">{lane.verified.effective.protocol}</dd>{/if}
        <dt>Last check</dt><dd>{#if lane.verified}Revision {lane.verified.revision}, checked {formatTime(lane.verified.checked_at_ms)}{#if lane.verified.revision !== lane.revision}. The saved settings are revision {lane.revision}.{/if}{:else}No check yet{/if}</dd>
      </dl>
      <div class="row">
        <button type="button" class="btn" disabled={blocked && working !== 'probe_worker_settings status'} aria-busy={working === 'probe_worker_settings status'}
          onclick={() => keepFocus(() => operate('probe_worker_settings'), () => el('worker-status-h'))}>{working === 'probe_worker_settings status' || lane.status === 'checking' ? 'Checking…' : 'Check now'}</button>
        {#if canUpdate}<button type="button" class="btn primary" disabled={blocked && working !== 'update_worker status'} aria-busy={working === 'update_worker status'}
          onclick={() => keepFocus(() => operate('update_worker'), () => el('worker-status-h'))}>{working === 'update_worker status' ? 'Updating…' : 'Update worker'}</button>{/if}
        {#if lane.update?.rollback_available}<button type="button" class="btn" disabled={blocked && working !== 'rollback_worker status'} aria-busy={working === 'rollback_worker status'}
          onclick={() => keepFocus(() => operate('rollback_worker'), () => el('worker-status-h'))}>{working === 'rollback_worker status' ? 'Rolling back…' : 'Roll back'}</button>{/if}
      </div>
      {@render cause()}
      {#if canUpdate || lane.update?.rollback_available}
        <p class="xs muted">An update or a roll back changes only the programs. Scratch edits, preparation records, settings and state stay on the worker.</p>
      {/if}
      {#if !lane.update}<p class="xs muted">{BUNDLED}</p>
      {:else if lane.update.reason && !lane.update.can_update}<p class="small">{lane.update.available ? 'A newer build is available. ' : ''}{lane.update.reason}</p>
      {:else if !lane.update.available && lane.status !== 'unsupported'}<p class="xs muted">No newer build is available.</p>{/if}
      {@render note('status')}
    </section>
  {/if}

  <section aria-labelledby={id('weight-reading-h')} hidden={!showEditor && !showPrepare && !reading.length}>
    <h4 id={id('weight-reading-h')} tabindex="-1">{SECTIONS['weight-reading']}</h4>
    <div hidden={!showEditor}>{@render editor()}</div>
    {#if lane}
      {@render oldNote('weights')}
      {#if reading.length}{@render fields(reading)}{/if}
      {#if showPrepare && lane.id !== 'download'}
        <section class="prepare" aria-labelledby={id('prepare-h')}>
          <h5 id={id('prepare-h')} tabindex="-1">Prepare a model for weight reading</h5>
          {#if models.length}
            <div class="field">
              <label for="{uid}-model">Model to prepare</label>
              <select id="{uid}-model" class="input" value={model?.id ?? ''} onchange={(e) => modelId = e.currentTarget.value}>
                {#if !model}<option value="">Select a model</option>{/if}
                {#each models as m (m.id)}<option value={m.id}>{modelLabel(m)} ({PREPARATION[preparation(lane, m, brewery.jobs).state].label.toLowerCase()})</option>{/each}
              </select>
              {#if model}<span class="xs muted mono break">{model.path}</span>{/if}
            </div>
          {:else}<p class="small muted">This host has no registered SafeTensors file or Hugging Face checkpoint. <a href="#/library">Register one in Library</a>.</p>{/if}
          {#if linked && !model}
            <p class="note small">{linked.host !== host.id ? `${modelLabel(linked)} is on another host.` : `${modelLabel(linked)} is a ${kindLabel(linked.kind)}. It needs no record.`}</p>
          {/if}
          {#if model}
            {#key model.id}<WeightPreparation {model} {lane} {reload} buttonId={id('prepare-weights')} />{/key}
          {/if}
          <p class="xs muted">The record states the bytes that this worker read at that time. It does not prove where the files came from.</p>
        </section>
      {/if}
    {/if}
  </section>

  {#if laneFolders && showFolders}
    <section aria-labelledby={id(grantFolders ? 'lane-directories-h' : 'model-directories-h')}>
      <h4 id={id(grantFolders ? 'lane-directories-h' : 'model-directories-h')} tabindex="-1">Model directories</h4>
      {@render oldNote('model-directories')}
      {#key lane.id}
        <DirectoryField host={host.id} {lane} edit={edits.directories} dirty={changed.includes('directories')} refused={refused('directories')} answers={folderAnswers} disabled={blocked}
          set={(edit) => { change('directories', edit); settle(); }} heading={() => el(grantFolders ? 'lane-directories-h' : 'model-directories-h')} />
      {/key}
    </section>
  {/if}
  {#if grantFolders}<div hidden={!showFolders}>{@render directories()}</div>{/if}

  {#if lane}
    {#each [['resources', resources], ['job-limits', limits]] as const as [section, list] (section)}
      {#if list.length}
        <section aria-labelledby={id(`${section}-h`)}>
          <h4 id={id(`${section}-h`)} tabindex="-1">{SECTIONS[section]}</h4>
          {@render oldNote(section)}
          {@render fields(list)}
        </section>
      {/if}
    {/each}
    {#if families.length}
      <section aria-labelledby={id('tools-h')}>
        <h4 id={id('tools-h')} tabindex="-1">Tools and runtimes</h4>
        <p class="small">Programs and folders that the jobs of this worker use. The worker checks a new path and measures its hash before the change is saved. To add a program that is not configured, enter its path.</p>
        {@render oldNote('tools')}
        {#each families as { family, tools: names } (family)}
          {@const wrong = names.filter((name) => lane.verified?.effective.tools[toolId(name)]?.ok === false).length}
          {@const configured = names.filter((name) => lane.verified?.effective.tools[toolId(name)]?.resolved_path).length}
          {@const unsaved = names.filter((name) => changed.includes(name)).length}
          <details class="disclosure" open={!!q || !!openFamilies[family]} ontoggle={(e) => { if (!q) openFamilies[family] = e.currentTarget.open; }}>
            <summary><strong class="small">{family}</strong><span class="xs muted">{names.length} {names.length === 1 ? 'path' : 'paths'}{lane.verified ? `, ${configured} configured` : ''}</span>
              {#if wrong}<Badge tone="bad" label="{wrong} {wrong === 1 ? 'problem' : 'problems'}" />{/if}{#if unsaved}<Badge tone="warn" label="{unsaved} unsaved" />{/if}</summary>
            {#if q || openFamilies[family]}
              {#each names as name (`${lane.id} ${name}`)}
                <ToolField {lane} {name} edit={edits[name]} dirty={changed.includes(name)} refused={refused(name)} answer={answerOf(name)} {attempted} disabled={blocked} checking={working === name}
                  set={(edit) => change(name, edit)} {settle} check={() => keepFocus(() => checkTool(name), () => el('tools-h'))} />
              {/each}
            {/if}
          </details>
        {/each}
      </section>
    {/if}
  {/if}

  <div hidden={!showPolicy}>{@render policy()}</div>

  {#if fixed.length}
    <details class="disclosure">
      <summary class="small">Settings that this page cannot change ({fixed.length})</summary>
      <dl class="fixed small">
        {#each fixed as f (f.name)}<dt class="break">{settingLabel(f.name)}</dt><dd class="muted">{f.reason ?? (f.editable ? 'This page is older than the controller and does not know this setting.' : 'The installation sets this value.')}</dd>{/each}
      </dl>
    </details>
  {/if}
  {#if stuck.length && lane}
    <div class="note warn small stack" role="group" aria-label="Saved settings that this worker does not use">
      <p>This worker does not use some saved settings: <strong class="break">{stuck.map(settingLabel).join(', ')}</strong>.</p>
      <div><button type="button" class="btn small" disabled={blocked} onclick={() => { for (const name of stuck) change(name, null); settle(); }}>Clear these settings</button></div>
    </div>
  {/if}

  {#if lane && (changed.length || outcome || waitingCheck)}
    <div class="save-bar" role="region" aria-label="Unsaved worker settings">
      {#if outcome}<p class="small break" class:bad={outcome.error} role={outcome.error ? 'alert' : 'status'} tabindex="-1" bind:this={bar}>{outcome.text}</p>{/if}
      {#if changed.length}
        <p class="small"><strong class="num">{changed.length} unsaved {changed.length === 1 ? 'change' : 'changes'}</strong> <span class="muted break">on {host.name}{lanes.length > 1 ? `, ${lane.label}` : ''}</span></p>
        <div class="row">
          <button type="button" class="btn primary" disabled={blocked && working !== 'save'} aria-busy={working === 'save'} onclick={() => keepFocus(save, () => bar)}>{working === 'save' ? 'Saving…' : 'Save and check'}</button>
          {#if waitingCheck}
            <button type="button" class="btn ghost" onclick={() => cancelWaiting()}>Cancel</button>
          {:else}
            <button type="button" class="btn ghost" disabled={blocked} aria-label="Discard changes to this worker" onclick={discard}>Discard</button>
          {/if}
        </div>
      {:else if waitingCheck}
        <p class="small" role="status">Waiting for the worker check…</p>
        <button type="button" class="btn small ghost" onclick={() => cancelWaiting()}>Cancel</button>
      {:else}<button type="button" class="btn small ghost" onclick={() => focusAfterRemoval(() => outcome = null, () => el('resources-h'))}>Close</button>{/if}
    </div>
  {/if}
</div>

<style>
  .settings {
    display: flex;
    flex-direction: column;
    gap: var(--s-5);
    min-width: 0;
    container-type: inline-size;
  }
  .settings [hidden] {
    display: none;
  }
  section {
    display: flex;
    flex-direction: column;
    gap: var(--s-3);
    min-width: 0;
  }
  .settings > section,
  .settings > div:not(.tools-row, .save-bar) {
    padding-top: var(--s-4);
    border-top: 1px solid var(--line);
  }
  h4 {
    font-size: var(--fs-title);
  }
  h5 {
    margin: 0;
    font-size: var(--fs-sm);
    font-weight: 600;
  }
  .tools-row {
    display: flex;
    flex-wrap: wrap;
    align-items: end;
    gap: var(--s-3) var(--s-5);
  }
  .find {
    flex: 1 1 16rem;
    max-width: 28rem;
  }
  .count:empty {
    display: none;
  }
  .count {
    margin-top: calc(-1 * var(--s-3));
  }
  .facts,
  .fixed {
    display: grid;
    grid-template-columns: max-content minmax(0, 1fr);
    gap: var(--s-1) var(--s-4);
    margin: 0;
  }
  .facts dt {
    color: var(--text-2);
  }
  dd {
    margin: 0;
  }
  .fixed {
    grid-template-columns: minmax(0, 1fr) minmax(0, 2fr);
    padding-bottom: var(--s-3);
  }
  .fixed dt {
    font-family: var(--font-mono);
    font-size: var(--fs-xs);
  }
  .old {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s-2) var(--s-3);
  }
  .prepare {
    padding: var(--s-3);
    border: 1px solid var(--line-soft);
    border-radius: var(--r-tile);
  }
  .save-bar {
    position: sticky;
    bottom: 0;
    z-index: 2;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--s-2) var(--s-4);
    padding: var(--s-3);
    background: var(--surface-2);
    border: 1px solid var(--line-strong);
    border-radius: var(--r-tile);
  }
  .save-bar .bad {
    color: var(--bad);
  }
  .save-bar p[role] {
    flex-basis: 100%;
  }
  .save-bar p[role='status'] {
    flex: 1;
  }
  .settings:has(.save-bar) :global(:is(input, select, button, a, summary, [tabindex]):not(.save-bar *)) {
    scroll-margin-bottom: 9rem;
  }
</style>
