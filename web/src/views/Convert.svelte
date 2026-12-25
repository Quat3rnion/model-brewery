<script lang="ts">
  import { SvelteMap } from 'svelte/reactivity';
  import Advanced from '../components/Advanced.svelte';
  import { brewery } from '../lib/store.svelte';
  import { Submitter } from '../lib/submit.svelte';
  import { PlainAttempt } from '../lib/submission-key';
  import { CONVERT_SOURCE_KINDS, capability, hostName, isSafeSource } from '../lib/format';
  import { CONVERT_ENUMS, VERIFY_OUTPUT_KINDS, buildConvertJob, poolHosts, type ConvertForm, type ConvertStep } from '../lib/convert';
  import HostSelect from '../components/HostSelect.svelte';
  import ModelSelect from '../components/ModelSelect.svelte';
  import Submit from '../components/Submit.svelte';
  import SubmitStatus from '../components/SubmitStatus.svelte';
  import RecentJobs from '../components/RecentJobs.svelte';
  import ConversionRun from '../components/ConversionRun.svelte';
  import ComponentPicker from '../components/ComponentPicker.svelte';
  import { componentBlockers } from '../lib/components';
  import { profileStore } from '../lib/profiles.svelte';
  import { BASE_LABEL, shortRev } from '../lib/profiles';
  import { DEFAULT_PROFILE, REV_PREFIX } from '../lib/conversion';
  import GgufConvert from '../components/GgufConvert.svelte';
  import LayerRecipe from '../components/LayerRecipe.svelte';
  import { convertDraft, emptyForm, emptyRecipe } from '../lib/convert-draft.svelte';
  import { keyed } from '../lib/keyed.svelte';
  import { focusWhenRemoved } from '../lib/focus';
  import LoadError from '../components/LoadError.svelte';
  import Hy4Plan from '../components/Hy4Plan.svelte';
  import { conversions, ConversionStarter } from '../lib/conversions.svelte';
  import { buildConversion, conversionRunHref, isActiveConversion, STAGES } from '../lib/conversion';
  import { api, errorText } from '../lib/api';
  import { fieldError, visibleBlockers, type Blocker } from '../lib/blockers';
  import { hostWorkflowEligibility } from '../lib/eligibility';
  import { weightCapability } from '../lib/weight-access';
  import { validSha } from '../lib/ggufSource';
  import { hashParam, route } from '../lib/route.svelte';
  import type { EligibilityEntry, Host, JobSummary, Workflow } from '../lib/types';
  import Blockers from '../components/Blockers.svelte';
  import FieldError from '../components/FieldError.svelte';
  import WorkflowGate from '../components/WorkflowGate.svelte';
  import { tick, untrack } from 'svelte';

  const hosts = $derived(brewery.state?.hosts ?? []);
  const models = $derived(brewery.state?.models ?? []);
  const stateReady = $derived(!!brewery.state);
  const encoders = {
    ht_backend: 'HT uses 3-bit or 4-bit values to store weights.',
    i4r_backend: 'I4R uses 4-bit values after it applies a rotation to the weights.',
    q4cp_backend: 'Q4CP uses 4-bit values to look up weights in a codebook.',
  };
  const seedHint = `Enter a whole number from 0 to ${Number.MAX_SAFE_INTEGER.toLocaleString('en-US')}.`;

  let step = $state<ConvertStep>('inspect');
  const draft = convertDraft;
  const form = $derived(draft.form);
  let diagnostic = $state(emptyForm());

  const STEPS: { id: ConvertStep; label: string; text: string }[] = [
    { id: 'inspect', label: 'Inspect', text: 'Read the checkpoint and report what the converter would write. Writes nothing.' },
    { id: 'plan', label: 'Plan', text: 'Plan the conversion and check disk space on the host. Writes nothing.' },
    { id: 'convert', label: 'Convert', text: 'Write a new bundle to a fresh directory on the host. The source is not changed.' },
    { id: 'verify', label: 'Verify', text: 'Check a complete bundle against its original source. File verification only; it does not prove GPU use or quality.' },
  ];

  const built = $derived(buildConvertJob(step, diagnostic, models, hosts));
  const blockers = $derived.by(() => {
    const out = [...built.problems];
    if (step !== 'verify' && !diagnostic.profile) out.push('Choose a profile.');
    if (!(step === 'convert' && diagnostic.anyHost)) {
      const target = diagnostic.host || models.find((m) => m.id === diagnostic.source)?.host;
      if (target) {
        const c = capability(hosts.find((h) => h.id === target), step);
        if (!c.allowed && c.reason) out.push(c.reason);
      }
    }
    return out;
  });
  const eligible = $derived(poolHosts(hosts));

  // ---- Full workflow (default): one durable controller record ----
  const wfForm = $derived<ConvertForm>({ ...form, host: draft.host, anyHost: draft.anyHost });
  const wfBuilt = $derived(buildConversion(wfForm, models));
  const wfSource = $derived(models.find((m) => m.id === form.source));
  const MODES = [
    { id: 'hgn', title: 'Managed HGN', help: 'Run four steps to make and verify an HGN bundle.' },
    { id: 'gguf', title: 'GGUF', help: 'Make and verify a GGUF file on the source host.' },
    { id: 'recipe', title: 'Layer recipe', help: 'Set the encoding for each layer of a SafeTensors checkpoint.' },
    { id: 'strata', title: 'STRATA', help: 'Create a Balanced STRATA pack from an edited Qwen4 BF16 checkpoint. Verification does not check runtime quality.' },
  ] as const;
  type Mode = (typeof MODES)[number]['id'];
  const formatParam = $derived(hashParam(route.hash, 'format'));
  const mode = $derived(formatParam === 'gguf' || formatParam === 'recipe' || formatParam === 'strata' ? formatParam : 'hgn');
  function setMode(value: Mode) {
    if (value === mode) return;
    location.hash = value === 'hgn' ? '#/convert' : `#/convert?format=${value}`;
  }
  let hy4Source = $state('');
  let hy4Encode = $state(false);
  const recipeFormat = $derived(hashParam(route.hash, 'output') === 'gguf' ? 'gguf' : 'hgn');
  let diagnosticsOpen = $state(false);
  untrack(() => {
    const linked = hashParam(route.hash, 'model');
    if (linked && !hashParam(route.hash, 'step')) draft.link(linked, formatParam === 'gguf');
  });
  $effect(() => {
    const hash = route.hash;
    const source = hashParam(hash, 'model');
    const host = hashParam(hash, 'host');
    const profile = hashParam(hash, 'profile');
    const requestedStep = STAGES.find((value) => value === hashParam(hash, 'step'));
    // Resolve IDs against inventory before putting them in visible pickers.
    if ((source || host || profile || requestedStep) && stateReady) {
      untrack(() => {
        if (requestedStep && requestedStep !== 'runtime') {
          step = requestedStep;
          diagnosticsOpen = true;
        }
        const target = requestedStep ? diagnostic : form;
        const model = models.find((m) => m.id === source);
        if (model && !requestedStep && formatParam === 'gguf') {
          if (['hf', 'gguf', 'safetensors'].includes(model.kind)) draft.ggufSource = model.id;
        } else if (model && CONVERT_SOURCE_KINDS.has(model.kind)) target.source = model.id;
        if (host && hosts.some((h) => h.id === host)) {
          if (requestedStep) diagnostic.host = host;
          else draft.host = host;
        }
        if (profile === 'v2' || profile === 'ht43') target.profile = profile;
      });
    }
  });
  const recipeStarter = new ConversionStarter('convert.recipe');
  const recipeReadAttempts = new PlainAttempt();
  const recipeReads = new SvelteMap<string, JobSummary>();
  const recipeRestarts = new SvelteMap<string, Set<string>>();
  function selectRecipeSource(id: string) {
    if (id === draft.layerSource) return;
    draft.layerSource = id;
    draft.recipe = emptyRecipe();
  }
  const recipeSource = $derived(models.find((m) => m.id === draft.layerSource && isSafeSource(m.kind)));
  const recipeKey = $derived(recipeSource && JSON.stringify([
    recipeSource.id, recipeSource.kind, recipeSource.host, recipeSource.path, recipeSource.sha256, recipeSource.bundle_sha256,
  ]));
  $effect(() => {
    if (!stateReady) return;
    if (form.source && !wfSource) form.source = '';
    if (draft.layerSource && !recipeSource) draft.layerSource = '';
    if (draft.ggufSource && !models.some((m) => m.id === draft.ggufSource)) draft.ggufSource = '';
    if (diagnostic.source && !models.some((m) => m.id === diagnostic.source)) diagnostic.source = '';
  });
  $effect(() => {
    if (profileStore.pendingUse?.startsWith('gguf:') && mode !== 'gguf') setMode('gguf');
  });
  // Saved custom profiles (read-only GET). A revision is chosen as 'rev:<hex>'.
  $effect(() => { void profileStore.load(); });
  const savedProfiles = $derived(profileStore.saved.filter((p) => p.compatible));
  const chosenRev = $derived(form.profile.startsWith(REV_PREFIX) ? profileStore.saved.find((p) => p.revision === form.profile.slice(REV_PREFIX.length)) : undefined);
  $effect(() => {
    // "Use in Convert" from the Profiles page.
    const rev = profileStore.pendingUse;
    if (rev && !rev.startsWith('gguf:') && profileStore.saved.some((p) => p.revision === rev)) {
      form.profile = `${REV_PREFIX}${rev}`;
      profileStore.pendingUse = null;
    }
  });
  const hasRevision = $derived(form.profile.startsWith(REV_PREFIX));
  // The component workflow flag covers HF replacements, not GGUF assets.
  const hasComponents = $derived(wfSource?.kind === 'hf' && Object.values(form.extras).some(Boolean));
  const workflow = $derived<Workflow>(hasRevision ? 'custom_profile_conversion' : hasComponents ? 'component_conversion' : 'managed_conversion');
  const poolWorkflow = $derived<Workflow>(hasRevision ? 'pool_custom_profile_conversion' : hasComponents ? 'pool_component_conversion' : 'pool_conversion');
  const snapshot = $derived(brewery.state?.eligibility);
  const targetId = $derived((draft.anyHost ? '' : draft.host) || wfSource?.host);
  const hostChecks = $derived.by(() => {
    if (draft.anyHost && eligible.length) return eligible.map((host) => checkHost(host.id, poolWorkflow));
    return targetId ? [checkHost(targetId, draft.anyHost ? poolWorkflow : workflow)] : [];
  });
  function legacyHostCheck(host: Host): EligibilityEntry {
    const fix_anchor = `#/settings/infrastructure?host=${encodeURIComponent(host.id)}&section=policy`;
    const reasons = host.scheduling_paused ? [{ text: 'Resume job scheduling.', fix_anchor }] : [];
    for (const stage of [...STAGES.filter((stage) => stage !== 'runtime'), ...(hasRevision ? ['custom_profiles'] : []), ...(hasComponents ? ['convert_components'] : [])]) {
      const cap = capability(host, stage);
      if (!cap.allowed) reasons.push(host.capability_reasons?.[stage] ?? { text: cap.reason ?? `Enable the ${stage} step.`, fix_anchor });
    }
    return { eligible: !reasons.length, reasons };
  }
  function checkHost(id: string, kind: Workflow): Blocker[] {
    const host = hosts.find((h) => h.id === id);
    const display = hostName(hosts, id);
    if (!host) return [{ host: display, field: 'host', text: 'The controller did not report this host.', fixAnchor: '#/settings/infrastructure' }];
    const decision = hostWorkflowEligibility(snapshot, id, kind) ?? legacyHostCheck(host);
    const reasons = decision.reasons.map((reason) => ({ text: reason.text, fixAnchor: reason.fix_anchor }));
    if (decision.eligible && hasRevision) reasons.push(...componentBlockers(wfSource, form.extras, host).map((text) => ({
      text, fixAnchor: host.capability_reasons?.convert_components?.fix_anchor ?? `#/settings/infrastructure?host=${encodeURIComponent(id)}&section=policy`,
    })));
    return reasons.map((item) => ({
      ...item, host: display, field: 'host',
    }));
  }
  const sourceSha = $derived(validSha(wfSource?.sha256));
  const localBlockers = $derived.by((): Blocker[] => {
    const out = wfBuilt.problems.map((text): Blocker => ({
      text, field: !form.profile && text === 'Choose the output profile.' ? 'profile'
        : (!wfSource || wfSource.available === false) && (text === 'Select a source checkpoint.' || text === (wfSource?.reason ?? 'Select an available source checkpoint.')) ? 'source' : undefined,
    }));
    if (hasRevision && !chosenRev?.compatible) out.push({ text: 'Select a compatible saved profile.', field: 'profile' });
    const catalogSha = profileStore.catalog?.sourceSha256;
    if (chosenRev && sourceSha && catalogSha && sourceSha !== catalogSha) out.push({ text: 'This profile was made for a different source checkpoint.', field: 'profile' });
    if (hostChecks.length && hostChecks.every((reasons) => reasons.length)) out.push(...hostChecks.flat());
    return out;
  });
  const strataSource = $derived(models.find(m => m.id === draft.strataSource && m.kind === 'hf'));
  const strataBlock = $derived(!strataSource ? 'Choose an edited BF16 checkpoint.'
    : strataSource.available === false ? strataSource.reason || 'The checkpoint is unavailable.'
    : weightCapability(hosts.find(h => h.id === strataSource.host), 'strata_writer', strataSource.host).reason);
  const strataBody = $derived(strataSource && !strataBlock ? {
    format: 'strata' as const, host: strataSource.host, input_ids: [strataSource.id], options: { tier: 'balanced' },
  } : null);
  const candidate = $derived(mode === 'strata' ? strataBody : mode === 'hgn' && !localBlockers.length ? wfBuilt.body : null);
  const checkBody = $derived(conversions.status !== 'unavailable' && candidate ? JSON.stringify(candidate) : null);
  // Compare by value: polling an unchanged snapshot must not repeat the check.
  const checkState = $derived(checkBody ? JSON.stringify([hosts, snapshot,
    models.filter((model) => candidate?.input_ids.includes(model.id))]) : '');
  // The last answer for this request stays in use while the page checks it
  // again, so a refresh of the host or model snapshot does not turn off Start.
  // The controller checks each conversion again when it receives it.
  let checked = $state.raw<{ body: string; decision?: EligibilityEntry; error?: string }>();
  const checkKey = $derived(checkBody && JSON.stringify([checkBody, checkState]));
  let retryCheck = $state(0);
  keyed(() => `${retryCheck}\u0000${checkKey ?? ''}`, () => {
    const body = checkBody;
    if (checked?.body !== body) checked = undefined;
    if (!body) return;
    const abort = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const decision = await api.conversionEligibility(JSON.parse(body), abort.signal);
        if (!abort.signal.aborted) checked = { body, decision };
      } catch (error) {
        if (!abort.signal.aborted) checked = { body, error: errorText(error) };
      }
    }, 250);
    return () => { window.clearTimeout(timer); abort.abort(); };
  });
  const checking = $derived(checkBody !== null && checked?.body !== checkBody);
  const wfBlockers = $derived.by((): Blocker[] => {
    if (conversions.status === 'unavailable') return [{ text: 'This controller does not provide managed conversions. Use the individual steps below.' }];
    if (!checkBody || checking) return localBlockers;
    if (checked?.error) return [{ text: `Cannot check this conversion. ${checked.error}` }];
    return (checked?.decision?.reasons ?? []).map((r) => ({ text: r.text, fixAnchor: r.fix_anchor }));
  });
  const touched = $state<Record<string, boolean>>({});
  let attempted = $state(false);
  const visible = $derived(visibleBlockers(wfBlockers, touched, attempted || !!checkBody || (!!wfSource && !!form.profile)));
  const starter = new ConversionStarter('convert.managed');
  const strata = new ConversionStarter('convert.strata');
  let strataLink: HTMLAnchorElement | undefined = $state();
  function startStrata(event: MouseEvent) {
    if (mode !== 'strata' || !strataBody || checked?.body !== checkBody || !checked?.decision?.eligible) return;
    void strata.start(strataBody, event, () => strataLink);
  }
  let runLink: HTMLAnchorElement | undefined = $state();
  function startConversion(event: MouseEvent) {
    // Submit only on a click, never from an effect.
    attempted = true;
    if (!wfBuilt.body || checked?.body !== checkBody || !checked?.decision?.eligible) return;
    void starter.start(wfBuilt.body, event, () => runLink);
  }
  $effect(() => conversions.watch());
  const runs = $derived(conversions.list);
  const activeRuns = $derived(runs.filter(isActiveConversion));
  let showOlder = $state(false);
  const finishedRuns = $derived(runs.filter((c) => !isActiveConversion(c)));
  const linkedRun = $derived(hashParam(route.hash, 'run'));
  const visibleFinished = $derived(showOlder ? finishedRuns : finishedRuns.filter((c, i) => i < 5 || c.id === linkedRun));
  const hasLinkedRun = $derived(!!linkedRun && runs.some((c) => c.id === linkedRun));
  const endedCount = $derived(Math.max(conversions.endedTotal ?? 0, finishedRuns.length));
  // A link can name a run that is older than the list.
  let linkProblem = $state<{ text: string; retry: boolean } | null>(null);
  let linkAttempt = $state(0);
  keyed(() => linkedRun && conversions.loaded && conversions.status === 'ok' && !hasLinkedRun ? `${linkedRun}\u0000${linkAttempt}` : '', (key) => {
    linkProblem = null;
    if (!key) return;
    const id = linkedRun!;
    let current = true;
    conversions.find(id).then((found) => {
      if (current && !found) linkProblem = { text: `Conversion ${id} does not exist.`, retry: false };
    }, (e) => { if (current) linkProblem = { text: `Conversion ${id} could not be read: ${errorText(e)}`, retry: true }; });
    return () => { current = false; };
  });
  const lastRun = () => document.querySelector<HTMLElement>('#conversion-runs .runs > :last-child');
  const linkedVisit = $derived(route.capture());
  $effect(() => {
    const id = linkedRun;
    const visit = linkedVisit;
    if (id && hasLinkedRun) void tick().then(() => {
      if (!visit.canPresent()) return;
      const target = document.getElementById(`run-${id}`);
      target?.focus({ preventScroll: true });
      target?.scrollIntoView({ block: 'nearest' });
    });
  });
  const optsChangedWf = $derived(
    [
      ...(['ht_backend', 'i4r_backend', 'q4cp_backend'] as const).filter((k) => form[k]).map((k) => `${k.replace('_backend', '').toUpperCase()} ${form[k]}`),
      form.seed !== null ? `seed ${form.seed}` : '',
      form.threads !== null ? `${form.threads} threads` : '',
      form.ht_beam !== null ? `beam ${form.ht_beam}` : '',
      form.decode_backend ? `verify decode ${form.decode_backend}` : '',
    ].filter(Boolean),
  );

  const s = new Submitter(job => `convert.${job.kind}`);
  function submit(event: MouseEvent) {
    if (built.job && !blockers.length) s.submit(built.job, event);
  }
  const usesBackends = $derived(step === 'inspect' || step === 'plan' || step === 'convert');
  const usesPlanOpts = $derived(step === 'plan' || step === 'convert');
  const optsChanged = $derived(
    [
      ...(usesBackends ? (['ht_backend', 'i4r_backend', 'q4cp_backend'] as const).filter((k) => diagnostic[k]).map((k) => `${k.replace('_backend', '').toUpperCase()} ${diagnostic[k]}`) : []),
      ...(usesPlanOpts ? [diagnostic.seed !== null ? `seed ${diagnostic.seed}` : '', diagnostic.threads !== null ? `${diagnostic.threads} threads` : '', diagnostic.ht_beam !== null ? `beam ${diagnostic.ht_beam}` : ''] : []),
      step === 'verify' && diagnostic.decode_backend ? `decode ${diagnostic.decode_backend}` : '',
    ].filter(Boolean),
  );
</script>

{#snippet problem()}
  {#if linkProblem?.retry}<div class="more"><LoadError text={linkProblem.text} retry={() => { linkAttempt += 1; }} /></div>
  {:else if linkProblem}<p class="note warn small break" role="status" style="margin:12px 16px">{linkProblem.text}</p>{/if}
{/snippet}

<div class="stack">
  <div class="head">
    <h1 tabindex="-1">Convert</h1>
    <p class="muted small">Choose an output format for a source checkpoint.</p>
  </div>

  <section class="panel" aria-labelledby="wf-h">
    <header>
      <h2 id="wf-h" tabindex="-1">Convert a checkpoint</h2>
      <div class="segmented" role="radiogroup" aria-label="Conversion mode">
        {#each MODES as item (item.id)}
          <label class:on={mode === item.id}>
            <input type="radio" name="convert-format" checked={mode === item.id} onchange={() => setMode(item.id)} aria-describedby="convert-mode-help" />
            {item.title}
          </label>
        {/each}
      </div>
    </header>
    <p id="convert-mode-help" class="body small muted">{MODES.find((item) => item.id === mode)?.help}</p>
    {#if mode === 'strata'}
      <div class="body stack">
        <ModelSelect bind:value={draft.strataSource} kinds={['hf']} label="BF16 HF source" hint="The writer runs on the source host." />
        <Submit busy={strata.busy} disabled={checking || !checked?.decision?.eligible}
          blockers={strataBlock ? [strataBlock] : checking ? [] : wfBlockers.map(b => b.text)} onclick={startStrata}>Start STRATA conversion</Submit>
        {#if checking}<p class="hint" role="status">Checking this conversion.</p>{/if}
        {#if checked?.error}<button class="btn small" onclick={() => { checked = undefined; retryCheck++; }}>Check again</button>{/if}
        <div aria-live="polite" class="small">
          {#if strata.error}<p class="note bad" role="alert">{strata.error}</p>
          {:else if strata.last}
            <p>{strata.replayed ? 'Existing conversion' : 'Started conversion'} <a bind:this={strataLink} href={conversionRunHref(strata.last.id, 'strata')}>{strata.last.id}</a></p>
          {/if}
        </div>
      </div>
    {:else if mode === 'recipe'}
      <div class="body stack">
        <div class="grid-2">
          <ModelSelect bind:value={() => draft.layerSource, selectRecipeSource} kinds={['hf', 'safetensors']} label="Source checkpoint" hint="Choose a SafeTensors file or an indexed HF directory." id="recipe-source" />
          <div class="field">
            <label for="recipe-format">Recipe output</label>
            <select class="input" id="recipe-format" value={recipeFormat} onchange={(event) => {
              const output = event.currentTarget.value;
              location.hash = output === 'gguf' ? '#/convert?format=recipe&output=gguf' : '#/convert?format=recipe';
            }}>
              <option value="hgn">Structural HGN archive</option>
              <option value="gguf">GGUF file</option>
            </select>
          </div>
        </div>
        {#if recipeSource}
          {#key recipeKey}
            <LayerRecipe source={recipeSource} format={recipeFormat} starter={recipeStarter}
              readAttempts={recipeReadAttempts} acceptedReads={recipeReads} restarts={recipeRestarts} bind:draft={draft.recipe} />
          {/key}
        {:else}
          <p class="hint">Select a source to see if it supports a layer recipe.</p>
        {/if}
      </div>
    {:else if mode === 'gguf'}
    <WorkflowGate workflow="gguf_output">
    <div class="body">
      {#if profileStore.gguf}<GgufConvert catalog={profileStore.gguf} bind:source={draft.ggufSource} bind:draft={draft.gguf} />
      {:else if profileStore.ggufStatus === 'unavailable'}<p class="note warn">This controller does not offer GGUF output.</p>
      {:else if profileStore.ggufStatus === 'loading' || profileStore.ggufStatus === 'idle'}<p class="muted">Loading GGUF types…</p>
      {:else}<LoadError text="The GGUF catalog could not be loaded: {profileStore.ggufError}" retry={() => profileStore.load(true)} />{/if}
      {#if profileStore.gguf && profileStore.ggufSavedError}<LoadError text="Saved GGUF profiles could not be loaded: {profileStore.ggufSavedError}" retry={() => profileStore.load(true)} />{/if}
    </div>
    </WorkflowGate>
    {:else}
    <p class="body small">HGN requires a supported architecture. To read tensors without converting, use <a href="#/library">Inspect weights in Library</a>. If HGN is unavailable for Qwen4 MoE, <a href="#/convert?format=gguf{wfSource?.kind === 'hf' ? `&model=${encodeURIComponent(wfSource.id)}` : ''}">Try GGUF</a>.</p>
    {#if wfSource && hashParam(route.hash, 'indexer') && snapshot?.global.managed_conversion?.eligible === false}
      <div class="body">
        <ComponentPicker source={wfSource} idPrefix="wf-comp" linkedIndexer={hashParam(route.hash, 'indexer')} />
      </div>
    {/if}
    <WorkflowGate workflow="managed_conversion">
    <div class="body stack">
      <div class="grid-2">
        <ModelSelect bind:value={draft.form.source} kinds={CONVERT_SOURCE_KINDS} label="Source checkpoint" hint="Hugging Face BF16 directory, GGUF or HGN." id="wf-source" error={fieldError(visible, 'source')} onblur={() => (touched.source = true)} />
        <div class="field">
          <label for="wf-profile">Output profile</label>
          <select id="wf-profile" class="input" bind:value={draft.form.profile} onblur={() => (touched.profile = true)}
            aria-invalid={!!fieldError(visible, 'profile')} aria-describedby={fieldError(visible, 'profile') ? 'wf-profile-error wf-profile-hint' : 'wf-profile-hint'} aria-required="true">
            <option value="" disabled>Choose a profile</option>
            <option value={DEFAULT_PROFILE}>Converter default profile</option>
            <optgroup label="Built-in">
              {#each CONVERT_ENUMS.profile as p (p)}<option value={p}>{p === 'v2' ? 'HGN v2' : p === 'ht43' ? 'HT43' : p}</option>{/each}
            </optgroup>
            {#if savedProfiles.length}
              <optgroup label="Saved custom profiles">
                {#each savedProfiles as p (p.revision)}<option value="{REV_PREFIX}{p.revision}">{p.name} · {shortRev(p.revision)} (from {BASE_LABEL[p.base]})</option>{/each}
              </optgroup>
            {/if}
          </select>
          <FieldError id="wf-profile-error" error={fieldError(visible, 'profile')} />
          <span class="hint" id="wf-profile-hint">
            {#if chosenRev}Custom revision <span class="mono" title={chosenRev.revision}>{shortRev(chosenRev.revision)}</span>: {Object.keys(chosenRev.overrides).length} tensors changed from {BASE_LABEL[chosenRev.base]}.{:else}Select the encoding for the HGN bundle. <abbr title="HGN profile with 4-bit and 3-bit HT tensor types">HT43</abbr> is a built-in profile.{/if}
            {#if wfSource && !sourceSha}<span>Source checkpoint unverified.</span>{/if}
            <a href="#/profiles">{savedProfiles.length ? 'Edit profiles' : 'Create a custom profile'}</a>
          </span>
        </div>
      </div>
      <div class="grid-2">
        <div class="field">
          {#if draft.anyHost}
            <span class="flabel">Run on</span>
            <p class="hint">
              The controller assigns the conversion to an idle pool worker and keeps all four stages on it.
              {eligible.length ? `Pool: ${eligible.map((h) => h.name ?? h.id).join(', ')}.` : 'No pool is configured, so it runs on the source host.'}
            </p>
          {:else}
            <HostSelect bind:value={draft.host} {workflow} fallbackEligibility={legacyHostCheck} label="Run on" optional optionalLabel="Host of the source" id="wf-host" error={fieldError(visible, 'host')} onblur={() => (touched.host = true)} />
          {/if}
          <label class="inline"><input type="checkbox" bind:checked={draft.anyHost} /> Any eligible pool worker</label>
        </div>
      </div>

      {#if profileStore.status === 'error'}<LoadError text="Saved custom profiles could not be loaded: {profileStore.error}" retry={() => profileStore.load(true)} />{/if}
      {#if wfSource}<ComponentPicker bind:value={draft.form.extras} source={wfSource} idPrefix="wf-comp" linkedIndexer={hashParam(route.hash, 'indexer')} />{/if}
      <Advanced changed={optsChangedWf}>
        <div class="grid-3">
          {#each ['ht_backend', 'i4r_backend', 'q4cp_backend'] as const as key (key)}
            <div class="field">
              <label for="wf-{key}">{key.replace('_backend', '').toUpperCase()} encoder backend</label>
              <select id="wf-{key}" class="input" bind:value={draft.form[key]} aria-describedby="wf-{key}-hint">
                <option value="">Converter default</option>
                {#each CONVERT_ENUMS.backend as b (b)}<option value={b}>{b}</option>{/each}
              </select>
              <span class="hint" id="wf-{key}-hint">{encoders[key]}</span>
            </div>
          {/each}
          <div class="field">
            <label for="wf-seed">Seed <span class="muted">(optional)</span></label>
            <input id="wf-seed" class="input num" type="number" min="0" max={Number.MAX_SAFE_INTEGER} step="1" bind:value={draft.form.seed} inputmode="numeric" aria-describedby="wf-seed-hint" />
            <span class="hint" id="wf-seed-hint">{seedHint}</span>
          </div>
          <div class="field">
            <label for="wf-threads">Threads <span class="muted">(optional)</span></label>
            <input id="wf-threads" class="input num" type="number" min="1" max="64" step="1" bind:value={draft.form.threads} inputmode="numeric" />
            <span class="hint">1 to 64.</span>
          </div>
          <div class="field">
            <label for="wf-beam">HT beam <span class="muted">(optional)</span></label>
            <input id="wf-beam" class="input num" type="number" min="1" max="256" step="1" bind:value={draft.form.ht_beam} inputmode="numeric" />
            <span class="hint">1 to 256.</span>
          </div>
          <div class="field">
            <label for="wf-dec">Verify decode backend</label>
            <select id="wf-dec" class="input" bind:value={draft.form.decode_backend}>
              <option value="">Converter default</option>
              {#each CONVERT_ENUMS.backend as b (b)}<option value={b}>{b}</option>{/each}
            </select>
          </div>
        </div>
        <p class="xs muted">The receipt records the backends that actually ran. A requested backend is not evidence of GPU use.</p>
      </Advanced>

      <Blockers blockers={visible} />
      <div class="row">
        <button type="button" class="btn primary" disabled={!checked?.decision?.eligible || !checkBody || checking || !!wfBlockers.length || starter.busy} onclick={startConversion}>Start conversion</button>
        {#if checking && conversions.status !== 'unavailable'}<span class="hint" role="status">Checking this conversion.</span>{/if}
        {#if checkBody && checked?.body === checkBody && checked.error}
          <button type="button" class="btn small" onclick={() => { checked = undefined; retryCheck++; }}>Check again</button>
        {/if}
      </div>
      <div aria-live="polite" class="xs">
        {#if starter.error}<p class="note bad" role="alert">{starter.error}</p>
        {:else if starter.last}
          <p class="muted">{starter.matched ? 'This request is already queued as job' : starter.replayed ? 'This request was already queued as job' : 'Started conversion'} <a bind:this={runLink} href={conversionRunHref(starter.last.id)}>{starter.last.id}</a>. {starter.replayed ? 'No second conversion was started.' : 'The run continues if you leave this page.'}</p>
        {/if}
        {#if starter.repeat}<button type="button" class="btn small" disabled={starter.busy} onclick={starter.repeat}>Queue another</button>{/if}
      </div>
    </div>
    </WorkflowGate>
    {/if}
  </section>

  <section class="panel" id="conversion-runs" aria-labelledby="runs-h">
    <header><h2 id="runs-h">Conversions <span class="muted num small">({(activeRuns.length + endedCount).toLocaleString()})</span></h2></header>
    {#if !conversions.loaded}
      <p class="empty">Loading…</p>
    {:else if conversions.status === 'unavailable'}
      <p class="empty">This controller does not provide the conversion workflow.</p>
    {:else if conversions.status === 'error' && runs.length === 0}
      <p class="note bad" role="alert" style="margin:12px 16px">Conversions could not be loaded: {conversions.error}</p>
    {:else if runs.length === 0}
      {#if linkProblem}{@render problem()}{:else}<p class="empty">No conversions yet.</p>{/if}
    {:else}
      {@render problem()}
      {#if conversions.status === 'error'}<p class="xs muted" style="margin:8px 16px 0">Showing the last loaded list ({conversions.error}).</p>{/if}
      <div class="runs">
        {#each activeRuns as c (c.id)}<div id="run-{c.id}" tabindex="-1"><ConversionRun {c} /></div>{/each}
        {#each visibleFinished as c (c.id)}<div id="run-{c.id}" tabindex="-1"><ConversionRun {c} /></div>{/each}
      </div>
      {#if finishedRuns.length > 5}
        <div class="more"><button type="button" class="btn small ghost" aria-expanded={showOlder} onclick={() => (showOlder = !showOlder)}>{showOlder ? 'Show fewer' : `Show ${(endedCount - 5).toLocaleString()} older`}</button>
          {#if showOlder && conversions.hasOlder && !conversions.olderError}
            <button type="button" class="btn small" aria-disabled={conversions.olderBusy} aria-busy={conversions.olderBusy}
              onclick={() => conversions.more()} {@attach focusWhenRemoved(lastRun)}>{conversions.olderBusy ? 'Reading older conversions…' : 'Read older conversions'}</button>
            <span class="xs muted">{finishedRuns.length.toLocaleString()} of {endedCount.toLocaleString()} ended conversions shown.</span>
          {/if}
        </div>
      {/if}
      {#if conversions.olderError}<div class="more"><LoadError text="Older conversions could not be read: {conversions.olderError}" retry={conversions.more} /></div>{/if}
    {/if}
  </section>

  <details class="disclosure manual" bind:open={diagnosticsOpen}>
    <summary><span class="t">Individual steps (diagnostics)</span><span class="s xs">Run inspect, plan, convert or verify as a single job</span></summary>
    <div class="stack manual-body">

  <div class="steps" role="tablist" aria-label="Converter step">
    {#each STEPS as st, i (st.id)}
      <button
        type="button"
        role="tab"
        id="tab-{st.id}"
        aria-selected={step === st.id}
        aria-controls="conv-panel"
        tabindex={step === st.id ? 0 : -1}
        class="step"
        onclick={() => (step = st.id)}
        onkeydown={(e) => {
          if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
          const next = STEPS[(i + (e.key === 'ArrowRight' ? 1 : STEPS.length - 1)) % STEPS.length];
          step = next.id;
          document.getElementById(`tab-${next.id}`)?.focus();
        }}
      >
        <span class="n num" aria-hidden="true">{i + 1}</span>{st.label}
      </button>
    {/each}
  </div>

  <div class="panel" id="conv-panel" role="tabpanel" aria-labelledby="tab-{step}" tabindex="-1">
    <div class="body stack">
      <p class="small">{STEPS.find((x) => x.id === step)?.text}</p>

      <div class="grid-2">
        <ModelSelect id="cv-source" bind:value={diagnostic.source} kinds={CONVERT_SOURCE_KINDS} label="Source checkpoint" hint="Select a source for this diagnostic job." />
        {#if step === 'verify'}
          <ModelSelect bind:value={diagnostic.bundle} kinds={VERIFY_OUTPUT_KINDS} label="Bundle to verify" hint="Choose the HGN bundle." exclude={diagnostic.source ? [diagnostic.source] : []} />
        {:else}
          <div class="field">
            {#if step === 'convert' && diagnostic.anyHost}
              <span class="flabel">Run on</span>
              <p class="hint">
                The controller assigns this job to an idle pool worker when it starts, and never moves it. Each job converts one complete checkpoint on one host; queue more jobs to use more workers.
                {eligible.length ? `Pool: ${eligible.map((h) => h.name ?? h.id).join(', ')}.` : 'No pool is configured, so the job runs on the source host.'}
              </p>
            {:else}
              <HostSelect bind:value={diagnostic.host} kind={step} label="Run on" optional optionalLabel="Host of the source" />
            {/if}
            {#if step === 'convert'}
              <label class="inline"><input type="checkbox" bind:checked={diagnostic.anyHost} /> Any eligible pool worker</label>
            {/if}
          </div>
        {/if}
      </div>
      {#if step === 'verify'}
        <div class="grid-2">
          <HostSelect bind:value={diagnostic.host} kind="verify" label="Run on" optional optionalLabel="Host of the source" />
        </div>
      {/if}

      {#if usesBackends}
        <div class="grid-2">
          <div class="field">
            <label for="cv-profile">Output profile</label>
            <select id="cv-profile" class="input" bind:value={diagnostic.profile} aria-describedby="cv-profile-hint" aria-required="true">
              <option value="" disabled>Choose a profile</option>
              {#each CONVERT_ENUMS.profile as p (p)}<option value={p}>{p === 'v2' ? 'HGN v2' : p === 'ht43' ? 'HT43' : p}</option>{/each}
            </select>
            <span class="hint" id="cv-profile-hint">Select the encoding for the HGN bundle.</span>
          </div>
        </div>
      {/if}

      {#each models.filter((m) => m.id === diagnostic.source) as source (source.id)}
        <ComponentPicker bind:value={diagnostic.extras} {source} idPrefix="cv-comp" />
      {/each}

      {#if usesBackends || usesPlanOpts || step === 'verify'}
        <Advanced changed={optsChanged}>
          <div class="grid-3">
            {#if usesBackends}
              {#each ['ht_backend', 'i4r_backend', 'q4cp_backend'] as const as key (key)}
                <div class="field">
                  <label for="cv-{key}">{key.replace('_backend', '').toUpperCase()} encoder backend</label>
                  <select id="cv-{key}" class="input" bind:value={diagnostic[key]} aria-describedby="cv-{key}-hint">
                    <option value="">Converter default</option>
                    {#each CONVERT_ENUMS.backend as b (b)}<option value={b}>{b}</option>{/each}
                  </select>
                  <span class="hint" id="cv-{key}-hint">{encoders[key]}</span>
                </div>
              {/each}
            {/if}
            {#if usesPlanOpts}
              <div class="field">
                <label for="cv-seed">Seed <span class="muted">(optional)</span></label>
                <input id="cv-seed" class="input num" type="number" min="0" max={Number.MAX_SAFE_INTEGER} step="1" bind:value={diagnostic.seed} inputmode="numeric" aria-describedby="cv-seed-hint" />
                <span class="hint" id="cv-seed-hint">{seedHint}</span>
              </div>
              <div class="field">
                <label for="cv-threads">Threads <span class="muted">(optional)</span></label>
                <input id="cv-threads" class="input num" type="number" min="1" max="64" step="1" bind:value={diagnostic.threads} inputmode="numeric" />
                <span class="hint">1 to 64.</span>
              </div>
              <div class="field">
                <label for="cv-beam">HT beam <span class="muted">(optional)</span></label>
                <input id="cv-beam" class="input num" type="number" min="1" max="256" step="1" bind:value={diagnostic.ht_beam} inputmode="numeric" />
                <span class="hint">1 to 256.</span>
              </div>
            {/if}
            {#if step === 'verify'}
              <div class="field">
                <label for="cv-dec">Decode backend</label>
                <select id="cv-dec" class="input" bind:value={diagnostic.decode_backend}>
                  <option value="">Converter default</option>
                  {#each CONVERT_ENUMS.backend as b (b)}<option value={b}>{b}</option>{/each}
                </select>
              </div>
            {/if}
          </div>
          <p class="xs muted">The receipt records the backends that actually ran. A requested backend is not evidence of GPU use.</p>
        </Advanced>
      {/if}

      <Submit {blockers} busy={s.busy} onclick={submit}>Queue {STEPS.find((x) => x.id === step)?.label.toLowerCase()}</Submit>
      <SubmitStatus {s} />
    </div>
  </div>
      <Hy4Plan bind:sourceId={hy4Source} bind:encode={hy4Encode} />
    </div>
  </details>

  <RecentJobs kinds={['inspect', 'plan', 'convert', 'verify']} title="Recent converter jobs" limit={8} />
</div>

<style>
  .head {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  /* The four steps wrap on narrow screens instead of scrolling sideways. */
  .steps {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }
  .step {
    flex: 1 1 auto;
    justify-content: center;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-height: 40px;
    padding: 0 var(--s-4);
    background: transparent;
    border: 1px solid var(--line);
    border-radius: var(--r-md);
    color: var(--text-2);
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
  }
  .step:hover {
    color: var(--text);
  }
  .step[aria-selected='true'] {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--text);
  }
  .n {
    display: inline-grid;
    place-items: center;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    border: 1px solid currentColor;
    font-size: var(--fs-xs);
  }
  .manual > summary .t {
    font-weight: 500;
    font-size: var(--fs-sm);
  }
  .manual > summary .s {
    color: var(--text-2);
  }
  .manual-body {
    padding: var(--s-2) 0 var(--s-3);
  }
  .more {
    padding: var(--s-2) var(--s-4) var(--s-3);
  }
  .flabel {
    font-size: var(--fs-sm);
    font-weight: 500;
    color: var(--text-2);
  }
  .inline {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-height: 36px;
    font-size: var(--fs-sm);
    cursor: pointer;
  }
</style>
