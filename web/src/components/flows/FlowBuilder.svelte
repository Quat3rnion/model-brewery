<script lang="ts">
  import { onMount } from 'svelte';
  import { hereticMemoryWarning } from '../../lib/abliteration';
  import { api, errorText, type DirectionSummary } from '../../lib/api';
  import { fieldError, visibleBlockers } from '../../lib/blockers';
  import type { EvaluationSetSummary, Flow, HfTokenStatus, HfTokenVaultStatus } from '../../lib/contract.gen';
  import { entryLabel } from '../../lib/format';
  import {
    ABLITERATION_METHODS,
    DEFAULT_FLOW_INPUT,
    FLOW_TEMPLATES,
    ROTATION_WINDOWS,
    buildTemplateFlow,
    flowBlockers,
    type AbliterationMethod,
    type FlowTemplateId,
    type FlowTemplateInput,
  } from '../../lib/flows';
  import { brewery } from '../../lib/store.svelte';
  import { Submission } from '../../lib/submit.svelte';
  import Blockers from '../Blockers.svelte';
  import FieldError from '../FieldError.svelte';
  import Submit from '../Submit.svelte';

  let {
    hfTokenStatus,
    workerHfTokens = null,
    onCreated,
    onRefreshToken,
  }: {
    hfTokenStatus: HfTokenVaultStatus | null;
    workerHfTokens?: HfTokenStatus[] | null;
    onCreated: (flow: Flow) => void;
    onRefreshToken: () => void;
  } = $props();

  const uid = $props.id();
  const submission = new Submission();
  let input = $state<FlowTemplateInput>({ ...DEFAULT_FLOW_INPUT });
  let touched = $state<Record<string, boolean>>({});
  let attempted = $state(false);
  let evalSets = $state<EvaluationSetSummary[]>([]);
  let directions = $state<DirectionSummary[]>([]);
  let evalError = $state('');

  const models = $derived(brewery.state?.models ?? []);
  const hosts = $derived(brewery.state?.hosts ?? []);
  const hfTokenConfigured = $derived(hfTokenStatus ? hfTokenStatus.configured : null);
  const sourceModel = $derived(models.find((m) => m.id === input.sourceModelId) ?? null);
  const sourceModelHost = $derived(sourceModel?.host ?? '');
  const hereticMemWarn = $derived(hereticMemoryWarning(sourceModel?.bytes));
  const targetHosts = $derived.by(() => {
    if (input.template === 'quantize_publish') {
      return [input.stockHost.trim() || sourceModelHost].filter(Boolean);
    }
    if (input.template === 'stock_ablit_publish') {
      return [
        input.stockHost.trim() || sourceModelHost,
        input.ablitHost.trim() || sourceModelHost,
      ].filter(Boolean);
    }
    return [];
  });
  const activeTemplate = $derived(FLOW_TEMPLATES.find((t) => t.id === input.template) ?? FLOW_TEMPLATES[0]);
  const activeMethod = $derived(ABLITERATION_METHODS.find((m) => m.id === input.abliterationMethod) ?? ABLITERATION_METHODS[0]);
  const v2Directions = $derived(directions.filter((d) => d.version === 2));
  const allBlockers = $derived(flowBlockers(input, hfTokenConfigured, workerHfTokens, targetHosts));
  const shownBlockers = $derived(visibleBlockers(allBlockers, touched, attempted));
  const err = (field: string) => fieldError(shownBlockers, field);
  const touch = (field: string) => { touched[field] = true; };

  onMount(async () => {
    try {
      const res = await api.evaluationSets();
      evalSets = Array.isArray(res?.sets) ? res.sets : [];
    } catch (e) {
      evalError = errorText(e);
    }
    try {
      const res = await api.listDirections();
      directions = Array.isArray(res?.directions) ? res.directions : [];
    } catch { /* optional */ }
  });

  function setTemplate(id: FlowTemplateId) {
    input.template = id;
    touched = {};
    attempted = false;
  }

  function setMethod(method: AbliterationMethod) {
    input.abliterationMethod = method;
    touched = {};
    attempted = false;
  }

  async function launch(event: MouseEvent) {
    attempted = true;
    if (allBlockers.length > 0 || submission.busy) return;
    let body;
    try {
      body = buildTemplateFlow($state.snapshot(input));
    } catch (e) {
      submission.error = errorText(e);
      return;
    }
    const created = await submission.send(
      'flows.create',
      body,
      (payload, key) => api.createFlow(payload, key),
      event,
    );
    if (created) {
      onCreated(created);
    }
  }
</script>

<section class="panel" aria-labelledby="{uid}-heading">
  <header>
    <h2 id="{uid}-heading">New flow</h2>
    <div class="row">
      {#if hfTokenStatus?.configured}
        <span class="xs muted">
          Publishing vault ready{#if hfTokenStatus.hint}{' '}<code>{hfTokenStatus.hint}</code>{/if}
        </span>
      {:else if workerHfTokens?.some((w) => w.configured)}
        <span class="xs muted">Worker HF token ready</span>
      {:else}
        <a class="xs" href="#/settings">Open Settings</a>
      {/if}
      <button type="button" class="btn small ghost" onclick={onRefreshToken}>Refresh vault status</button>
    </div>
  </header>
  <div class="body stack">
    <fieldset class="plain-fs">
      <legend class="small muted">Template</legend>
      <div class="segmented" role="radiogroup" aria-label="Flow template">
        {#each FLOW_TEMPLATES as tpl (tpl.id)}
          <label class:on={input.template === tpl.id}>
            <input
              type="radio"
              name="{uid}-template"
              value={tpl.id}
              checked={input.template === tpl.id}
              onchange={() => setTemplate(tpl.id)}
            />
            {tpl.label}
          </label>
        {/each}
      </div>
      <p class="xs muted tpl-desc">{activeTemplate.description}</p>
    </fieldset>

    <div class="grid-2">
      <div class="field">
        <label for="{uid}-name">Flow name <span class="muted">(optional)</span></label>
        <input
          id="{uid}-name"
          class="input"
          bind:value={input.name}
          placeholder="e.g. model-q8-release"
          autocomplete="off"
        />
      </div>
      {#if input.template !== 'custom'}
        <div class="field">
          <label for="{uid}-source">Source model</label>
          <select
            id="{uid}-source"
            class="input"
            bind:value={input.sourceModelId}
            onblur={() => touch('sourceModelId')}
            aria-invalid={err('sourceModelId') ? 'true' : undefined}
            aria-describedby={err('sourceModelId') ? `${uid}-source-err` : `${uid}-source-hint`}
          >
            <option value="">Select a Library model…</option>
            {#each models as m (m.id)}
              <option value={m.id}>{entryLabel(m, brewery.jobs)} ({m.kind} · {m.host})</option>
            {/each}
          </select>
          <FieldError id="{uid}-source-err" error={err('sourceModelId')} />
          {#if !err('sourceModelId')}<span class="hint" id="{uid}-source-hint">Pinned Library entry used as the root input.</span>{/if}
        </div>
      {/if}
    </div>

    {#if input.template === 'custom'}
      <div class="field">
        <label for="{uid}-custom">Steps JSON</label>
        <textarea
          id="{uid}-custom"
          class="input mono custom-json"
          bind:value={input.customStepsJson}
          spellcheck="false"
          onblur={() => touch('customStepsJson')}
          aria-invalid={err('customStepsJson') ? 'true' : undefined}
          aria-describedby={err('customStepsJson') ? `${uid}-custom-err` : `${uid}-custom-hint`}
        ></textarea>
        <FieldError id="{uid}-custom-err" error={err('customStepsJson')} />
        {#if !err('customStepsJson')}<span class="hint" id="{uid}-custom-hint">Array of 1 to 16 FlowStep definitions with unique step_id, kind, depends_on, and config.</span>{/if}
      </div>
    {:else}
      <div class="grid-3">
        <div class="field">
          <label for="{uid}-stock-preset">Stock GGUF preset</label>
          <input id="{uid}-stock-preset" class="input mono" bind:value={input.stockPreset} autocomplete="off" spellcheck="false" />
        </div>
        <div class="field">
          <label for="{uid}-stock-host">Stock worker <span class="muted">(optional)</span></label>
          <select id="{uid}-stock-host" class="input" bind:value={input.stockHost}>
            <option value="">Source host default</option>
            {#each hosts as h (h.id)}
              <option value={h.id}>{h.name ?? h.id}</option>
            {/each}
          </select>
        </div>
        <div class="field">
          <label for="{uid}-stock-repo">Stock Hugging Face repo</label>
          <input
            id="{uid}-stock-repo"
            class="input mono"
            bind:value={input.stockRepoId}
            placeholder="owner/model-q8"
            autocomplete="off"
            spellcheck="false"
            onblur={() => touch('stockRepoId')}
            aria-invalid={err('stockRepoId') ? 'true' : undefined}
            aria-describedby={err('stockRepoId') ? `${uid}-stock-repo-err` : undefined}
          />
          <FieldError id="{uid}-stock-repo-err" error={err('stockRepoId')} />
        </div>
      </div>

      {#if input.template === 'stock_ablit_publish'}
        <div class="grid-3">
          <div class="field">
            <label for="{uid}-ablit-method">Abliteration method</label>
            <select
              id="{uid}-ablit-method"
              class="input"
              value={input.abliterationMethod}
              onchange={(e) => setMethod(e.currentTarget.value as AbliterationMethod)}
              aria-describedby="{uid}-ablit-method-hint"
            >
              {#each ABLITERATION_METHODS as m (m.id)}
                <option value={m.id}>{m.label}</option>
              {/each}
            </select>
            <span class="hint" id="{uid}-ablit-method-hint">{activeMethod.hint}</span>
          </div>
          <div class="field">
            <label for="{uid}-ablit-preset">Abliterated GGUF preset</label>
            <input id="{uid}-ablit-preset" class="input mono" bind:value={input.ablitPreset} autocomplete="off" spellcheck="false" />
          </div>
          <div class="field">
            <label for="{uid}-ablit-repo">Abliterated Hugging Face repo</label>
            <input
              id="{uid}-ablit-repo"
              class="input mono"
              bind:value={input.ablitRepoId}
              placeholder="owner/model-ablit-q8"
              autocomplete="off"
              spellcheck="false"
              onblur={() => touch('ablitRepoId')}
              aria-invalid={err('ablitRepoId') ? 'true' : undefined}
              aria-describedby={err('ablitRepoId') ? `${uid}-ablit-repo-err` : undefined}
            />
            <FieldError id="{uid}-ablit-repo-err" error={err('ablitRepoId')} />
          </div>
        </div>

        {#if input.abliterationMethod === 'rotation_search'}
          <div class="grid-2">
            <div class="field">
              <label for="{uid}-eval-set">Evaluation set</label>
              <input
                id="{uid}-eval-set"
                class="input mono"
                list="{uid}-eval-sets"
                bind:value={input.evaluationSet}
                autocomplete="off"
                spellcheck="false"
                onblur={() => touch('evaluationSet')}
                aria-invalid={err('evaluationSet') ? 'true' : undefined}
                aria-describedby={err('evaluationSet') ? `${uid}-eval-set-err` : `${uid}-eval-set-hint`}
              />
              <datalist id="{uid}-eval-sets">
                {#each evalSets as s (s.name)}
                  <option value={s.name}></option>
                {/each}
              </datalist>
              <FieldError id="{uid}-eval-set-err" error={err('evaluationSet')} />
              {#if !err('evaluationSet')}
                <span class="hint" id="{uid}-eval-set-hint">
                  {#if evalError}Could not list evaluation sets; enter the registered set name.
                  {:else}Registered set name for Rogue rotation search.{/if}
                </span>
              {/if}
            </div>
          </div>

          <details class="disclosure">
            <summary class="small">Rogue rotation search tuning and export options</summary>
            <div class="body-inner stack">
              <div class="grid-3">
                <div class="field">
                  <label for="{uid}-rounds">Rounds <span class="muted">(optional)</span></label>
                  <input
                    id="{uid}-rounds"
                    class="input num"
                    inputmode="numeric"
                    bind:value={input.rounds}
                    onblur={() => touch('rounds')}
                    aria-invalid={err('rounds') ? 'true' : undefined}
                    aria-describedby={err('rounds') ? `${uid}-rounds-err` : undefined}
                  />
                  <FieldError id="{uid}-rounds-err" error={err('rounds')} />
                </div>
                <div class="field">
                  <label for="{uid}-rows">Rows per side <span class="muted">(optional)</span></label>
                  <input
                    id="{uid}-rows"
                    class="input num"
                    inputmode="numeric"
                    bind:value={input.rowsPerSide}
                    onblur={() => touch('rowsPerSide')}
                    aria-invalid={err('rowsPerSide') ? 'true' : undefined}
                    aria-describedby={err('rowsPerSide') ? `${uid}-rows-err` : undefined}
                  />
                  <FieldError id="{uid}-rows-err" error={err('rowsPerSide')} />
                </div>
                <div class="field">
                  <label for="{uid}-kfrac">k_frac <span class="muted">(optional)</span></label>
                  <input
                    id="{uid}-kfrac"
                    class="input num"
                    inputmode="decimal"
                    bind:value={input.kFrac}
                    onblur={() => touch('kFrac')}
                    aria-invalid={err('kFrac') ? 'true' : undefined}
                    aria-describedby={err('kFrac') ? `${uid}-kfrac-err` : undefined}
                  />
                  <FieldError id="{uid}-kfrac-err" error={err('kFrac')} />
                </div>
                <div class="field">
                  <label for="{uid}-guard">guard_ratio <span class="muted">(optional)</span></label>
                  <input
                    id="{uid}-guard"
                    class="input num"
                    inputmode="decimal"
                    bind:value={input.guardRatio}
                    onblur={() => touch('guardRatio')}
                    aria-invalid={err('guardRatio') ? 'true' : undefined}
                    aria-describedby={err('guardRatio') ? `${uid}-guard-err` : undefined}
                  />
                  <FieldError id="{uid}-guard-err" error={err('guardRatio')} />
                </div>
                <div class="field">
                  <label for="{uid}-window">Window <span class="muted">(optional)</span></label>
                  <select id="{uid}-window" class="input" bind:value={input.window}>
                    <option value="">Default</option>
                    {#each ROTATION_WINDOWS as w (w)}
                      <option value={w}>{w}</option>
                    {/each}
                  </select>
                </div>
                <div class="field">
                  <label for="{uid}-drift">max_drift <span class="muted">(optional)</span></label>
                  <input
                    id="{uid}-drift"
                    class="input num"
                    inputmode="decimal"
                    bind:value={input.maxDrift}
                    onblur={() => touch('maxDrift')}
                    aria-invalid={err('maxDrift') ? 'true' : undefined}
                    aria-describedby={err('maxDrift') ? `${uid}-drift-err` : undefined}
                  />
                  <FieldError id="{uid}-drift-err" error={err('maxDrift')} />
                </div>
                <div class="field">
                  <label for="{uid}-band">Band depths <span class="muted">(optional)</span></label>
                  <input
                    id="{uid}-band"
                    class="input mono"
                    bind:value={input.band}
                    placeholder="e.g. 0.2, 0.9"
                    onblur={() => touch('band')}
                    aria-invalid={err('band') ? 'true' : undefined}
                    aria-describedby={err('band') ? `${uid}-band-err` : `${uid}-band-hint`}
                  />
                  <FieldError id="{uid}-band-err" error={err('band')} />
                  {#if !err('band')}<span class="hint" id="{uid}-band-hint">Two fractional depths (low, high) with 0 &lt;= low &lt; high &lt;= 1.</span>{/if}
                </div>
                <div class="field">
                  <label for="{uid}-ablit-host">Abliterated worker <span class="muted">(optional)</span></label>
                  <select id="{uid}-ablit-host" class="input" bind:value={input.ablitHost}>
                    <option value="">Source host default</option>
                    {#each hosts as h (h.id)}
                      <option value={h.id}>{h.name ?? h.id}</option>
                    {/each}
                  </select>
                </div>
                <div class="field">
                  <label for="{uid}-assets">Tokenizer/config assets ID <span class="muted">(optional)</span></label>
                  <input id="{uid}-assets" class="input mono" bind:value={input.assetsId} autocomplete="off" spellcheck="false" />
                </div>
              </div>
              <div class="row checks">
                <label class="chk"><input type="checkbox" bind:checked={input.densePath} /> dense_path</label>
                <label class="chk"><input type="checkbox" bind:checked={input.dodges} /> dodges</label>
                <label class="chk"><input type="checkbox" bind:checked={input.autoContinueRound1} /> Automatically continue after accepted Round 1</label>
              </div>
            </div>
          </details>
        {:else if input.abliterationMethod === 'heretic'}
          <div class="callout" class:warn={hereticMemWarn.severity === 'high' || hereticMemWarn.severity === 'medium'} role="status">
            <p class="small"><strong>{hereticMemWarn.title}</strong></p>
            <p class="small muted">{hereticMemWarn.detail}</p>
          </div>
          <div class="grid-3">
            <div class="field">
              <label for="{uid}-heretic-profile">Offline Heretic profile</label>
              <input
                id="{uid}-heretic-profile"
                class="input mono"
                bind:value={input.hereticProfile}
                placeholder="e.g. noslop-dolly"
                autocomplete="off"
                spellcheck="false"
                onblur={() => touch('hereticProfile')}
                aria-invalid={err('hereticProfile') ? 'true' : undefined}
                aria-describedby={err('hereticProfile') ? `${uid}-heretic-profile-err` : undefined}
              />
              <FieldError id="{uid}-heretic-profile-err" error={err('hereticProfile')} />
            </div>
            <div class="field">
              <label for="{uid}-heretic-trials">Heretic trials (1–64)</label>
              <input
                id="{uid}-heretic-trials"
                class="input num"
                inputmode="numeric"
                bind:value={input.hereticTrials}
                onblur={() => touch('hereticTrials')}
                aria-invalid={err('hereticTrials') ? 'true' : undefined}
                aria-describedby={err('hereticTrials') ? `${uid}-heretic-trials-err` : undefined}
              />
              <FieldError id="{uid}-heretic-trials-err" error={err('hereticTrials')} />
            </div>
            <div class="field">
              <label for="{uid}-heretic-seed">Heretic seed</label>
              <input
                id="{uid}-heretic-seed"
                class="input num"
                inputmode="numeric"
                bind:value={input.hereticSeed}
                onblur={() => touch('hereticSeed')}
                aria-invalid={err('hereticSeed') ? 'true' : undefined}
                aria-describedby={err('hereticSeed') ? `${uid}-heretic-seed-err` : undefined}
              />
              <FieldError id="{uid}-heretic-seed-err" error={err('hereticSeed')} />
            </div>
          </div>
          <details class="disclosure">
            <summary class="small">Heretic and export options</summary>
            <div class="body-inner grid-3">
              <div class="field">
                <label for="{uid}-heretic-idx">Trial index</label>
                <input
                  id="{uid}-heretic-idx"
                  class="input num"
                  inputmode="numeric"
                  bind:value={input.hereticTrialIndex}
                  onblur={() => touch('hereticTrialIndex')}
                  aria-invalid={err('hereticTrialIndex') ? 'true' : undefined}
                  aria-describedby={err('hereticTrialIndex') ? `${uid}-heretic-idx-err` : undefined}
                />
                <FieldError id="{uid}-heretic-idx-err" error={err('hereticTrialIndex')} />
              </div>
              <div class="field">
                <label for="{uid}-heretic-host">Heretic worker <span class="muted">(optional)</span></label>
                <select id="{uid}-heretic-host" class="input" bind:value={input.hereticHost}>
                  <option value="">Source host default</option>
                  {#each hosts as h (h.id)}
                    <option value={h.id}>{h.name ?? h.id}</option>
                  {/each}
                </select>
              </div>
              <div class="field">
                <label for="{uid}-heretic-assets">Tokenizer/config assets ID <span class="muted">(optional)</span></label>
                <input id="{uid}-heretic-assets" class="input mono" bind:value={input.assetsId} autocomplete="off" spellcheck="false" />
              </div>
            </div>
          </details>
        {:else if input.abliterationMethod === 'biprojected_abliterate'}
          <div class="grid-3">
            <div class="field">
              <label for="{uid}-bip-mode">Direction source</label>
              <select id="{uid}-bip-mode" class="input" bind:value={input.biprojectedMode}>
                <option value="evaluation_set">Auto-fit from evaluation set</option>
                <option value="direction">Existing v2 direction</option>
              </select>
            </div>
            {#if input.biprojectedMode === 'evaluation_set'}
              <div class="field">
                <label for="{uid}-bip-eval-set">Evaluation set</label>
                <input
                  id="{uid}-bip-eval-set"
                  class="input mono"
                  list="{uid}-eval-sets"
                  bind:value={input.evaluationSet}
                  autocomplete="off"
                  spellcheck="false"
                  onblur={() => touch('evaluationSet')}
                  aria-invalid={err('evaluationSet') ? 'true' : undefined}
                  aria-describedby={err('evaluationSet') ? `${uid}-bip-eval-err` : undefined}
                />
                <datalist id="{uid}-eval-sets">
                  {#each evalSets as s (s.name)}
                    <option value={s.name}></option>
                  {/each}
                </datalist>
                <FieldError id="{uid}-bip-eval-err" error={err('evaluationSet')} />
              </div>
            {:else}
              <div class="field">
                <label for="{uid}-bip-dir">Direction ID (v2)</label>
                <input
                  id="{uid}-bip-dir"
                  class="input mono"
                  list="{uid}-bip-dirs"
                  bind:value={input.biprojectedDirectionId}
                  autocomplete="off"
                  spellcheck="false"
                  onblur={() => touch('biprojectedDirectionId')}
                  aria-invalid={err('biprojectedDirectionId') ? 'true' : undefined}
                  aria-describedby={err('biprojectedDirectionId') ? `${uid}-bip-dir-err` : undefined}
                />
                <datalist id="{uid}-bip-dirs">
                  {#each v2Directions as d (d.id)}
                    <option value={d.id}>{d.id} ({d.model_id})</option>
                  {/each}
                </datalist>
                <FieldError id="{uid}-bip-dir-err" error={err('biprojectedDirectionId')} />
              </div>
            {/if}
            <div class="field">
              <label for="{uid}-bip-variant">Variant</label>
              <select id="{uid}-bip-variant" class="input" bind:value={input.biprojectedVariant}>
                <option value="norm_preserving">norm_preserving (default)</option>
                <option value="projected">projected</option>
                <option value="plain">plain</option>
              </select>
            </div>
          </div>

          <div class="grid-3">
            <div class="field">
              <label for="{uid}-bip-first">First layer</label>
              <input
                id="{uid}-bip-first"
                class="input num"
                inputmode="numeric"
                bind:value={input.biprojectedFirstLayer}
                onblur={() => touch('biprojectedFirstLayer')}
                aria-invalid={err('biprojectedFirstLayer') ? 'true' : undefined}
                aria-describedby={err('biprojectedFirstLayer') ? `${uid}-bip-first-err` : undefined}
              />
              <FieldError id="{uid}-bip-first-err" error={err('biprojectedFirstLayer')} />
            </div>
            <div class="field">
              <label for="{uid}-bip-last">Last layer</label>
              <input
                id="{uid}-bip-last"
                class="input num"
                inputmode="numeric"
                bind:value={input.biprojectedLastLayer}
                onblur={() => touch('biprojectedLastLayer')}
                aria-invalid={err('biprojectedLastLayer') ? 'true' : undefined}
                aria-describedby={err('biprojectedLastLayer') ? `${uid}-bip-last-err` : undefined}
              />
              <FieldError id="{uid}-bip-last-err" error={err('biprojectedLastLayer')} />
            </div>
            <div class="field">
              <label for="{uid}-bip-alpha">Alpha (0, 4]</label>
              <input
                id="{uid}-bip-alpha"
                class="input num"
                inputmode="decimal"
                bind:value={input.biprojectedAlpha}
                onblur={() => touch('biprojectedAlpha')}
                aria-invalid={err('biprojectedAlpha') ? 'true' : undefined}
                aria-describedby={err('biprojectedAlpha') ? `${uid}-bip-alpha-err` : undefined}
              />
              <FieldError id="{uid}-bip-alpha-err" error={err('biprojectedAlpha')} />
            </div>
          </div>

          <details class="disclosure">
            <summary class="small">Biprojected kernel and export options</summary>
            <div class="body-inner stack">
              <div class="grid-3">
                {#if input.biprojectedMode === 'direction'}
                  <div class="field">
                    <label for="{uid}-bip-dir-layer">Direction source layer</label>
                    <input
                      id="{uid}-bip-dir-layer"
                      class="input num"
                      inputmode="numeric"
                      bind:value={input.biprojectedDirectionLayer}
                      onblur={() => touch('biprojectedDirectionLayer')}
                      aria-invalid={err('biprojectedDirectionLayer') ? 'true' : undefined}
                      aria-describedby={err('biprojectedDirectionLayer') ? `${uid}-bip-dir-layer-err` : undefined}
                    />
                    <FieldError id="{uid}-bip-dir-layer-err" error={err('biprojectedDirectionLayer')} />
                  </div>
                {/if}
                <div class="field">
                  <label for="{uid}-bip-shape">Kernel shape</label>
                  <select id="{uid}-bip-shape" class="input" bind:value={input.biprojectedKernelShape}>
                    <option value="gaussian">gaussian</option>
                    <option value="triangle">triangle</option>
                    <option value="flat">flat</option>
                  </select>
                </div>
                <div class="field">
                  <label for="{uid}-bip-peak">Kernel peak <span class="muted">(optional)</span></label>
                  <input
                    id="{uid}-bip-peak"
                    class="input num"
                    inputmode="numeric"
                    bind:value={input.biprojectedKernelPeak}
                    onblur={() => touch('biprojectedKernelPeak')}
                    aria-invalid={err('biprojectedKernelPeak') ? 'true' : undefined}
                    aria-describedby={err('biprojectedKernelPeak') ? `${uid}-bip-peak-err` : undefined}
                  />
                  <FieldError id="{uid}-bip-peak-err" error={err('biprojectedKernelPeak')} />
                </div>
                <div class="field">
                  <label for="{uid}-bip-width">Kernel width</label>
                  <input
                    id="{uid}-bip-width"
                    class="input num"
                    inputmode="decimal"
                    bind:value={input.biprojectedKernelWidth}
                    onblur={() => touch('biprojectedKernelWidth')}
                    aria-invalid={err('biprojectedKernelWidth') ? 'true' : undefined}
                    aria-describedby={err('biprojectedKernelWidth') ? `${uid}-bip-width-err` : undefined}
                  />
                  <FieldError id="{uid}-bip-width-err" error={err('biprojectedKernelWidth')} />
                </div>
                <div class="field">
                  <label for="{uid}-bip-minw">Kernel min weight</label>
                  <input
                    id="{uid}-bip-minw"
                    class="input num"
                    inputmode="decimal"
                    bind:value={input.biprojectedKernelMinWeight}
                    onblur={() => touch('biprojectedKernelMinWeight')}
                    aria-invalid={err('biprojectedKernelMinWeight') ? 'true' : undefined}
                    aria-describedby={err('biprojectedKernelMinWeight') ? `${uid}-bip-minw-err` : undefined}
                  />
                  <FieldError id="{uid}-bip-minw-err" error={err('biprojectedKernelMinWeight')} />
                </div>
                <div class="field">
                  <label for="{uid}-bip-assets">Tokenizer/config assets ID <span class="muted">(optional)</span></label>
                  <input id="{uid}-bip-assets" class="input mono" bind:value={input.assetsId} autocomplete="off" spellcheck="false" />
                </div>
              </div>
              <label class="chk">
                <input type="checkbox" bind:checked={input.biprojectedIncludeEmbeddings} />
                Include embeddings (indexed HF only)
              </label>
            </div>
          </details>
        {:else if input.abliterationMethod === 'contrastive_lora'}
          <div class="grid-3">
            <div class="field">
              <label for="{uid}-clora-set">Evaluation set (fit split only)</label>
              <input
                id="{uid}-clora-set"
                class="input mono"
                list="{uid}-eval-sets"
                bind:value={input.evaluationSet}
                autocomplete="off"
                spellcheck="false"
                onblur={() => touch('evaluationSet')}
                aria-invalid={err('evaluationSet') ? 'true' : undefined}
                aria-describedby={err('evaluationSet') ? `${uid}-clora-set-err` : `${uid}-clora-set-hint`}
              />
              <datalist id="{uid}-eval-sets">
                {#each evalSets as s (s.name)}
                  <option value={s.name}></option>
                {/each}
              </datalist>
              <FieldError id="{uid}-clora-set-err" error={err('evaluationSet')} />
              {#if !err('evaluationSet')}
                <span class="hint" id="{uid}-clora-set-hint">Strictly uses the fit split (never screen or final_gate).</span>
              {/if}
            </div>
            <div class="field">
              <label for="{uid}-clora-rank">LoRA rank (4–64)</label>
              <input
                id="{uid}-clora-rank"
                class="input num"
                inputmode="numeric"
                bind:value={input.cloraRank}
                onblur={() => touch('cloraRank')}
                aria-invalid={err('cloraRank') ? 'true' : undefined}
                aria-describedby={err('cloraRank') ? `${uid}-clora-rank-err` : undefined}
              />
              <FieldError id="{uid}-clora-rank-err" error={err('cloraRank')} />
            </div>
            <div class="field">
              <label for="{uid}-clora-steps">Steps (10–500)</label>
              <input
                id="{uid}-clora-steps"
                class="input num"
                inputmode="numeric"
                bind:value={input.cloraSteps}
                onblur={() => touch('cloraSteps')}
                aria-invalid={err('cloraSteps') ? 'true' : undefined}
                aria-describedby={err('cloraSteps') ? `${uid}-clora-steps-err` : undefined}
              />
              <FieldError id="{uid}-clora-steps-err" error={err('cloraSteps')} />
            </div>
          </div>

          <details class="disclosure">
            <summary class="small">Contrastive LoRA / DPO hyperparameters and export options</summary>
            <div class="body-inner stack">
              <div class="grid-3">
                <div class="field">
                  <label for="{uid}-clora-alpha">LoRA alpha (1–128)</label>
                  <input
                    id="{uid}-clora-alpha"
                    class="input num"
                    inputmode="decimal"
                    bind:value={input.cloraAlpha}
                    onblur={() => touch('cloraAlpha')}
                    aria-invalid={err('cloraAlpha') ? 'true' : undefined}
                    aria-describedby={err('cloraAlpha') ? `${uid}-clora-alpha-err` : undefined}
                  />
                  <FieldError id="{uid}-clora-alpha-err" error={err('cloraAlpha')} />
                </div>
                <div class="field">
                  <label for="{uid}-clora-lr">Learning rate (0, 0.01]</label>
                  <input
                    id="{uid}-clora-lr"
                    class="input num"
                    inputmode="decimal"
                    bind:value={input.cloraLearningRate}
                    onblur={() => touch('cloraLearningRate')}
                    aria-invalid={err('cloraLearningRate') ? 'true' : undefined}
                    aria-describedby={err('cloraLearningRate') ? `${uid}-clora-lr-err` : undefined}
                  />
                  <FieldError id="{uid}-clora-lr-err" error={err('cloraLearningRate')} />
                </div>
                <div class="field">
                  <label for="{uid}-clora-kl">KL beta (0.01–10.0)</label>
                  <input
                    id="{uid}-clora-kl"
                    class="input num"
                    inputmode="decimal"
                    bind:value={input.cloraKlBeta}
                    onblur={() => touch('cloraKlBeta')}
                    aria-invalid={err('cloraKlBeta') ? 'true' : undefined}
                    aria-describedby={err('cloraKlBeta') ? `${uid}-clora-kl-err` : undefined}
                  />
                  <FieldError id="{uid}-clora-kl-err" error={err('cloraKlBeta')} />
                </div>
                <div class="field">
                  <label for="{uid}-clora-rows">Max rows per side (8–256)</label>
                  <input
                    id="{uid}-clora-rows"
                    class="input num"
                    inputmode="numeric"
                    bind:value={input.cloraMaxRowsPerSide}
                    onblur={() => touch('cloraMaxRowsPerSide')}
                    aria-invalid={err('cloraMaxRowsPerSide') ? 'true' : undefined}
                    aria-describedby={err('cloraMaxRowsPerSide') ? `${uid}-clora-rows-err` : undefined}
                  />
                  <FieldError id="{uid}-clora-rows-err" error={err('cloraMaxRowsPerSide')} />
                </div>
                <div class="field">
                  <label for="{uid}-clora-assets">Tokenizer/config assets ID <span class="muted">(optional)</span></label>
                  <input id="{uid}-clora-assets" class="input mono" bind:value={input.assetsId} autocomplete="off" spellcheck="false" />
                </div>
              </div>
              <label class="chk">
                <input type="checkbox" bind:checked={input.cloraMerge} />
                Merge LoRA adapter into BF16 SafeTensors child
              </label>
            </div>
          </details>
        {/if}
      {/if}
    {/if}

    <div class="stack policy-opts">
      <label class="chk">
        <input type="checkbox" bind:checked={input.preauthorizePublish} aria-describedby="{uid}-preauth-hint" />
        Pre-authorize Hugging Face upload if all upstream checks pass
      </label>
      <p class="xs muted indent" id="{uid}-preauth-hint">
        Pre-authorized flows skip the upload gate only when quality status is <code>passed</code>, verification succeeds, and (for abliterated branches) at least one rotation round is accepted. Otherwise the flow pauses for manual review.
      </p>
      <label class="chk">
        <input type="checkbox" bind:checked={input.failFast} />
        Stop sibling branches if any step fails (fail fast)
      </label>
    </div>

    {#if attempted && shownBlockers.length}
      <Blockers blockers={shownBlockers} />
    {/if}
    {#if submission.error}
      <p class="note bad break" role="alert">{submission.error}</p>
    {/if}

    <Submit blockers={allBlockers.map((b) => b.text)} busy={submission.busy} onclick={launch}>
      Start flow
    </Submit>
  </div>
</section>

<style>
  .plain-fs {
    border: none;
    margin: 0;
    padding: 0;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
  }
  .plain-fs legend {
    padding: 0;
    font-weight: 500;
  }
  .tpl-desc {
    max-width: 72ch;
  }
  .custom-json {
    min-height: 220px;
  }
  .body-inner {
    padding: 0 0 var(--s-3);
  }
  .policy-opts {
    gap: var(--s-1);
    padding-top: var(--s-2);
    border-top: 1px solid var(--line-soft);
  }
  .indent {
    padding-left: 24px;
    max-width: 72ch;
  }
  .checks {
    gap: var(--s-2) var(--s-4);
  }
  .chk {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-height: 32px;
    font-size: var(--fs-sm);
    cursor: pointer;
  }
</style>
