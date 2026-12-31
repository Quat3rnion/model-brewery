<script lang="ts">
  import { onMount } from 'svelte';
  import { api, errorText } from '../../lib/api';
  import { fieldError, visibleBlockers } from '../../lib/blockers';
  import type { EvaluationSetSummary, Flow, HfTokenStatus, HfTokenVaultStatus } from '../../lib/contract.gen';
  import { entryLabel } from '../../lib/format';
  import {
    DEFAULT_FLOW_INPUT,
    FLOW_TEMPLATES,
    ROTATION_WINDOWS,
    buildTemplateFlow,
    flowBlockers,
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
  let evalError = $state('');

  const models = $derived(brewery.state?.models ?? []);
  const hosts = $derived(brewery.state?.hosts ?? []);
  const hfTokenConfigured = $derived(hfTokenStatus ? hfTokenStatus.configured : null);
  const sourceModelHost = $derived(models.find((m) => m.id === input.sourceModelId)?.host ?? '');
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
  });

  function setTemplate(id: FlowTemplateId) {
    input.template = id;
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
