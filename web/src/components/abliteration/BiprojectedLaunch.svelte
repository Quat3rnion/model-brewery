<script lang="ts">
  import { api, type AblateDirectionRequest, type DirectionSummary } from '../../lib/api';
  import { fieldError, visibleBlockers, type Blocker } from '../../lib/blockers';
  import type { EvaluationSetSummary } from '../../lib/contract.gen';
  import { shortHash } from '../../lib/format';
  import { Submission } from '../../lib/submit.svelte';
  import type { ScratchRevision } from '../../lib/weightspace';
  import Badge from '../Badge.svelte';
  import FieldError from '../FieldError.svelte';
  import Submit from '../Submit.svelte';

  let {
    revs,
    directions,
    evalSets,
    onLaunched,
  }: {
    revs: ScratchRevision[];
    directions: DirectionSummary[];
    evalSets: EvaluationSetSummary[];
    onLaunched: (info: { jobId?: string; scratchId?: string }) => void;
  } = $props();

  const uid = $props.id();
  const ablateSub = new Submission();
  const fitSub = new Submission();

  let revId = $state('');
  let mode = $state<'existing' | 'fit'>('existing');
  let directionId = $state('');
  let directionLayer = $state('16');
  let evalSet = $state('');
  let variant = $state<'norm_preserving' | 'projected' | 'plain'>('norm_preserving');
  let firstLayer = $state('8');
  let lastLayer = $state('24');
  let kernelShape = $state<'gaussian' | 'triangle' | 'flat'>('gaussian');
  let kernelPeak = $state('16');
  let kernelWidth = $state('4');
  let kernelMinWeight = $state('0');
  let alpha = $state('1');
  let includeEmbeddings = $state(false);

  let touched = $state<Record<string, boolean>>({});
  let attempted = $state(false);
  let fitAttempted = $state(false);
  let resultNote = $state<{ label: string; href: string } | null>(null);
  let fitJobId = $state<string | null>(null);

  const v2Directions = $derived(directions.filter((d) => d.version === 2));
  const selectedRev = $derived(revs.find((r) => r.id === revId) ?? revs[0] ?? null);

  $effect(() => {
    if (!revId && revs[0]) revId = revs[0].id;
  });
  $effect(() => {
    if (!directionId && v2Directions[0]) directionId = v2Directions[0].id;
  });
  $effect(() => {
    if (!evalSet && evalSets[0]) evalSet = evalSets[0].name;
  });

  function layerBandBlockers(): Blocker[] {
    const out: Blocker[] = [];
    const first = Number(firstLayer.trim());
    const last = Number(lastLayer.trim());
    if (!Number.isInteger(first) || first < 0 || first >= 4096) {
      out.push({ text: 'First layer must be a whole number from 0 to 4095.', field: 'firstLayer' });
    }
    if (!Number.isInteger(last) || last < 0 || last >= 4096) {
      out.push({ text: 'Last layer must be a whole number from 0 to 4095.', field: 'lastLayer' });
    }
    if (Number.isInteger(first) && Number.isInteger(last) && first >= 0 && last < 4096) {
      if (first > last) {
        out.push({ text: 'First layer must be less than or equal to last layer.', field: 'lastLayer' });
      } else if (last - first >= 64) {
        out.push({ text: 'Layer band can span at most 64 layers (last_layer - first_layer < 64).', field: 'lastLayer' });
      }
    }
    return out;
  }

  const fitBlockers = $derived.by<Blocker[]>(() => {
    const out: Blocker[] = [];
    if (!selectedRev) {
      out.push({ text: 'Choose a scratch revision.', field: 'revId' });
    }
    if (!evalSet.trim()) {
      out.push({ text: 'Choose a registered evaluation set to fit a direction.', field: 'evalSet' });
    }
    out.push(...layerBandBlockers());
    return out;
  });

  const ablateBlockers = $derived.by<Blocker[]>(() => {
    const out: Blocker[] = [];
    if (!selectedRev) {
      out.push({ text: 'Choose a scratch revision.', field: 'revId' });
    }
    if (!directionId.trim()) {
      out.push({ text: 'Select a v2 direction artifact (or fit one from an evaluation set first).', field: 'directionId' });
    }
    const dirLayer = Number(directionLayer.trim());
    if (!Number.isInteger(dirLayer) || dirLayer < 0 || dirLayer >= 4096) {
      out.push({ text: 'Direction layer must be a whole number from 0 to 4095.', field: 'directionLayer' });
    }
    out.push(...layerBandBlockers());
    const peak = Number(kernelPeak.trim());
    if (!Number.isInteger(peak) || peak < 0 || peak >= 4096) {
      out.push({ text: 'Kernel peak must be a whole number from 0 to 4095.', field: 'kernelPeak' });
    }
    const width = Number(kernelWidth.trim());
    if (!Number.isFinite(width) || width <= 0 || width > 4096) {
      out.push({ text: 'Kernel width must be greater than 0 and at most 4096.', field: 'kernelWidth' });
    }
    const minW = Number(kernelMinWeight.trim());
    if (!Number.isFinite(minW) || minW < 0 || minW > 1) {
      out.push({ text: 'Kernel min weight must be between 0 and 1.', field: 'kernelMinWeight' });
    }
    const a = Number(alpha.trim());
    if (!Number.isFinite(a) || a <= 0 || a > 4) {
      out.push({ text: 'Alpha must be greater than 0 and at most 4.', field: 'alpha' });
    }
    return out;
  });

  const activeBlockers = $derived(mode === 'fit' ? fitBlockers : ablateBlockers);
  const shown = $derived(visibleBlockers(activeBlockers, touched, mode === 'fit' ? fitAttempted : attempted));
  const err = (field: string) => fieldError(shown, field);
  const touch = (field: string) => { touched[field] = true; };

  async function fitDirection(event: MouseEvent) {
    fitAttempted = true;
    if (fitBlockers.length > 0 || !selectedRev || fitSub.busy) return;
    const first = Number(firstLayer.trim());
    const last = Number(lastLayer.trim());
    const layers: number[] = [];
    for (let l = first; l <= last; l += 1) layers.push(l);
    const body = {
      input_ids: [selectedRev.provenance.parent_id],
      host: selectedRev.provenance.worker,
      options: {
        model_sha256: selectedRev.provenance.parent_sha256,
        layers,
        registered: { name: evalSet.trim() },
      },
    };
    const receipt = await fitSub.send(
      'abliteration.compute_direction',
      body,
      (payload, key) => api.computeDirection(payload, key),
      event,
    );
    if (receipt?.id) {
      fitJobId = receipt.id;
      directionId = receipt.id;
      onLaunched({ jobId: receipt.id });
    }
  }

  async function launchAblation(event: MouseEvent) {
    attempted = true;
    if (ablateBlockers.length > 0 || !selectedRev || ablateSub.busy) return;
    const body: AblateDirectionRequest = {
      sha256: selectedRev.sha256,
      direction: {
        id: directionId.trim(),
        version: 2,
        layer: Number(directionLayer.trim()),
      },
      first_layer: Number(firstLayer.trim()),
      last_layer: Number(lastLayer.trim()),
      kernel: {
        shape: kernelShape,
        peak: Number(kernelPeak.trim()),
        width: Number(kernelWidth.trim()),
        min_weight: Number(kernelMinWeight.trim()),
      },
      variant,
      alpha: Number(alpha.trim()),
      ...(includeEmbeddings ? { include_embeddings: true } : {}),
    };
    const reply = await ablateSub.send(
      'abliteration.biprojected',
      body,
      (payload, key) => api.ablateDirection(selectedRev.id, payload, key),
      event,
    );
    if (reply && typeof reply === 'object') {
      const rec = reply as Record<string, unknown>;
      if (typeof rec.job_id === 'string') {
        resultNote = { label: `Queued ablation job ${shortHash(rec.job_id)}`, href: `#/jobs/${encodeURIComponent(rec.job_id)}` };
        onLaunched({ jobId: rec.job_id });
      } else if (typeof rec.id === 'string') {
        const isRev = typeof rec.state === 'string' && rec.state === 'scratch';
        resultNote = isRev
          ? { label: `Created scratch revision ${shortHash(rec.id)}`, href: `#/edits?rev=${encodeURIComponent(rec.id)}` }
          : { label: `Queued ablation job ${shortHash(rec.id)}`, href: `#/jobs/${encodeURIComponent(rec.id)}` };
        onLaunched(isRev ? { scratchId: rec.id } : { jobId: rec.id });
      }
    }
  }
</script>

<section class="stack" aria-labelledby="{uid}-h">
  <div class="row">
    <h2 id="{uid}-h">Biprojected direction ablation</h2>
    <Badge tone="muted" label="not release-qualified" />
  </div>
  <p class="small muted">
    Projects out a version 2 refusal or behavior direction across a layer band with a configurable kernel. Norm-preserving biprojected ablation preserves weight row norms to limit collateral drift. Not release-qualified.
  </p>

  {#if !revs.length}
    <p class="note small">No eligible scratch revision is available yet. Create a scratch copy in <a href="#/edits">Edits</a> first.</p>
  {:else}
    <div class="grid-2">
      <div class="field">
        <label for="{uid}-rev">Scratch revision</label>
        <select id="{uid}-rev" class="input" bind:value={revId}>
          {#each revs as r (r.id)}
            <option value={r.id}>
              {r.id.slice(0, 8)} · {r.provenance.method} · {r.provenance.worker} ({r.kind === 'scratch_indexed_hf' ? 'indexed HF' : 'SafeTensors'})
            </option>
          {/each}
        </select>
      </div>

      <fieldset class="plain-fs">
        <legend class="small muted">Direction source</legend>
        <div class="segmented" role="radiogroup" aria-label="Direction source">
          <label class:on={mode === 'existing'}>
            <input type="radio" name="{uid}-mode" value="existing" checked={mode === 'existing'} onchange={() => { mode = 'existing'; }} />
            Existing v2 direction
          </label>
          <label class:on={mode === 'fit'}>
            <input type="radio" name="{uid}-mode" value="fit" checked={mode === 'fit'} onchange={() => { mode = 'fit'; }} />
            Auto-fit from evaluation set
          </label>
        </div>
      </fieldset>
    </div>

    {#if mode === 'existing'}
      <div class="grid-2">
        <div class="field">
          <label for="{uid}-dir">Direction artifact (v2)</label>
          <input
            id="{uid}-dir"
            class="input mono"
            list="{uid}-dir-list"
            bind:value={directionId}
            placeholder="Select or enter a v2 direction ID"
            autocomplete="off"
            spellcheck="false"
            onblur={() => touch('directionId')}
            aria-invalid={err('directionId') ? 'true' : undefined}
            aria-describedby={err('directionId') ? `${uid}-dir-err` : undefined}
          />
          <datalist id="{uid}-dir-list">
            {#each v2Directions as d (d.id)}
              <option value={d.id}>{d.id} ({d.origin} · {d.model_id})</option>
            {/each}
          </datalist>
          <FieldError id="{uid}-dir-err" error={err('directionId')} />
        </div>

        <div class="field">
          <label for="{uid}-dir-layer">Direction source layer</label>
          <input
            id="{uid}-dir-layer"
            class="input num"
            inputmode="numeric"
            bind:value={directionLayer}
            onblur={() => touch('directionLayer')}
            aria-invalid={err('directionLayer') ? 'true' : undefined}
            aria-describedby={err('directionLayer') ? `${uid}-dir-layer-err` : undefined}
          />
          <FieldError id="{uid}-dir-layer-err" error={err('directionLayer')} />
        </div>
      </div>
    {:else}
      <div class="grid-2">
        <div class="field">
          <label for="{uid}-eval-set">Evaluation set (fit split)</label>
          <input
            id="{uid}-eval-set"
            class="input mono"
            list="{uid}-eval-sets"
            bind:value={evalSet}
            placeholder="Registered evaluation set"
            autocomplete="off"
            spellcheck="false"
            onblur={() => touch('evalSet')}
            aria-invalid={err('evalSet') ? 'true' : undefined}
            aria-describedby={err('evalSet') ? `${uid}-eval-set-err` : `${uid}-eval-set-hint`}
          />
          <datalist id="{uid}-eval-sets">
            {#each evalSets as s (s.name)}
              <option value={s.name}></option>
            {/each}
          </datalist>
          <FieldError id="{uid}-eval-set-err" error={err('evalSet')} />
          {#if !err('evalSet')}
            <span class="hint" id="{uid}-eval-set-hint">Fits a version 2 behavior direction across the selected layer band using the fit split.</span>
          {/if}
        </div>
        <div class="field fit-action">
          <Submit variant="secondary" blockers={fitBlockers.map((b) => b.text)} busy={fitSub.busy} onclick={fitDirection}>
            Fit direction
          </Submit>
        </div>
      </div>
      {#if fitSub.error}
        <p class="note bad small break" role="alert">{fitSub.error}</p>
      {/if}
      {#if fitJobId}
        <p class="note ok small" role="status">
          Queued direction fit job <a class="mono" href="#/abliteration?job={encodeURIComponent(fitJobId)}">{shortHash(fitJobId)}</a>. Once it succeeds, switch to Existing v2 direction to apply it.
        </p>
      {/if}
    {/if}

    <div class="grid-3">
      <div class="field">
        <label for="{uid}-variant">Variant</label>
        <select id="{uid}-variant" class="input" bind:value={variant}>
          <option value="norm_preserving">norm_preserving (recommended)</option>
          <option value="projected">projected</option>
          <option value="plain">plain</option>
        </select>
      </div>

      <div class="field">
        <label for="{uid}-first">First layer</label>
        <input
          id="{uid}-first"
          class="input num"
          inputmode="numeric"
          bind:value={firstLayer}
          onblur={() => touch('firstLayer')}
          aria-invalid={err('firstLayer') ? 'true' : undefined}
          aria-describedby={err('firstLayer') ? `${uid}-first-err` : undefined}
        />
        <FieldError id="{uid}-first-err" error={err('firstLayer')} />
      </div>

      <div class="field">
        <label for="{uid}-last">Last layer</label>
        <input
          id="{uid}-last"
          class="input num"
          inputmode="numeric"
          bind:value={lastLayer}
          onblur={() => touch('lastLayer')}
          aria-invalid={err('lastLayer') ? 'true' : undefined}
          aria-describedby={err('lastLayer') ? `${uid}-last-err` : undefined}
        />
        <FieldError id="{uid}-last-err" error={err('lastLayer')} />
      </div>

      <div class="field">
        <label for="{uid}-shape">Kernel shape</label>
        <select id="{uid}-shape" class="input" bind:value={kernelShape}>
          <option value="gaussian">gaussian</option>
          <option value="triangle">triangle</option>
          <option value="flat">flat</option>
        </select>
      </div>

      <div class="field">
        <label for="{uid}-peak">Kernel peak layer</label>
        <input
          id="{uid}-peak"
          class="input num"
          inputmode="numeric"
          bind:value={kernelPeak}
          onblur={() => touch('kernelPeak')}
          aria-invalid={err('kernelPeak') ? 'true' : undefined}
          aria-describedby={err('kernelPeak') ? `${uid}-peak-err` : undefined}
        />
        <FieldError id="{uid}-peak-err" error={err('kernelPeak')} />
      </div>

      <div class="field">
        <label for="{uid}-width">Kernel width</label>
        <input
          id="{uid}-width"
          class="input num"
          inputmode="decimal"
          bind:value={kernelWidth}
          onblur={() => touch('kernelWidth')}
          aria-invalid={err('kernelWidth') ? 'true' : undefined}
          aria-describedby={err('kernelWidth') ? `${uid}-width-err` : undefined}
        />
        <FieldError id="{uid}-width-err" error={err('kernelWidth')} />
      </div>

      <div class="field">
        <label for="{uid}-minw">Kernel min weight</label>
        <input
          id="{uid}-minw"
          class="input num"
          inputmode="decimal"
          bind:value={kernelMinWeight}
          onblur={() => touch('kernelMinWeight')}
          aria-invalid={err('kernelMinWeight') ? 'true' : undefined}
          aria-describedby={err('kernelMinWeight') ? `${uid}-minw-err` : undefined}
        />
        <FieldError id="{uid}-minw-err" error={err('kernelMinWeight')} />
      </div>

      <div class="field">
        <label for="{uid}-alpha">Alpha (0, 4]</label>
        <input
          id="{uid}-alpha"
          class="input num"
          inputmode="decimal"
          bind:value={alpha}
          onblur={() => touch('alpha')}
          aria-invalid={err('alpha') ? 'true' : undefined}
          aria-describedby={err('alpha') ? `${uid}-alpha-err` : undefined}
        />
        <FieldError id="{uid}-alpha-err" error={err('alpha')} />
      </div>

      <div class="field chk-wrap">
        <label class="chk">
          <input type="checkbox" bind:checked={includeEmbeddings} />
          Include embeddings (indexed HF only)
        </label>
      </div>
    </div>

    {#if mode === 'existing'}
      <Submit blockers={ablateBlockers.map((b) => b.text)} busy={ablateSub.busy} onclick={launchAblation}>
        Apply biprojected ablation
      </Submit>
      {#if ablateSub.error}
        <p class="note bad small break" role="alert">{ablateSub.error}</p>
      {/if}
      {#if resultNote}
        <p class="note ok small" role="status">
          <a href={resultNote.href}>{resultNote.label}</a>. Not release-qualified.
        </p>
      {/if}
    {/if}
  {/if}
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
  .fit-action {
    justify-content: flex-end;
  }
  .chk-wrap {
    justify-content: flex-end;
  }
  .chk {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-height: 36px;
    font-size: var(--fs-sm);
    cursor: pointer;
  }
</style>
