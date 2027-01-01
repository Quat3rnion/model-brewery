<script lang="ts">
  // Export modifications of a scratch revision as standalone PEFT and/or GGUF LoRA adapters,
  // inspect per-tensor reconstruction quality, and register verified exports in the Library.
  import { api, errorText } from '../../lib/api';
  import type { LoraExport, LoraFormat, LoraBaseline, LoraDType } from '../../lib/contract.gen';
  import { formatTime, shortHash } from '../../lib/format';
  import {
    buildScratchLoraRequest,
    defaultLoraForm,
    formatParams,
    isLoraExportReply,
    loraFormBlockers,
    unregisteredFormats,
  } from '../../lib/lora';
  import { Submission } from '../../lib/submit.svelte';
  import type { ScratchRevision } from '../../lib/weightspace';
  import Badge from '../Badge.svelte';
  import Confirm from '../Confirm.svelte';
  import JobLink from '../JobLink.svelte';
  import Submit from '../Submit.svelte';

  let { rev, onexported }: { rev: ScratchRevision; onexported: () => void } = $props();
  const uid = $props.id();

  let form = $state(defaultLoraForm());
  let exports = $state<LoraExport[] | null>(null);
  let loadError = $state<string | null>(null);
  let statusText = $state('');
  let queuedJobId = $state<string | null>(null);
  let registerName = $state('');
  let registerError = $state<string | null>(null);
  let heading: HTMLElement | undefined = $state();
  const submission = new Submission();

  const blockers = $derived(loraFormBlockers(form));

  async function refresh(signal?: AbortSignal) {
    loadError = null;
    try {
      const reply = await api.scratchLoras(rev.id, signal);
      exports = reply.lora_exports;
    } catch (e) {
      if (signal?.aborted) return;
      loadError = errorText(e);
    }
  }

  $effect(() => {
    const controller = new AbortController();
    void refresh(controller.signal);
    return () => controller.abort();
  });

  async function runExport(event: MouseEvent) {
    if (blockers.length) return;
    statusText = '';
    queuedJobId = null;
    registerError = null;
    const req = buildScratchLoraRequest(rev.sha256, form);
    const reply = await submission.send(
      `edits.lora:${rev.id}`,
      req,
      (body, key) => api.exportScratchLora(rev.id, body, key.replace(/^conv-/, 'lora-')),
      event,
    );
    if (!reply) return;
    if (isLoraExportReply(reply)) {
      statusText = `Exported LoRA ${reply.id}: ${reply.report.tensors.length} tensors, max rank ${reply.report.max_rank_used} (${reply.report.all_exact ? 'exact' : 'approximated'}). Not release-qualified.`;
      await refresh();
    } else {
      queuedJobId = reply.id;
      statusText = 'Queued indexed LoRA export job on the remote editor.';
    }
    onexported();
  }

  async function registerExport(exp: LoraExport) {
    registerError = null;
    try {
      const formats = unregisteredFormats(exp);
      const name = registerName.trim();
      const reply = await api.registerLoraExport(exp.id, {
        manifest_sha256: exp.report.manifest_sha256,
        ...(name ? { name } : {}),
        ...(formats.length ? { formats } : {}),
      });
      statusText = `Registered ${reply.models.length} Library ${reply.models.length === 1 ? 'entry' : 'entries'} from LoRA ${exp.id}.`;
      registerName = '';
      await refresh();
      onexported();
    } catch (e) {
      registerError = errorText(e);
    }
  }

  const FORMATS: { id: LoraFormat; label: string }[] = [
    { id: 'peft', label: 'PEFT' },
    { id: 'gguf', label: 'GGUF' },
    { id: 'both', label: 'Both' },
  ];
  const BASELINES: { id: LoraBaseline; label: string }[] = [
    { id: 'root', label: 'Root model' },
    { id: 'parent', label: 'Parent revision' },
  ];
  const DTYPES: { id: LoraDType; label: string }[] = [
    { id: 'bf16', label: 'BF16' },
    { id: 'f16', label: 'F16' },
    { id: 'f32', label: 'F32' },
  ];
</script>

<div class="lora-section stack">
  <h3 id="{uid}-h" tabindex="-1" bind:this={heading}>Export as LoRA</h3>
  <p class="small muted">
    Extract the weight delta of this revision as a standalone PEFT SafeTensors and/or llama.cpp GGUF LoRA adapter.
    Rogue column rotations export losslessly when rank allows; dense edits use SVD. Exports stay private until you register them in the Library. Not release-qualified.
  </p>

  <details class="disclosure">
    <summary><span class="small t">Create LoRA export</span></summary>
    <div class="stack body">
      <div class="grid-3">
        <fieldset class="field">
          <legend>Format</legend>
          <div class="segmented">
            {#each FORMATS as item (item.id)}
              <label class:on={form.format === item.id}>
                <input type="radio" name="{uid}-fmt" value={item.id} bind:group={form.format} />
                {item.label}
              </label>
            {/each}
          </div>
        </fieldset>

        <fieldset class="field">
          <legend>Baseline</legend>
          <div class="segmented">
            {#each BASELINES as item (item.id)}
              <label class:on={form.baseline === item.id}>
                <input type="radio" name="{uid}-base" value={item.id} bind:group={form.baseline} />
                {item.label}
              </label>
            {/each}
          </div>
        </fieldset>

        <fieldset class="field">
          <legend>Storage dtype</legend>
          <div class="segmented">
            {#each DTYPES as item (item.id)}
              <label class:on={form.dtype === item.id}>
                <input type="radio" name="{uid}-dtype" value={item.id} bind:group={form.dtype} />
                {item.label}
              </label>
            {/each}
          </div>
        </fieldset>
      </div>

      <div class="grid-2">
        <div class="field">
          <label for="{uid}-rank">Max rank</label>
          <input id="{uid}-rank" class="input num" type="number" min="1" max="512" step="1" bind:value={form.maxRank} />
        </div>
        <div class="field">
          <label for="{uid}-arch">GGUF architecture <span class="muted">(optional override)</span></label>
          <input id="{uid}-arch" class="input mono" bind:value={form.architecture} placeholder="Auto from config.json (e.g. llama, qwen4exp)" autocomplete="off" />
        </div>
      </div>

      <details class="disclosure">
        <summary><span class="xs muted">Advanced factorization options</span></summary>
        <div class="grid-2 body">
          <div class="field">
            <label for="{uid}-energy">Energy threshold (0–1)</label>
            <input id="{uid}-energy" class="input num" type="number" min="0.01" max="1" step="0.01" bind:value={form.energyThreshold} />
          </div>
          <div class="field">
            <label for="{uid}-nonmat">Non-matrix tensors (1D norms/biases)</label>
            <select id="{uid}-nonmat" class="input" bind:value={form.nonMatrixPolicy}>
              <option value="error">Refuse export (error)</option>
              <option value="skip">Skip and record delta L2</option>
            </select>
          </div>
          <label class="row small">
            <input type="checkbox" bind:checked={form.exactOnly} />
            Require exact reconstruction (fail if any tensor is truncated)
          </label>
        </div>
      </details>

      <Submit {blockers} busy={submission.busy} onclick={runExport} variant="secondary">Export LoRA</Submit>
      {#if submission.error}<p class="note bad small" role="alert">{submission.error}</p>{/if}
    </div>
  </details>

  {#if statusText}
    <p class="small" role="status">
      {statusText}
      {#if queuedJobId} · <JobLink id={queuedJobId} label="Export job" />{/if}
    </p>
  {/if}
  {#if loadError}<p class="note bad small" role="alert">Could not read LoRA exports: {loadError}</p>{/if}
  {#if registerError}<p class="note bad small" role="alert">Could not register LoRA export: {registerError}</p>{/if}

  {#if exports?.length}
    <div class="stack">
      {#each exports as exp (exp.id)}
        {@const pending = unregisteredFormats(exp)}
        <div class="card stack">
          <div class="row between wrap">
            <div class="row wrap">
              <strong class="mono small break">{exp.id}</strong>
              <Badge tone={exp.report.all_exact ? 'ok' : 'warn'} label={exp.report.all_exact ? 'Exact' : 'Approximated'} />
              <Badge tone="muted" label="Not release-qualified" />
            </div>
            <span class="xs muted">{formatTime(exp.created_at_ms)}</span>
          </div>
          <p class="xs muted">
            {exp.report.tensors.length} tensors · max rank <span class="num">{exp.report.max_rank_used}</span> ·
            <span class="num">{formatParams(exp.report.total_parameters)}</span> params ·
            worst rel Fro <span class="num">{exp.report.worst_relative_frobenius_error.toExponential(2)}</span> ·
            manifest <span class="mono" title={exp.report.manifest_sha256}>{shortHash(exp.report.manifest_sha256)}</span>
            {#if exp.job_id} · <JobLink id={exp.job_id} label="Job" />{/if}
          </p>
          {#if Object.keys(exp.library_model_ids).length}
            <p class="xs">
              Registered in Library:
              {#each Object.entries(exp.library_model_ids) as [fmt, modelId] (fmt)}
                <span class="mono">{fmt}: {modelId}</span>{' '}
              {/each}
            </p>
          {/if}
          {#if pending.length}
            <div class="row wrap">
              <input class="input xs-input" bind:value={registerName} placeholder="Optional Library name" aria-label="Library name for {exp.id}" autocomplete="off" />
              <Confirm
                trigger="Register in Library"
                triggerLabel="Register LoRA {exp.id} in Library"
                name="Register LoRA export in Library"
                keep="Cancel"
                confirm="Register ({pending.join(', ')})"
                busyLabel="Registering…"
                action={() => registerExport(exp)}
                next={() => heading}
              >
                Register {pending.join(' and ')} adapter ({shortHash(exp.report.manifest_sha256)}) on {exp.host} in the Library. Not release-qualified.
              </Confirm>
            </div>
          {/if}
          <details class="disclosure">
            <summary><span class="xs muted">Per-tensor metrics ({exp.report.tensors.length})</span></summary>
            <div class="table-wrap">
              <table class="data num stackable">
                <thead>
                  <tr>
                    <th scope="col">Tensor</th>
                    <th scope="col">Method</th>
                    <th scope="col">Rank</th>
                    <th scope="col">Exact</th>
                    <th scope="col">Rel Fro err</th>
                    <th scope="col">Max abs err</th>
                  </tr>
                </thead>
                <tbody>
                  {#each exp.report.tensors as t (t.name)}
                    <tr>
                      <th scope="row" class="mono xs break">{t.name}</th>
                      <td data-label="Method" class="xs">{t.method}</td>
                      <td data-label="Rank">{t.rank}</td>
                      <td data-label="Exact">{t.exact ? 'Yes' : 'No'}</td>
                      <td data-label="Rel Fro err">{t.relative_frobenius_error.toExponential(2)}</td>
                      <td data-label="Max abs err">{t.max_abs_error.toExponential(2)}</td>
                    </tr>
                  {/each}
                </tbody>
              </table>
            </div>
          </details>
        </div>
      {/each}
    </div>
  {/if}
</div>

<style>
  .lora-section {
    padding-top: var(--s-3);
    border-top: 1px solid var(--line-soft);
  }
  .card {
    padding: var(--s-3);
    border: 1px solid var(--line);
    border-radius: var(--r-card);
    background: var(--surface-2);
  }
  .t { font-weight: 500; }
  .body { padding-top: var(--s-2); }
  .between { justify-content: space-between; align-items: center; }
  .wrap { flex-wrap: wrap; gap: var(--s-2); }
  .xs-input { max-width: 16rem; }
  fieldset.field { border: 0; padding: 0; margin: 0; }
  fieldset.field legend { font-size: var(--fs-xs); color: var(--muted); margin-bottom: var(--s-1); }
</style>
