<script lang="ts">
  // The imported rotation lists, the import of a list file and the removal of an unused list.
  import { api } from '../../lib/api';
  import type { LoraDType, LoraFormat, RotationList } from '../../lib/contract.gen';
  import type { Model } from '../../lib/types';
  import { formatTime, shortHash } from '../../lib/format';
  import { isLoraExportReply } from '../../lib/lora';
  import { Submission } from '../../lib/submit.svelte';
  import Confirm from '../Confirm.svelte';
  import JobLink from '../JobLink.svelte';
  import Submit from '../Submit.svelte';

  let { lists, models = [], error, onchanged }: { lists: RotationList[] | null; models?: Model[]; error: string | null; onchanged: () => void } = $props();
  const uid = $props.id();
  // The limit of the import route.
  const MAX_FILE = 8 << 20;
  let input: HTMLInputElement | undefined = $state();
  let file = $state.raw<File | null>(null);
  let name = $state('');
  let source = $state('');
  let imported = $state<RotationList | null>(null);
  let heading: HTMLElement | undefined = $state();
  const submission = new Submission();
  const exportSub = new Submission();
  let expListId = $state('');
  let expModelId = $state('');
  let expBaseSha = $state('');
  let expFormat = $state<LoraFormat>('peft');
  let expDType = $state<LoraDType>('bf16');
  let expRank = $state('64');
  let expArch = $state('');
  let expStatus = $state('');
  let expJobId = $state<string | null>(null);

  const compatibleModels = $derived(models.filter((m) => m.kind === 'safetensors' || m.kind === 'hf'));
  const selectedList = $derived(lists?.find((l) => l.id === expListId) ?? null);
  const selectedModel = $derived(compatibleModels.find((m) => m.id === expModelId) ?? null);
  $effect(() => {
    if (selectedModel?.sha256 && !expBaseSha) expBaseSha = selectedModel.sha256;
  });
  const exportBlockers = $derived([
    ...(!selectedList ? ['Select a rotation list.'] : []),
    ...(!selectedModel ? ['Select a standalone SafeTensors or indexed HF base model.'] : []),
    ...(!/^[a-f0-9]{64}$/.test(expBaseSha.trim()) ? ['Enter the 64-character base SHA-256.'] : []),
    ...(!Number.isInteger(Number(expRank)) || Number(expRank) < 1 || Number(expRank) > 512 ? ['Max rank must be from 1 to 512.'] : []),
  ]);

  async function runDirectExport(event: MouseEvent) {
    if (exportBlockers.length || !selectedList || !selectedModel) return;
    expStatus = '';
    expJobId = null;
    const arch = expArch.trim();
    const req = {
      rotation_list_sha256: selectedList.sha256,
      base_model_id: selectedModel.id,
      base_sha256: expBaseSha.trim(),
      format: expFormat,
      max_rank: Number(expRank),
      dtype: expDType,
      ...(arch ? { architecture: arch } : {}),
    };
    const reply = await exportSub.send(
      `edits.rotation-lora:${selectedList.id}`,
      req,
      (body, key) => api.exportRotationListLora(selectedList.id, body, key.replace(/^conv-/, 'rlora-')),
      event,
    );
    if (!reply) return;
    if (isLoraExportReply(reply)) {
      expStatus = `Exported lossless Rogue LoRA ${reply.id} (${reply.report.tensors.length} tensors, max rank ${reply.report.max_rank_used}). Not release-qualified.`;
    } else {
      expJobId = reply.id;
      expStatus = 'Queued direct Rogue LoRA export on the remote editor.';
    }
    onchanged();
  }
  const blockers = $derived([
    ...(!file ? ['Select a list file.'] : file.size > MAX_FILE ? ['The list file exceeds 8 MiB.'] : []),
    ...(!name.trim() ? ['Enter a name.'] : []),
  ]);

  async function run(event: MouseEvent) {
    if (blockers.length || !file) return;
    imported = null;
    const chosen = file;
    const reply = await submission.send('edits.rotation-import', { file: chosen.name, size: chosen.size, name, source },
      () => api.importRotationList(chosen, name.trim(), source.trim()), event);
    if (!reply) return;
    imported = reply;
    file = null;
    name = source = '';
    if (input) input.value = '';
    onchanged();
  }

  /** The controller refuses a list in use. Confirm shows that reason. */
  async function remove(id: string) {
    await api.removeRotationList(id);
    imported = null;
    onchanged();
  }
</script>

<section class="panel rotation" aria-labelledby="{uid}-h">
  <header><h2 id="{uid}-h" tabindex="-1" bind:this={heading}>Rotation lists</h2><span class="xs muted">{lists?.length ?? 0} lists</span></header>
  <div class="body stack">
    {#if error}<p class="note bad small" role="alert">Could not read rotation lists: {error}</p>{/if}
    {#if lists?.length}
      <div class="table-wrap">
        <table class="data num stackable">
          <caption class="sr-only">Imported rotation lists</caption>
          <thead><tr><th scope="col">Name</th><th scope="col">Pairs</th><th scope="col">Source</th><th scope="col">List SHA-256</th><th scope="col">Imported</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead>
          <tbody>
            {#each lists as l (l.id)}
              <tr>
                <th scope="row" class="break">{l.name}</th>
                <td data-label="Pairs">{l.pairs}</td>
                <td data-label="Source" class="break">{l.source ?? '—'}</td>
                <td data-label="List SHA-256" class="mono" title={l.sha256}>{shortHash(l.sha256)}</td>
                <td data-label="Imported">{formatTime(l.created_at_ms)}</td>
                <td>
                  <Confirm trigger="Delete" triggerLabel="Delete {l.name}" name="Confirm deletion of {l.name}"
                    keep="Keep list" confirm="Delete list" busyLabel="Deleting…" action={() => remove(l.id)} next={() => heading}>
                    This removes the list. You can import its file again.
                  </Confirm>
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
    <details class="disclosure">
      <summary><span class="small t">Import a list file</span></summary>
      <div class="stack body">
        <p class="small muted" id="{uid}-hint">
          Use a brewery.rotation-list.v1 file or a Rogue edits.json, at most 8 MiB. Only 90 degree rotations are accepted.
        </p>
        <div class="grid-2">
          <div class="field">
            <label for="{uid}-file">List file</label>
            <input id="{uid}-file" bind:this={input} class="input" type="file" accept=".json,application/json" aria-describedby="{uid}-hint" onchange={(e) => { file = e.currentTarget.files?.[0] ?? null; }} />
          </div>
          <div class="field">
            <label for="{uid}-name">Name</label>
            <input id="{uid}-name" class="input" bind:value={name} maxlength="200" autocomplete="off" />
          </div>
          <div class="field">
            <label for="{uid}-source">Source <span class="muted">(optional URL or revision)</span></label>
            <input id="{uid}-source" class="input" bind:value={source} maxlength="2048" autocomplete="off" />
          </div>
        </div>
        <Submit {blockers} busy={submission.busy} onclick={run} variant="secondary">Import list</Submit>
        {#if submission.error}<p class="note bad small" role="alert">{submission.error}</p>{/if}
      </div>
    </details>
    {#if lists?.length}
      <details class="disclosure">
        <summary><span class="small t">Export a Rogue list directly as LoRA</span></summary>
        <div class="stack body">
          <p class="small muted">
            Build an exact PEFT and/or GGUF LoRA directly from a stored rotation list and its Library base model without copying shards into scratch. Not release-qualified.
          </p>
          <div class="grid-2">
            <div class="field">
              <label for="{uid}-elist">Rotation list to export</label>
              <select id="{uid}-elist" class="input" bind:value={expListId}>
                <option value="">Select a list</option>
                {#each lists as l (l.id)}<option value={l.id}>{l.name} ({l.pairs} pairs)</option>{/each}
              </select>
            </div>
            <div class="field">
              <label for="{uid}-emodel">Base model</label>
              <select id="{uid}-emodel" class="input" bind:value={expModelId} onchange={() => { expBaseSha = selectedModel?.sha256 ?? ''; }}>
                <option value="">Select SafeTensors or HF model</option>
                {#each compatibleModels as m (m.id)}<option value={m.id}>{m.name ?? m.id} ({m.kind} · {m.host})</option>{/each}
              </select>
            </div>
            <div class="field">
              <label for="{uid}-esha">Base SHA-256</label>
              <input id="{uid}-esha" class="input mono" bind:value={expBaseSha} placeholder="64-character SHA-256" autocomplete="off" />
            </div>
            <div class="field">
              <label for="{uid}-efmt">Format</label>
              <select id="{uid}-efmt" class="input" bind:value={expFormat}>
                <option value="peft">PEFT SafeTensors</option>
                <option value="gguf">GGUF LoRA</option>
                <option value="both">Both (PEFT + GGUF)</option>
              </select>
            </div>
            <div class="field">
              <label for="{uid}-edtype">Storage dtype</label>
              <select id="{uid}-edtype" class="input" bind:value={expDType}>
                <option value="bf16">BF16</option>
                <option value="f16">F16</option>
                <option value="f32">F32</option>
              </select>
            </div>
            <div class="field">
              <label for="{uid}-erank">Max rank</label>
              <input id="{uid}-erank" class="input num" type="number" min="1" max="512" bind:value={expRank} />
            </div>
            <div class="field">
              <label for="{uid}-earch">GGUF architecture <span class="muted">(optional)</span></label>
              <input id="{uid}-earch" class="input mono" bind:value={expArch} placeholder="Auto from config.json" autocomplete="off" />
            </div>
          </div>
          <Submit blockers={exportBlockers} busy={exportSub.busy} onclick={runDirectExport} variant="secondary">Export Rogue LoRA</Submit>
          {#if exportSub.error}<p class="note bad small" role="alert">{exportSub.error}</p>{/if}
          {#if expStatus}
            <p class="small" role="status">
              {expStatus}{#if expJobId} · <JobLink id={expJobId} label="Export job" />{/if}
            </p>
          {/if}
        </div>
      </details>
    {/if}
    <p class="small" role="status">{imported ? `Imported ${imported.name}: ${imported.pairs} pairs.` : ''}</p>
  </div>
</section>

<style>
  .t {
    font-weight: 500;
  }
  .body .body {
    padding-top: var(--s-2);
  }
</style>
