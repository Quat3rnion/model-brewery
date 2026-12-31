<script lang="ts">
  import { api } from '../../lib/api';
  import { fieldError, visibleBlockers, type Blocker } from '../../lib/blockers';
  import type { ContrastiveLoraRequest, EvaluationSetSummary } from '../../lib/contract.gen';
  import { formatTime, shortHash, stateLabel, stateTone } from '../../lib/format';
  import { readDetail } from '../../lib/progress';
  import { obj } from '../../lib/reports';
  import { Submission } from '../../lib/submit.svelte';
  import type { JobSummary } from '../../lib/types';
  import type { ScratchRevision } from '../../lib/weightspace';
  import Badge from '../Badge.svelte';
  import FieldError from '../FieldError.svelte';
  import Submit from '../Submit.svelte';

  let {
    revs,
    evalSets,
    loraJobs,
    onLaunched,
  }: {
    revs: ScratchRevision[];
    evalSets: EvaluationSetSummary[];
    loraJobs: JobSummary[];
    onLaunched: (jobId: string) => void;
  } = $props();

  const uid = $props.id();
  const submission = new Submission();

  let revId = $state('');
  let evalSet = $state('');
  let rank = $state('16');
  let alpha = $state('32');
  let steps = $state('80');
  let learningRate = $state('0.0001');
  let klBeta = $state('0.1');
  let maxRowsPerSide = $state('64');
  let merge = $state(true);

  let touched = $state<Record<string, boolean>>({});
  let attempted = $state(false);
  let lastJobId = $state<string | null>(null);

  const selectedRev = $derived(revs.find((r) => r.id === revId) ?? revs[0] ?? null);

  $effect(() => {
    if (!revId && revs[0]) revId = revs[0].id;
  });
  $effect(() => {
    if (!evalSet && evalSets[0]) evalSet = evalSets[0].name;
  });

  const allBlockers = $derived.by<Blocker[]>(() => {
    const out: Blocker[] = [];
    if (!selectedRev) {
      out.push({ text: 'Choose a scratch revision.', field: 'revId' });
    }
    if (!evalSet.trim()) {
      out.push({ text: 'Enter a registered evaluation set name.', field: 'evalSet' });
    }
    const r = Number(rank.trim());
    if (!Number.isInteger(r) || r < 4 || r > 64) {
      out.push({ text: 'Rank must be a whole number from 4 to 64.', field: 'rank' });
    }
    const a = Number(alpha.trim());
    if (!Number.isFinite(a) || a < 1 || a > 128) {
      out.push({ text: 'Alpha must be between 1 and 128.', field: 'alpha' });
    }
    const s = Number(steps.trim());
    if (!Number.isInteger(s) || s < 10 || s > 500) {
      out.push({ text: 'Steps must be a whole number from 10 to 500.', field: 'steps' });
    }
    const lr = Number(learningRate.trim());
    if (!Number.isFinite(lr) || lr <= 0 || lr > 1e-2) {
      out.push({ text: 'Learning rate must be greater than 0 and at most 0.01.', field: 'learningRate' });
    }
    const kb = Number(klBeta.trim());
    if (!Number.isFinite(kb) || kb < 0.01 || kb > 10.0) {
      out.push({ text: 'KL beta must be between 0.01 and 10.0.', field: 'klBeta' });
    }
    const rows = Number(maxRowsPerSide.trim());
    if (!Number.isInteger(rows) || rows < 8 || rows > 256) {
      out.push({ text: 'Max rows per side must be a whole number from 8 to 256.', field: 'maxRowsPerSide' });
    }
    return out;
  });

  const shown = $derived(visibleBlockers(allBlockers, touched, attempted));
  const err = (field: string) => fieldError(shown, field);
  const touch = (field: string) => { touched[field] = true; };

  function jobProgressText(job: JobSummary): string {
    const detail = readDetail(job.progress_detail);
    if (detail && detail.total && detail.total > 0) {
      return `Step ${detail.completed}/${detail.total}${detail.phase ? ` · ${detail.phase}` : ''}`;
    }
    if (typeof job.progress === 'string' && job.progress.trim()) return job.progress;
    const p = obj(job.progress);
    if (p && typeof p.message === 'string') return p.message;
    return '—';
  }

  async function launch(event: MouseEvent) {
    attempted = true;
    if (allBlockers.length > 0 || !selectedRev || submission.busy) return;
    const body: ContrastiveLoraRequest = {
      sha256: selectedRev.sha256,
      set: evalSet.trim(),
      rank: Number(rank.trim()),
      alpha: Number(alpha.trim()),
      steps: Number(steps.trim()),
      learning_rate: Number(learningRate.trim()),
      kl_beta: Number(klBeta.trim()),
      max_rows_per_side: Number(maxRowsPerSide.trim()),
      merge,
    };
    const receipt = await submission.send(
      'abliteration.contrastive_lora',
      body,
      (payload, key) => api.runContrastiveLora(selectedRev.id, payload, key),
      event,
    );
    if (receipt?.id) {
      lastJobId = receipt.id;
      onLaunched(receipt.id);
    }
  }
</script>

<section class="stack" aria-labelledby="{uid}-h">
  <div class="row">
    <h2 id="{uid}-h">Contrastive LoRA / DPO</h2>
    <Badge tone="muted" label="not release-qualified" />
  </div>
  <p class="small muted">
    Runs bounded KL-anchored contrastive LoRA / DPO fine-tuning on a scratch parent and merges the adapter into a private BF16 SafeTensors child. Uses the registered <code>fit</code> split only — never reads <code>screen</code> or <code>final_gate</code>. Not release-qualified.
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

      <div class="field">
        <label for="{uid}-set">Evaluation set (fit split only)</label>
        <input
          id="{uid}-set"
          class="input mono"
          list="{uid}-eval-sets"
          bind:value={evalSet}
          placeholder="Registered evaluation set"
          autocomplete="off"
          spellcheck="false"
          onblur={() => touch('evalSet')}
          aria-invalid={err('evalSet') ? 'true' : undefined}
          aria-describedby={err('evalSet') ? `${uid}-set-err` : `${uid}-set-hint`}
        />
        <datalist id="{uid}-eval-sets">
          {#each evalSets as s (s.name)}
            <option value={s.name}></option>
          {/each}
        </datalist>
        <FieldError id="{uid}-set-err" error={err('evalSet')} />
        {#if !err('evalSet')}
          <span class="hint" id="{uid}-set-hint">Strictly uses the tune/fit split; held-out screen and final_gate splits are never read.</span>
        {/if}
      </div>
    </div>

    <div class="grid-3">
      <div class="field">
        <label for="{uid}-rank">Rank (4–64)</label>
        <input
          id="{uid}-rank"
          class="input num"
          inputmode="numeric"
          bind:value={rank}
          onblur={() => touch('rank')}
          aria-invalid={err('rank') ? 'true' : undefined}
          aria-describedby={err('rank') ? `${uid}-rank-err` : undefined}
        />
        <FieldError id="{uid}-rank-err" error={err('rank')} />
      </div>

      <div class="field">
        <label for="{uid}-alpha">Alpha (1–128)</label>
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

      <div class="field">
        <label for="{uid}-steps">Steps (10–500)</label>
        <input
          id="{uid}-steps"
          class="input num"
          inputmode="numeric"
          bind:value={steps}
          onblur={() => touch('steps')}
          aria-invalid={err('steps') ? 'true' : undefined}
          aria-describedby={err('steps') ? `${uid}-steps-err` : undefined}
        />
        <FieldError id="{uid}-steps-err" error={err('steps')} />
      </div>

      <div class="field">
        <label for="{uid}-lr">Learning rate (0, 0.01]</label>
        <input
          id="{uid}-lr"
          class="input num"
          inputmode="decimal"
          bind:value={learningRate}
          onblur={() => touch('learningRate')}
          aria-invalid={err('learningRate') ? 'true' : undefined}
          aria-describedby={err('learningRate') ? `${uid}-lr-err` : undefined}
        />
        <FieldError id="{uid}-lr-err" error={err('learningRate')} />
      </div>

      <div class="field">
        <label for="{uid}-kl">KL beta (0.01–10.0)</label>
        <input
          id="{uid}-kl"
          class="input num"
          inputmode="decimal"
          bind:value={klBeta}
          onblur={() => touch('klBeta')}
          aria-invalid={err('klBeta') ? 'true' : undefined}
          aria-describedby={err('klBeta') ? `${uid}-kl-err` : undefined}
        />
        <FieldError id="{uid}-kl-err" error={err('klBeta')} />
      </div>

      <div class="field">
        <label for="{uid}-rows">Max rows per side (8–256)</label>
        <input
          id="{uid}-rows"
          class="input num"
          inputmode="numeric"
          bind:value={maxRowsPerSide}
          onblur={() => touch('maxRowsPerSide')}
          aria-invalid={err('maxRowsPerSide') ? 'true' : undefined}
          aria-describedby={err('maxRowsPerSide') ? `${uid}-rows-err` : undefined}
        />
        <FieldError id="{uid}-rows-err" error={err('maxRowsPerSide')} />
      </div>
    </div>

    <label class="chk">
      <input type="checkbox" bind:checked={merge} />
      Merge LoRA adapter into BF16 SafeTensors child
    </label>

    <Submit blockers={allBlockers.map((b) => b.text)} busy={submission.busy} onclick={launch}>
      Start Contrastive LoRA / DPO
    </Submit>

    {#if submission.error}
      <p class="note bad small break" role="alert">{submission.error}</p>
    {/if}
    {#if lastJobId}
      <p class="note ok small" role="status">
        Queued Contrastive LoRA job <a class="mono" href="#/abliteration?job={encodeURIComponent(lastJobId)}">{shortHash(lastJobId)}</a>. Not release-qualified.
      </p>
    {/if}
  {/if}

  {#if loraJobs.length > 0}
    <div class="table-wrap">
      <table class="data stackable">
        <caption class="small">Contrastive LoRA / DPO runs</caption>
        <thead>
          <tr>
            <th scope="col">Job</th>
            <th scope="col">Set</th>
            <th scope="col">Progress</th>
            <th scope="col">Status</th>
            <th scope="col">Started</th>
          </tr>
        </thead>
        <tbody>
          {#each loraJobs.slice(0, 8) as j (j.id)}
            <tr>
              <th scope="row">
                <a class="mono xs" href="#/abliteration?job={encodeURIComponent(j.id)}">{shortHash(j.id)}</a>
              </th>
              <td data-label="Set" class="mono xs">{typeof j.options?.set === 'string' ? j.options.set : '—'}</td>
              <td data-label="Progress" class="xs num">{jobProgressText(j)}</td>
              <td data-label="Status"><Badge tone={stateTone(j.state)} label={stateLabel(j.state)} /></td>
              <td data-label="Started" class="num xs">{typeof j.started_at === 'number' ? formatTime(j.started_at) : '—'}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/if}
</section>

<style>
  .chk {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-height: 32px;
    font-size: var(--fs-sm);
    cursor: pointer;
  }
  caption {
    text-align: start;
    font-weight: 500;
  }
</style>
