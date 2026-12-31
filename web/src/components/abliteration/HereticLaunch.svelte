<script lang="ts">
  import { hereticMemoryWarning } from '../../lib/abliteration';
  import { api, type RunHereticRequest } from '../../lib/api';
  import { fieldError, visibleBlockers, type Blocker } from '../../lib/blockers';
  import { entryLabel, formatTime, shortHash, stateLabel, stateTone } from '../../lib/format';
  import { brewery } from '../../lib/store.svelte';
  import { Submission } from '../../lib/submit.svelte';
  import type { JobSummary } from '../../lib/types';
  import type { ScratchRevision } from '../../lib/weightspace';
  import Badge from '../Badge.svelte';
  import FieldError from '../FieldError.svelte';
  import Submit from '../Submit.svelte';

  let {
    revs,
    hereticJobs,
    onLaunched,
  }: {
    revs: ScratchRevision[];
    hereticJobs: JobSummary[];
    onLaunched: (jobId: string) => void;
  } = $props();

  const uid = $props.id();
  const submission = new Submission();
  const PROFILE_RE = /^[a-z][a-z0-9_-]{0,63}$/;
  const SHA_RE = /^[0-9a-f]{64}$/;

  const models = $derived((brewery.state?.models ?? []).filter((m) => m.kind === 'safetensors' || m.kind === 'hf'));
  const assetModels = $derived((brewery.state?.models ?? []).filter((m) => m.kind === 'assets'));

  type SourceOption = { value: string; parentId: string; sha256: string; label: string; kind: string; bytes?: number };
  const sources = $derived<SourceOption[]>([
    ...revs.map((r) => {
      const parentModel = r.library_model_id
        ? (brewery.state?.models ?? []).find((m) => m.id === r.library_model_id)
        : undefined;
      return {
        value: `scratch:${r.id}`,
        parentId: r.id,
        sha256: r.sha256,
        label: `Scratch ${r.id.slice(0, 8)} · ${r.provenance.method} · ${r.provenance.worker} (${r.kind === 'scratch_indexed_hf' ? 'indexed HF' : 'SafeTensors'})`,
        kind: r.kind,
        bytes: parentModel?.bytes ?? r.gguf?.bytes,
      };
    }),
    ...models.map((m) => ({
      value: `model:${m.id}`,
      parentId: m.id,
      sha256: m.bundle_sha256 ?? '',
      label: `Library ${entryLabel(m, brewery.jobs)} (${m.kind} · ${m.host})`,
      kind: m.kind,
      bytes: m.bytes,
    })),
  ]);

  let sourceValue = $state('');
  let baseSha = $state('');
  let profile = $state('');
  let assetsId = $state('');
  let trials = $state('1');
  let trialIndex = $state('0');
  let seed = $state('0');
  let touched = $state<Record<string, boolean>>({});
  let attempted = $state(false);
  let lastJobId = $state<string | null>(null);

  const selectedSource = $derived(sources.find((s) => s.value === sourceValue) ?? sources[0] ?? null);
  const memWarn = $derived(hereticMemoryWarning(selectedSource?.bytes));

  $effect(() => {
    if (!sourceValue && sources[0]) {
      sourceValue = sources[0].value;
      baseSha = sources[0].sha256;
    }
  });

  function onSourceChange(next: string) {
    sourceValue = next;
    const found = sources.find((s) => s.value === next);
    if (found?.sha256) baseSha = found.sha256;
  }

  const allBlockers = $derived.by<Blocker[]>(() => {
    const out: Blocker[] = [];
    if (!selectedSource) {
      out.push({ text: 'Choose a SafeTensors, indexed HF, or scratch source.', field: 'source' });
    }
    if (!SHA_RE.test(baseSha.trim())) {
      out.push({ text: 'Enter the 64-character lowercase SHA-256 of the base weights or indexed tree.', field: 'baseSha' });
    }
    if (!PROFILE_RE.test(profile.trim())) {
      out.push({ text: 'Enter an offline Heretic profile name (lowercase letter, then a-z, 0-9, _ or -, up to 64 chars).', field: 'profile' });
    }
    const t = Number(trials.trim());
    const ti = Number(trialIndex.trim());
    const s = Number(seed.trim());
    if (!Number.isInteger(t) || t < 1 || t > 64) {
      out.push({ text: 'Trials must be a whole number from 1 to 64.', field: 'trials' });
    }
    if (!Number.isInteger(ti) || ti < 0 || (Number.isInteger(t) && ti >= t)) {
      out.push({ text: 'Trial index must be a whole number from 0 to trials - 1.', field: 'trialIndex' });
    }
    if (!Number.isInteger(s) || s < 0 || s > 4294967295) {
      out.push({ text: 'Seed must be a whole number from 0 to 4294967295.', field: 'seed' });
    }
    return out;
  });

  const shown = $derived(visibleBlockers(allBlockers, touched, attempted));
  const err = (field: string) => fieldError(shown, field);
  const touch = (field: string) => { touched[field] = true; };

  async function launch(event: MouseEvent) {
    attempted = true;
    if (allBlockers.length > 0 || !selectedSource || submission.busy) return;
    const body: RunHereticRequest = {
      parent_id: selectedSource.parentId,
      base_sha256: baseSha.trim(),
      profile: profile.trim(),
      ...(assetsId.trim() ? { assets_id: assetsId.trim() } : {}),
      trials: Number(trials.trim()),
      trial_index: Number(trialIndex.trim()),
      seed: Number(seed.trim()),
    };
    const job = await submission.send(
      'abliteration.heretic',
      body,
      (payload, key) => api.runHeretic(payload, key),
      event,
    );
    if (job?.id) {
      lastJobId = job.id;
      onLaunched(job.id);
    }
  }
</script>

<section class="stack" aria-labelledby="{uid}-h">
  <div class="row">
    <h2 id="{uid}-h">Heretic</h2>
    <Badge tone="muted" label="not release-qualified" />
  </div>
  <p class="small muted">
    Queues a pinned offline Heretic study on an enabled GPU lane and imports the selected trial as a private scratch child. Heretic optimization scores stay separate from held-out Edits checks. Not release-qualified.
  </p>

  <div class="callout" class:warn={memWarn.severity === 'high' || memWarn.severity === 'medium'} role="status">
    <p class="small"><strong>{memWarn.title}</strong></p>
    <p class="small muted">{memWarn.detail}</p>
  </div>

  <div class="grid-2">
    <div class="field">
      <label for="{uid}-source">Source model or scratch revision</label>
      <select
        id="{uid}-source"
        class="input"
        value={selectedSource?.value ?? ''}
        onchange={(e) => onSourceChange(e.currentTarget.value)}
        onblur={() => touch('source')}
        aria-invalid={err('source') ? 'true' : undefined}
        aria-describedby={err('source') ? `${uid}-source-err` : undefined}
      >
        {#if !sources.length}
          <option value="">No SafeTensors, indexed HF, or scratch source available</option>
        {:else}
          {#each sources as s (s.value)}
            <option value={s.value}>{s.label}</option>
          {/each}
        {/if}
      </select>
      <FieldError id="{uid}-source-err" error={err('source')} />
    </div>

    <div class="field">
      <label for="{uid}-profile">Offline Heretic profile</label>
      <input
        id="{uid}-profile"
        class="input mono"
        bind:value={profile}
        placeholder="e.g. noslop-dolly"
        autocomplete="off"
        spellcheck="false"
        onblur={() => touch('profile')}
        aria-invalid={err('profile') ? 'true' : undefined}
        aria-describedby={err('profile') ? `${uid}-profile-err` : `${uid}-profile-hint`}
      />
      <FieldError id="{uid}-profile-err" error={err('profile')} />
      {#if !err('profile')}
        <span class="hint" id="{uid}-profile-hint">Operator-installed offline profile ID (lowercase letters, digits, _ or -).</span>
      {/if}
    </div>

    <div class="field">
      <label for="{uid}-sha">Base SHA-256</label>
      <input
        id="{uid}-sha"
        class="input mono"
        bind:value={baseSha}
        placeholder="64-character lowercase SHA-256"
        autocomplete="off"
        spellcheck="false"
        onblur={() => touch('baseSha')}
        aria-invalid={err('baseSha') ? 'true' : undefined}
        aria-describedby={err('baseSha') ? `${uid}-sha-err` : undefined}
      />
      <FieldError id="{uid}-sha-err" error={err('baseSha')} />
    </div>

    <div class="field">
      <label for="{uid}-assets">Assets model <span class="muted">(optional, SafeTensors only)</span></label>
      <select id="{uid}-assets" class="input" bind:value={assetsId}>
        <option value="">None (indexed inputs supply their own)</option>
        {#each assetModels as m (m.id)}
          <option value={m.id}>{m.name ?? m.id} ({m.host})</option>
        {/each}
      </select>
    </div>
  </div>

  <div class="grid-3">
    <div class="field">
      <label for="{uid}-trials">Trials</label>
      <input
        id="{uid}-trials"
        class="input num"
        inputmode="numeric"
        bind:value={trials}
        onblur={() => touch('trials')}
        aria-invalid={err('trials') ? 'true' : undefined}
        aria-describedby={err('trials') ? `${uid}-trials-err` : undefined}
      />
      <FieldError id="{uid}-trials-err" error={err('trials')} />
    </div>

    <div class="field">
      <label for="{uid}-trial-index">Selected trial index</label>
      <input
        id="{uid}-trial-index"
        class="input num"
        inputmode="numeric"
        bind:value={trialIndex}
        onblur={() => touch('trialIndex')}
        aria-invalid={err('trialIndex') ? 'true' : undefined}
        aria-describedby={err('trialIndex') ? `${uid}-trial-index-err` : undefined}
      />
      <FieldError id="{uid}-trial-index-err" error={err('trialIndex')} />
    </div>

    <div class="field">
      <label for="{uid}-seed">Seed</label>
      <input
        id="{uid}-seed"
        class="input num"
        inputmode="numeric"
        bind:value={seed}
        onblur={() => touch('seed')}
        aria-invalid={err('seed') ? 'true' : undefined}
        aria-describedby={err('seed') ? `${uid}-seed-err` : undefined}
      />
      <FieldError id="{uid}-seed-err" error={err('seed')} />
    </div>
  </div>

  <Submit blockers={allBlockers.map((b) => b.text)} busy={submission.busy} onclick={launch}>
    Start Heretic run
  </Submit>

  {#if submission.error}
    <p class="note bad small break" role="alert">{submission.error}</p>
  {/if}
  {#if lastJobId}
    <p class="note ok small" role="status">
      Queued Heretic job <a class="mono" href="#/abliteration?job={encodeURIComponent(lastJobId)}">{shortHash(lastJobId)}</a>.
    </p>
  {/if}

  {#if hereticJobs.length > 0}
    <div class="table-wrap">
      <table class="data stackable">
        <caption class="small">Recent Heretic runs</caption>
        <thead>
          <tr>
            <th scope="col">Job</th>
            <th scope="col">Profile</th>
            <th scope="col">Trials</th>
            <th scope="col">Status</th>
            <th scope="col">Started</th>
          </tr>
        </thead>
        <tbody>
          {#each hereticJobs.slice(0, 8) as j (j.id)}
            {@const inv = (j.options?.invocation ?? {}) as Record<string, unknown>}
            <tr>
              <th scope="row">
                <a class="mono xs" href="#/abliteration?job={encodeURIComponent(j.id)}">{shortHash(j.id)}</a>
              </th>
              <td data-label="Profile" class="mono xs">{typeof inv.profile === 'string' ? inv.profile : '—'}</td>
              <td data-label="Trials" class="num xs">{typeof inv.trials === 'number' ? inv.trials : '—'}</td>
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
  caption {
    text-align: start;
    font-weight: 500;
  }
</style>
