<script lang="ts">
  import { abliterationKinds } from '../lib/abliteration';
  import JobProgress from '../components/JobProgress.svelte';
  import { detailLines, readDetail, summarizeHistory } from '../lib/progress';
  import { brewery } from '../lib/store.svelte';
  import { formatElapsed, formatTime, hostName, isActive, isCancelling, isTerminal, kindLabel, kindTitle, entryLabel, modelLabel, progressText, stateLabel } from '../lib/format';
  import JobState from '../components/JobState.svelte';
  import CancelButton from '../components/CancelButton.svelte';
  import KeyValues from '../components/KeyValues.svelte';
  import JobResult from '../components/results/JobResult.svelte';
  import { obj } from '../lib/reports';
  import { jobFixHint } from '../lib/job-hint';
  import WeightFix from '../components/worker/WeightFix.svelte';
  import { weightFix } from '../lib/worker-settings';
  import { JobReader } from '../lib/job-reader.svelte';
  import LoadError from '../components/LoadError.svelte';
  import { lastQueue, placeText, queuePlaces } from '../lib/queue';
  import { canCloneJob, openWithPrefill, prefillFromJob } from '../lib/job-prefill.svelte';
  import type { JobDetail, JobEvent } from '../lib/types';

  let { id }: { id: string } = $props();

  const summary = $derived(brewery.state?.jobs.find((j) => j.id === id));
  const hosts = $derived(brewery.state?.hosts ?? []);
  const models = $derived(brewery.state?.models ?? []);
  const prompts = $derived(brewery.state?.prompts ?? []);

  // The record is read again when the job changes state, and while it is active.
  const reader = new JobReader(() => ({ id, state: summary?.state }), { follow: 3000 });
  const detail = $derived(reader.detail);
  const error = $derived(reader.error);
  const notFound = $derived(reader.notFound);

  const history = $derived(summarizeHistory(detail?.events ?? []));
  const job = $derived(detail && summary ? { ...detail, ...summary, result: detail.result, events: detail.events } : ((detail ?? summary) as JobDetail | null | undefined));
  const elapsed = $derived(job ? formatElapsed(job.started_at, job.finished_at) : '');
  const hint = $derived(isTerminal(job?.state) && job?.state !== 'succeeded' && !(job && weightFix(job)) ? jobFixHint(job?.error, job?.host, id) : null);
  const hasResult = $derived(!!job?.has_result || (detail?.result !== undefined && detail?.result !== null));
  const place = $derived(queuePlaces(brewery.state?.jobs ?? []).get(id));
  const prompt = $derived(job?.prompt_id ? prompts.find((p) => p.id === job.prompt_id) : null);
  const downloadId = $derived(job?.kind === 'hf_download' && job.state === 'succeeded' ? obj(job.result)?.library_model_id : null);
  const download = $derived(typeof downloadId === 'string' ? models.find((m) => m.id === downloadId) : null);
  const cloneable = $derived(!!job && !notFound && canCloneJob(job.kind));
  function cloneJob() {
    if (!job) return;
    const prefill = prefillFromJob(job);
    if (prefill) openWithPrefill(prefill);
  }

  function eventProgress(event: JobEvent) {
    const pd = readDetail(event.progress_detail);
    const labels = [event.state, stateLabel(event.state)].map((label) => label.toLowerCase());
    const text = pd ? detailLines(pd, event.at).main : progressText(event.progress);
    return text.split(' · ').filter((part) => part && !labels.includes(part.trim().toLowerCase())).join(' · ');
  }
</script>

<div class="stack">
  <p class="small"><a href={lastQueue.hash}>← All jobs</a></p>
  <div class="head">
    <div class="row">
      <!-- Keep the focus target mounted when the loading title changes. -->
      <h1 tabindex="-1">{#if notFound || !job}Job <span class="mono">{id}</span>{:else}{kindTitle(job.kind)}{/if}</h1>
      {#if job && !notFound}<JobState {job} />{/if}
      {#if cloneable}<button type="button" class="btn small" onclick={cloneJob}>Clone / Retry</button>{/if}
    </div>
    {#if job && !notFound}
      <p class="xs muted mono break">{job.id}</p>
      {#if Object.hasOwn(abliterationKinds, job.kind)}
        <a href="#/abliteration?job={encodeURIComponent(job.id)}">Open in Abliteration</a>
      {/if}
    {/if}
  </div>
  {#if notFound || !job}
    {#if notFound}<p class="note bad" role="alert">{error}</p>
    {:else if error}<LoadError text={error} retry={reader.retry} />
    {:else}<p class="muted">Loading…</p>{/if}
  {:else}
    {#if isActive(job.state)}
      <section class="panel">
        <div class="body stack">
          {#if job.state === 'queued' && !isCancelling(job)}
            <p class="small">{placeText(place)}. It starts when the jobs before it end.</p>
          {:else}
            <JobProgress {job} label="Job progress" />
          {/if}
          <div><CancelButton {job} small={false} /></div>
          <p class="xs muted">Results appear here after the job finishes.</p>
        </div>
      </section>
    {/if}

    {#if job.error}<p class="note bad break" role="alert">{job.error}</p>{/if}
    {#if job.state === 'interrupted' || job.state === 'missing'}
      <p class="note warn">The controller lost this job (restart or worker loss). Partial outputs are excluded.</p>
    {/if}
    {#if job.state === 'cancelled'}
      <p class="note warn">This job was cancelled. Partial outputs are excluded.</p>
    {/if}
    {#if isTerminal(job.state)}<WeightFix {job} />{/if}
    {#if hint}
      <p class="small muted break">{hint.text}{#if hint.path}{' '}<code>{hint.path}</code>{/if}{#if hint.href}{' '}<a href={hint.href}>{hint.label}</a>{/if}</p>
    {/if}

    <div class="layout" class:single={!isActive(job.state) && job.state !== 'succeeded' && !hasResult && !download}>
      <!-- A job that ended without a result says so above. An empty panel adds nothing. -->
      {#if isActive(job.state) || job.state === 'succeeded' || hasResult || download}
      <section class="panel" aria-labelledby="res-h">
        <header><h2 id="res-h">Result</h2></header>
        <div class="body">
          {#if download}
            <p class="note info">Verified download: <a href="#/library?entry={encodeURIComponent(download.id)}">View {modelLabel(download)} in Library</a></p>
          {/if}
          {#if job.state === 'succeeded' || hasResult}
            <!-- A record from before the job ended has no result. It does not show that the job has none. -->
            {#if reader.finished}
              <JobResult job={reader.finished} />
            {:else if error}
              <LoadError text="The result could not be loaded: {error}" retry={reader.retry} />
            {:else}
              <p class="muted small">Loading result…</p>
            {/if}
          {:else}
            <p class="muted small">No result yet.</p>
          {/if}
        </div>
      </section>
      {/if}

      <aside class="stack">
        <section class="panel" aria-labelledby="req-h">
          <header><h2 id="req-h">Request</h2></header>
          <div class="body stack">
            <dl class="kv small">
              <dt>Host</dt><dd>{hostName(hosts, job.host)}</dd>
              {#if job.created_at}<dt>Created</dt><dd>{formatTime(job.created_at)}</dd>{/if}
              {#if job.started_at}<dt>Started</dt><dd>{formatTime(job.started_at)}</dd>{/if}
              {#if job.finished_at}<dt>Finished</dt><dd>{formatTime(job.finished_at)}</dd>{/if}
              {#if elapsed}<dt>Run time</dt><dd class="num">{elapsed}</dd>{/if}
              {#if job.updated_at}<dt>Updated</dt><dd>{formatTime(job.updated_at)}</dd>{/if}
              {#if job.requested_host === 'auto'}<dt>Requested</dt><dd>Any pool worker</dd>{/if}
            </dl>
            {#if job.input_ids.length}
              <div>
                <h3 class="h">Inputs</h3>
                <ol class="inputs small">
                  {#each job.input_ids as mid, i (i)}
                    {@const m = models.find((x) => x.id === mid)}
                    <li>
                      {#if m}<a href="#/library?entry={encodeURIComponent(m.id)}">{entryLabel(m, brewery.jobs)}</a>{:else}<span>{entryLabel(m, brewery.jobs)}</span>{/if}
                      {#if m}<span class="xs muted"> · {kindLabel(m.kind)} · {hostName(hosts, m.host)}</span>{:else}<span class="xs muted mono"> {mid}</span>{/if}
                    </li>
                  {/each}
                </ol>
              </div>
            {/if}
            {#if detail && (detail.prompt_text != null || job.prompt_id)}
              <div>
                <h3 class="h">Prompt{detail.prompt_text == null && prompt ? `: ${prompt.name}` : ''}</h3>
                {#if detail.prompt_text != null}
                  <pre class="block">{detail.prompt_text}</pre>
                {:else if prompt}
                  <p class="small muted">Current saved prompt. The text may have changed after this job ran.</p>
                  <pre class="block">{prompt.text}</pre>
                {:else}
                  <p class="small muted">The text used by this job is not available.</p>
                {/if}
              </div>
            {/if}
            {#if job.options && Object.keys(job.options).length}
              <div>
                <h3 class="h">Options</h3>
                <KeyValues data={job.options} />
              </div>
            {/if}
          </div>
        </section>

        {#if detail?.events?.length}
          <section class="panel" aria-labelledby="ev-h">
            <header><h2 id="ev-h">Event log</h2></header>
            <ol class="events">
              {#each history as { event: ev, collapsed }, i (i)}
                {@const progress = eventProgress(ev)}
                <li>
                  <span class="xs muted num">{formatTime(ev.at)}</span>
                  <span class="small"><strong>{stateLabel(ev.state)}</strong>{#if progress}{' · '}{progress}{/if}</span>
                  {#if collapsed}<span class="xs muted">{collapsed} earlier progress update{collapsed === 1 ? '' : 's'} in this phase not listed</span>{/if}
                  {#if ev.error}<span class="xs err break">{ev.error}</span>{/if}
                </li>
              {/each}
            </ol>
          </section>
        {/if}
      </aside>
    </div>
  {/if}
</div>

<style>
  .head {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .layout {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(260px, 340px);
    gap: var(--s-4);
    align-items: start;
  }
  .layout.single {
    grid-template-columns: minmax(0, 720px);
  }
  @media (max-width: 1000px) {
    .layout {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  .h {
    font-size: var(--fs-xs);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-2);
    margin-bottom: 6px;
  }
  .kv {
    display: grid;
    grid-template-columns: max-content minmax(0, 1fr);
    gap: 4px var(--s-3);
    margin: 0;
  }
  .kv dt {
    color: var(--text-2);
  }
  .kv dd {
    margin: 0;
  }
  .inputs {
    margin: 0;
    padding-left: 1.3em;
  }
  .events {
    list-style: none;
    margin: 0;
    padding: var(--s-2) var(--s-4);
    max-height: 360px;
    overflow: auto;
  }
  .events li {
    display: flex;
    flex-direction: column;
    padding: 6px 0;
    border-bottom: 1px solid var(--line);
  }
  .events li:last-child {
    border-bottom: none;
  }
  .err {
    color: var(--bad);
  }
</style>
