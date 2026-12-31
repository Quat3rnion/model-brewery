<script lang="ts">
  import JobProgress from '../components/JobProgress.svelte';
  import { brewery } from '../lib/store.svelte';
  import { route } from '../lib/route.svelte';
  import { endedAt, entryLabel, hostName, isActive, isCancelling, kindTitle, formatTime, progressText, shortHash } from '../lib/format';
  import { filterHash, hasFailed, inGroup, lastQueue, matchesFilter, placeText, queueOrder, queuePlaces, readFilter, type Group, type JobFilter } from '../lib/queue';
  import { canCloneJob, openWithPrefill, prefillFromJob } from '../lib/job-prefill.svelte';
  import type { JobSummary } from '../lib/types';
  import { idPrefix, mergeJobs } from '../lib/history';
  import { JobHistory } from '../lib/job-history.svelte';
  import LoadError from '../components/LoadError.svelte';
  import OlderJobs from '../components/OlderJobs.svelte';
  import JobState from '../components/JobState.svelte';
  import CancelButton from '../components/CancelButton.svelte';

  const hosts = $derived(brewery.state?.hosts ?? []);
  const models = $derived(brewery.state?.models ?? []);
  // The filters are in the address, so Back and a reload keep them.
  const filter = $derived(readFilter(new URLSearchParams(route.hash.split('?')[1])));
  const set = (change: Partial<JobFilter>) => route.replaceQuery(filterHash({ ...filter, ...change }));
  $effect(() => { lastQueue.hash = filterHash(filter); });
  const filtered = $derived(!!(filter.kind || filter.host || filter.q || filter.show !== 'all'));

  // Older jobs come in pages from the controller, with the same filters. It has
  // no text filter, but it finds a job by the start of its ID.
  const history = new JobHistory(() => filter.show === 'active' ? []
    : [{ state: filter.show === 'failed' ? 'failed' : 'ended', kind: filter.kind, host: filter.host }],
  { limit: 200, auto: () => !!(filter.kind || filter.host || filter.show === 'failed') });
  const prefix = $derived(idPrefix(filter.q));
  let debouncedPrefix = $state(idPrefix(readFilter(new URLSearchParams(route.hash.split('?')[1])).q));
  $effect(() => {
    const next = prefix;
    if (!next) {
      debouncedPrefix = '';
      return;
    }
    if (next === debouncedPrefix) return;
    const timer = window.setTimeout(() => { debouncedPrefix = next; }, 200);
    return () => window.clearTimeout(timer);
  });
  const byId = new JobHistory(() => debouncedPrefix ? [{ prefix: debouncedPrefix }] : []);
  const jobs = $derived(mergeJobs(history.jobs, byId.rows));
  const reading = $derived(history.busy || byId.busy);

  // Kinds and hosts of older jobs are not known, so offer each one.
  const kinds = $derived([...new Set([...jobs.map((j) => j.kind), ...(brewery.hasOlder ? Object.keys(brewery.state?.capabilities ?? {}) : []), ...(filter.kind ? [filter.kind] : [])])].sort((a, b) => kindTitle(a).localeCompare(kindTitle(b))));
  const usedHosts = $derived([...new Set([...jobs.map((j) => j.host ?? ''), ...(brewery.hasOlder ? hosts.map((h) => h.id) : []), filter.host])].filter(Boolean)
    .sort((a, b) => hostName(hosts, a).localeCompare(hostName(hosts, b))));
  const modelById = $derived(new Map(models.map((m) => [m.id, m])));
  const inputs = (job: JobSummary) => job.input_ids.map((id) => entryLabel(modelById.get(id), brewery.jobs)).join(' · ');
  const matching = $derived(jobs.filter((job) => matchesFilter(job, filter, (j) => `${hostName(hosts, j.host)} ${inputs(j)}`)));
  const ordered = $derived(queueOrder(matching.filter((job) => inGroup(job, filter.show))));
  const places = $derived(queuePlaces(brewery.state?.jobs ?? []));
  const groupCounts = $derived.by(() => {
    let active = 0;
    let failed = 0;
    let ended = 0;
    for (const job of matching) {
      if (isActive(job.state)) active += 1;
      else {
        ended += 1;
        if (hasFailed(job)) failed += 1;
      }
    }
    return { all: matching.length, active, failed, ended };
  });
  const activeTotal = $derived.by(() => {
    let n = 0;
    for (const job of jobs) if (isActive(job.state)) n += 1;
    return n;
  });
  const total = $derived(activeTotal + (brewery.state?.ended_jobs_total ?? 0));
  /** Jobs of a group. `more` means that older jobs which are not on this page can match too. */
  function count(group: Group): { n: number; more: boolean } {
    const n = groupCounts[group];
    if (!brewery.hasOlder || group === 'active') return { n, more: false };
    if (group !== 'failed' && !filter.kind && !filter.host && !filter.q) return { n: group === 'all' ? total : brewery.state!.ended_jobs_total!, more: false };
    const read = !history.hasMore && !history.error && (filter.show === 'failed' ? group === 'failed' : filter.show !== 'active');
    return { n, more: !read };
  }
  function cloneJob(job: JobSummary) {
    const prefill = prefillFromJob(brewery.details[job.id] ?? job);
    if (prefill) openWithPrefill(prefill);
  }
  let shownOlder = $state(false);
  let shown = new Set<string>();
  const firstNew = () => document.getElementById(`queue-job-${ordered.find((job) => !shown.has(job.id))?.id ?? ordered.at(-1)?.id}`);
  const groups = [['all', 'All'], ['active', 'Active'], ['failed', 'Failed'], ['ended', 'Ended']] as const;
  const jobLink = (id: string) => () => document.getElementById(`queue-job-${id}`);
</script>

<div class="stack">
  <div class="head">
    <h1 tabindex="-1">Jobs</h1>
    <p class="muted small">One queue for all hosts. Jobs run one at a time, except conversions on pool workers, which run in parallel with one per worker. The controller keeps the queue; closing this tab does not stop a job.</p>
  </div>

  <div class="row filters">
    <div class="tabs" role="group" aria-label="Show jobs">
      {#each groups as [group, label] (group)}
        {@const { n, more } = count(group)}
        <button type="button" class="btn small {filter.show === group ? 'on' : 'ghost'}" aria-pressed={filter.show === group} onclick={() => set({ show: group })}>
          {label} <span class="num muted">{n.toLocaleString()}{#if more}<span aria-hidden="true">+</span><span class="sr-only"> or more</span>{/if}</span>
        </button>
      {/each}
    </div>
    <div class="row pick" role="search" aria-label="Filter jobs">
      <input class="input" type="search" aria-label="Filter jobs by name, ID or error" placeholder="Name, ID or error" autocomplete="off" spellcheck="false"
        value={filter.q} oninput={(e) => set({ q: e.currentTarget.value })} />
      <select class="input" aria-label="Job kind" value={filter.kind} onchange={(e) => set({ kind: e.currentTarget.value })}>
        <option value="">All kinds</option>
        {#each kinds as jobKind (jobKind)}
          <option value={jobKind}>{kindTitle(jobKind)}</option>
        {/each}
      </select>
      <select class="input" aria-label="Host" value={filter.host} onchange={(e) => set({ host: e.currentTarget.value })}>
        <option value="">All hosts</option>
        {#each usedHosts as id (id)}
          <option value={id}>{hostName(hosts, id)}</option>
        {/each}
      </select>
    </div>
  </div>
  <p class="sr-only" aria-live="polite">{reading ? 'Reading older jobs.' : filtered || shownOlder ? `${ordered.length} of ${total || jobs.length} jobs shown.` : ''}</p>
  {#if brewery.hasOlder}
    <div class="xs muted">
      <p>Showing {ordered.length.toLocaleString()} of {total.toLocaleString()} jobs. Ended jobs stay on the controller.</p>
      {#if filter.q && filter.show !== 'active' && history.hasMore}
        <p>The text filter covers only the {jobs.length.toLocaleString()} jobs that this page has read. {prefix ? 'An ID also finds older jobs.' : 'To find an older job, type the start of its ID, or read more jobs.'}</p>
      {/if}
    </div>
  {/if}

  {#if ordered.length === 0}
    <div class="empty panel">
      {#if reading}<p>Reading older jobs…</p>
      {:else if jobs.length || brewery.hasOlder}
        <p>{history.hasMore || history.error ? 'No job that this page has read matches these filters.' : 'No job matches these filters.'}</p>
        <button type="button" class="btn small" onclick={() => { route.replaceQuery('#/queue'); document.querySelector<HTMLElement>('main h1')?.focus(); }}>Show all jobs</button>
      {:else}No jobs yet. Start one from Transfers, Compare, Convert or Evaluate.{/if}
    </div>
  {:else}
    <ol class="jobs">
      {#each ordered as job (job.id)}
        {@const problemId = job.error ? `queue-error-${encodeURIComponent(job.id)}` : undefined}
        {@const waiting = job.state === 'queued' && !isCancelling(job)}
        <li class="panel job" class:running={job.state === 'running'} class:done={!isActive(job.state)}>
          <div class="main">
            <div class="row">
              <a class="title break" id="queue-job-{job.id}" href="#/jobs/{encodeURIComponent(job.id)}" aria-describedby={problemId}>
                {#if job.input_ids.length}{inputs(job)} <span class="xs muted">· {kindTitle(job.kind)}</span>
                {:else}{kindTitle(job.kind)}{/if}
                <span class="xs muted mono" title={job.id}>{shortHash(job.id)}</span>
              </a>
              <JobState {job} />
            </div>
            <p class="xs muted break">
              {hostName(hosts, job.host)}{#if job.requested_host === 'auto' && job.host && job.host !== 'auto'}{' '}(assigned from pool){/if}{#if isActive(job.state) && job.created_at}{' · Created '}{formatTime(job.created_at)}{:else if endedAt(job)}{' · Ended '}{formatTime(endedAt(job))}{/if}
            </p>
            {#if waiting}
              <!-- Text only: a bar would look like work that is done. -->
              <p class="xs break"><strong>{placeText(places.get(job.id))}</strong>{#if progressText(job.progress ?? null)}<span class="muted">{' · '}{progressText(job.progress ?? null)}</span>{/if}</p>
            {:else if isActive(job.state)}
              <JobProgress {job} label="Progress of job {job.id}" />
            {/if}
            {#if job.error}<p class="xs err break" id={problemId}>{job.error}</p>{/if}
          </div>
          {#if isActive(job.state)}
            <div class="side"><CancelButton {job} next={jobLink(job.id)} /></div>
          {:else if canCloneJob(job.kind)}
            <div class="side"><button type="button" class="btn ghost small" aria-label="Clone {kindTitle(job.kind)} {shortHash(job.id)}" onclick={() => cloneJob(job)}>Clone</button></div>
          {/if}
        </li>
      {/each}
    </ol>
  {/if}
  {#if byId.error}<LoadError text="The job ID could not be looked up: {byId.error}" retry={byId.more} />{/if}
  <OlderJobs {history} onmore={() => { shownOlder = true; shown = new Set(ordered.map((job) => job.id)); }} next={firstNew} />
</div>

<style>
  .head {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .tabs {
    display: flex;
    gap: 4px;
  }
  .filters {
    justify-content: space-between;
    gap: var(--s-3);
  }
  .pick .input {
    width: auto;
    min-height: 32px;
    max-width: 220px;
  }
  .empty {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: var(--s-3);
  }
  .btn.on {
    background: var(--accent-soft);
    border-color: var(--accent);
  }
  .jobs {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--s-2);
  }
  .job {
    display: flex;
    gap: var(--s-4);
    align-items: flex-start;
    justify-content: space-between;
    padding: var(--s-3) var(--s-4);
  }
  .job.running {
    border-color: color-mix(in srgb, var(--info) 45%, var(--line));
  }
  /* Finished jobs are history: lighter rows than the active cards. */
  .job.done {
    background: transparent;
    padding-top: var(--s-2);
    padding-bottom: var(--s-2);
  }
  .main {
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
    flex: 1;
  }
  .title {
    font-weight: 600;
    color: var(--text);
    text-decoration: none;
  }
  .title:hover {
    text-decoration: underline;
  }
  .side {
    display: flex;
    align-items: center;
    gap: var(--s-2);
    flex-wrap: wrap;
    justify-content: flex-end;
  }
  .err {
    color: var(--bad);
  }
  @media (max-width: 560px) {
    .tabs {
      flex-wrap: wrap;
    }
    .pick {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      width: 100%;
    }
    .pick .input {
      width: 100%;
      max-width: none;
    }
    .pick input {
      grid-column: 1 / -1;
    }
    .job {
      flex-direction: column;
    }
    .side {
      justify-content: flex-start;
    }
  }
</style>
