<script lang="ts">
  import JobProgress from '../components/JobProgress.svelte';
  import { brewery } from '../lib/store.svelte';
  import { route } from '../lib/route.svelte';
  import { endedAt, entryLabel, hostName, isActive, isCancelling, kindTitle, formatTime, progressText, shortHash } from '../lib/format';
  import { filterHash, inGroup, lastQueue, matchesFilter, placeText, queueOrder, queuePlaces, readFilter, type JobFilter } from '../lib/queue';
  import type { JobSummary } from '../lib/types';
  import JobState from '../components/JobState.svelte';
  import CancelButton from '../components/CancelButton.svelte';

  const jobs = $derived(brewery.state?.jobs ?? []);
  const hosts = $derived(brewery.state?.hosts ?? []);
  const models = $derived(brewery.state?.models ?? []);
  // The filters are in the address, so Back and a reload keep them.
  const filter = $derived(readFilter(new URLSearchParams(route.hash.split('?')[1])));
  const set = (change: Partial<JobFilter>) => route.replaceQuery(filterHash({ ...filter, ...change }));
  $effect(() => { lastQueue.hash = filterHash(filter); });
  const filtered = $derived(!!(filter.kind || filter.host || filter.q || filter.show !== 'all'));

  const kinds = $derived([...new Set([...jobs.map((j) => j.kind), ...(filter.kind ? [filter.kind] : [])])].sort((a, b) => kindTitle(a).localeCompare(kindTitle(b))));
  const usedHosts = $derived([...new Set([...jobs.map((j) => j.host ?? ''), filter.host])].filter(Boolean)
    .sort((a, b) => hostName(hosts, a).localeCompare(hostName(hosts, b))));
  const inputs = (job: JobSummary) => job.input_ids.map((id) => entryLabel(models.find((m) => m.id === id), jobs)).join(' · ');
  const matching = $derived(jobs.filter((job) => matchesFilter(job, filter, (j) => `${hostName(hosts, j.host)} ${inputs(j)}`)));
  const ordered = $derived(queueOrder(matching.filter((job) => inGroup(job, filter.show))));
  const places = $derived(queuePlaces(jobs));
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
        <button type="button" class="btn small {filter.show === group ? 'on' : 'ghost'}" aria-pressed={filter.show === group} onclick={() => set({ show: group })}>
          {label} <span class="num muted">{matching.filter((job) => inGroup(job, group)).length}</span>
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
  <p class="sr-only" aria-live="polite">{filtered ? `${ordered.length} of ${jobs.length} jobs shown.` : ''}</p>

  {#if ordered.length === 0}
    <div class="empty panel">
      {#if jobs.length}
        <p>No job matches these filters.</p>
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
          {#if isActive(job.state)}<div class="side"><CancelButton {job} next={jobLink(job.id)} /></div>{/if}
        </li>
      {/each}
    </ol>
  {/if}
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
