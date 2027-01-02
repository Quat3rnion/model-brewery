<script lang="ts">
  import { release } from './lib/release.svelte';
  import { live } from './lib/live.svelte';
  import { onMount, tick, type Component } from 'svelte';
  import { errorText } from './lib/api';
  import { brewery } from './lib/store.svelte';
  import { hashParam, route, VIEWS, type View } from './lib/route.svelte';
  import { isActive, kindTitle, shortHash } from './lib/format';
  import { Outcomes, outcomeText } from './lib/outcomes';
  import { theme, type ThemePref } from './lib/theme.svelte';
  import ActiveJob from './components/ActiveJob.svelte';
  type LoadableView = Exclude<View, 'not-found'>;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  type ViewComponent = Component<any>;
  const VIEW_LOADERS: Record<LoadableView, () => Promise<{ default: ViewComponent }>> = {
    library: () => import('./views/Library.svelte'),
    queue: () => import('./views/Queue.svelte'),
    job: () => import('./views/JobView.svelte'),
    transfers: () => import('./views/Transfers.svelte'),
    compare: () => import('./views/Compare.svelte'),
    convert: () => import('./views/Convert.svelte'),
    flows: () => import('./views/Flows.svelte'),
    evaluate: () => import('./views/Evaluate.svelte'),
    benchmarks: () => import('./views/Benchmarks.svelte'),
    calibration: () => import('./views/Calibration.svelte'),
    labels: () => import('./views/Labels.svelte'),
    settings: () => import('./views/Settings.svelte'),
    profiles: () => import('./views/Profiles.svelte'),
    weights: () => import('./views/Weights.svelte'),
    trace: () => import('./views/Trace.svelte'),
    edits: () => import('./views/Edits.svelte'),
    crosscoder: () => import('./views/Crosscoder.svelte'),
    abliteration: () => import('./views/Abliteration.svelte'),
    agent: () => import('./views/Agent.svelte'),
    live: () => import('./views/LiveWeights.svelte'),
    findings: () => import('./views/Findings.svelte'),
  };

  let loadedViews = $state.raw<Partial<Record<LoadableView, ViewComponent>>>({});
  let viewError = $state<{ view: LoadableView; message: string } | null>(null);
  const loadingViews = new Map<LoadableView, Promise<void>>();

  function loadView(view: LoadableView) {
    if (loadedViews[view] || loadingViews.has(view)) return;
    if (viewError?.view === view) viewError = null;
    const pending = VIEW_LOADERS[view]()
      .then(
        (mod) => {
          loadedViews = { ...loadedViews, [view]: mod.default };
          if (viewError?.view === view) viewError = null;
        },
        (err) => {
          viewError = { view, message: errorText(err) };
        },
      )
      .finally(() => {
        loadingViews.delete(view);
      });
    loadingViews.set(view, pending);
  }

  $effect(() => {
    if (route.view !== 'not-found') loadView(route.view);
  });

  const activeView = $derived(
    route.view !== 'not-found' ? (loadedViews[route.view] ?? null) : null,
  );
  const activeViewError = $derived(
    route.view !== 'not-found' && viewError?.view === route.view ? viewError.message : null,
  );
  const viewReady = $derived(
    !!brewery.state && (route.view === 'not-found' || !!activeView || !!activeViewError),
  );

  onMount(() => {
    brewery.start();
    live.start();
  });

  const jobs = $derived(brewery.state?.jobs ?? []);
  const runningJobs = $derived(jobs.filter((j) => j.state === 'running'));
  const running = $derived(runningJobs[0]);
  const queued = $derived(jobs.filter((j) => j.state === 'queued').length);
  const activeCount = $derived(jobs.filter((j) => isActive(j.state)).length);

  let main: HTMLElement | undefined = $state();
  // Say when a job ends, on each view.
  const outcomes = new Outcomes();
  let outcome = $state('');
  $effect(() => {
    if (!brewery.state) return;
    const text = outcomeText(outcomes.observe(jobs));
    if (text) outcome = text;
  });

  // Links with their own focus target in the view: settings sections and one Library entry.
  const ownsFocus = () =>
    (route.view === 'library' && !!hashParam(route.hash, 'entry')) ||
    (route.view === 'settings' &&
      ['#/settings/infrastructure', '#/settings/evaluation'].includes(route.hash.split('?')[0]));
  let seen = { entry: route.entry, place: `${route.view} ${route.jobId}` };
  let pendingFocus: { entry: string; moved: boolean; left: ReturnType<typeof route.left> } | null =
    null;
  $effect(() => {
    // Move focus to the new view for keyboard and screen reader users. Back
    // and Forward return to the scroll position and the link that was followed.
    const next = { entry: route.entry, place: `${route.view} ${route.jobId}` };
    if (next.entry !== seen.entry) {
      const moved = next.place !== seen.place;
      seen = next;
      pendingFocus =
        moved && ownsFocus() ? null : { entry: next.entry, moved, left: route.left(next.entry) };
    }
    if (!pendingFocus || !viewReady) return;
    const target = pendingFocus;
    pendingFocus = null;
    const visit = route.capture();
    void tick().then(() => {
      if (!visit.current()) return;
      const heading = main?.querySelector<HTMLElement>('h1');
      const link =
        target.moved && target.left?.link
          ? main?.querySelector<HTMLElement>(`a[href="${CSS.escape(target.left.link)}"]`)
          : null;
      if (target.moved) (link || heading)?.focus({ preventScroll: true });
      if (target.moved || target.left) window.scrollTo(0, target.left?.y ?? 0);
      // The rows above can have changed. Keep the followed link in its place.
      if (link && target.left)
        window.scrollBy(0, link.getBoundingClientRect().top - target.left.top);
    });
  });

  const themes: { id: ThemePref; label: string }[] = [
    { id: 'system', label: 'System theme' },
    { id: 'dark', label: 'Dark theme' },
    { id: 'light', label: 'Light theme' },
  ];

  // Labels show the preset of the job that made an entry, and Library shows if a
  // job applied an edit. That job can be older than the snapshot.
  $effect(() =>
    brewery.want(
      (brewery.state?.models ?? [])
        .filter((m) => m.job_id && (m.kind === 'gguf' || m.host === 'backend-hf'))
        .map((m) => m.job_id),
    ),
  );

  // The kind and the short ID tell several open job tabs apart.
  const jobTitle = $derived.by(() => {
    const job =
      brewery.jobs.find((j) => j.id === route.jobId) ?? brewery.details[route.jobId ?? ''];
    return `${job ? kindTitle(job.kind) : 'Job'} ${shortHash(route.jobId)}`;
  });
  $effect(() => {
    const label =
      VIEWS.find((v) => v.id === route.view)?.label ??
      (route.view === 'profiles'
        ? 'Profiles'
        : route.view === 'weights'
          ? 'Weight edits'
          : route.view === 'crosscoder'
            ? 'Crosscoder diff'
            : route.view === 'labels'
              ? 'Label answers'
              : route.view === 'not-found'
                ? 'Not found'
                : jobTitle);
    document.title = `${running ? '▶ ' : ''}${label} · Model Brewery`;
  });
</script>

<a
  class="skip"
  href="#main"
  onclick={(event) => {
    event.preventDefault();
    main?.focus();
  }}
>
  Skip to content
</a>
<header class="top">
  <div class="brand">
    <span class="mark" aria-hidden="true"></span>
    <div>
      <span class="name" translate="no">Model Brewery</span>
      <p class="qualification xs muted">This workbench is not release-qualified.</p>
    </div>
  </div>
  <nav aria-label="Sections">
    <ul class="seg">
      {#each VIEWS as v (v.id)}
        <li>
          <a
            href="#/{v.id}"
            aria-current={route.view === v.id ||
            (v.id === 'queue' && route.view === 'job') ||
            (v.id === 'convert' && route.view === 'profiles') ||
            (v.id === 'library' && route.view === 'weights') ||
            (v.id === 'edits' && route.view === 'crosscoder') ||
            (v.id === 'calibration' && route.view === 'labels')
              ? 'page'
              : undefined}
          >
            {v.label}{#if v.id === 'queue' && activeCount}<span
                class="count num"
                aria-label="{activeCount} active"
              >
                {activeCount}
              </span>{/if}
          </a>
        </li>
      {/each}
    </ul>
  </nav>
  <div class="controls">
    <div class="conn c-{brewery.connection}" role="status" aria-live="polite">
      <span class="cdot" aria-hidden="true"></span>
      {#if brewery.connection === 'live'}<span aria-label="Controller connected">Connected</span>
      {:else if brewery.lastError}<span aria-label="Controller disconnected. Retrying.">
          Retrying
        </span>
        {#if brewery.lastUpdated}<span class="xs num">
            Last update {brewery.lastUpdated.toLocaleTimeString()}
          </span>{/if}
      {:else}<span aria-label="Connecting to controller">Connecting</span>{/if}
    </div>
    <fieldset class="seg theme">
      <legend class="sr-only">Theme</legend>
      {#each themes as t (t.id)}
        <label class:on={theme.pref === t.id} title={t.label}>
          <input
            type="radio"
            name="theme"
            value={t.id}
            checked={theme.pref === t.id}
            onchange={() => theme.set(t.id)}
            aria-label={t.label}
          />
          <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
            {#if t.id === 'system'}
              <rect
                x="2"
                y="3"
                width="12"
                height="8"
                rx="1.5"
                fill="none"
                stroke="currentColor"
                stroke-width="1.4"
              />
              <path
                d="M5.5 13.5h5"
                stroke="currentColor"
                stroke-width="1.4"
                stroke-linecap="round"
              />
            {:else if t.id === 'dark'}
              <path
                d="M13 9.6A5.5 5.5 0 0 1 6.4 3a5.5 5.5 0 1 0 6.6 6.6Z"
                fill="none"
                stroke="currentColor"
                stroke-width="1.4"
                stroke-linejoin="round"
              />
            {:else}
              <circle cx="8" cy="8" r="2.8" fill="none" stroke="currentColor" stroke-width="1.4" />
              <path
                d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M3.4 12.6l1.1-1.1M11.5 4.5l1.1-1.1"
                stroke="currentColor"
                stroke-width="1.4"
                stroke-linecap="round"
              />
            {/if}
          </svg>
        </label>
      {/each}
    </fieldset>
  </div>
</header>
<p class="sr-only" role="status">{outcome}</p>

{#if brewery.state && brewery.connection === 'retrying'}
  <!-- Pinned, so old values never look current on a scrolled page. -->
  <div class="stale" role="alert">
    <p>
      <strong>The controller disconnected.</strong> This page shows the state from {brewery.lastUpdated?.toLocaleTimeString()}
      and tries to connect again. Jobs continue on the controller.
    </p>
    {#if brewery.lastError}<p class="xs break">{brewery.lastError}</p>{/if}
  </div>
{/if}

{#if release.current}
  {@const r = release.current}
  <section class="release" aria-labelledby="release-h" role="status">
    <h2 id="release-h">The controller accepts no new work</h2>
    <p class="small break">
      {#if r.state === 'rollback_failed'}A release update failed, and the controller could not
        return to the earlier release. An operator must repair it on the controller host.
      {:else}A release update is in progress. Running jobs continue, and you can cancel them. New
        requests are refused until the update ends.{/if}
    </p>
    <p class="xs muted break">
      State: {r.label}{#if r.release}{' · '}Release {r.release}{/if}{#if r.message}{' · '}{r.message}{/if}
    </p>
  </section>
{/if}

{#if runningJobs.length || queued}
  <ActiveJob jobs={runningJobs} {queued} />
{/if}

<main id="main" tabindex="-1" bind:this={main}>
  {#if !brewery.state}
    <div class="boot">
      {#if brewery.lastError}
        <h1 tabindex="-1">Controller not reachable</h1>
        <p class="muted">
          Start the controller (default <code>127.0.0.1:4141</code>). This page connects again
          automatically.
        </p>
        <p class="muted small break">{brewery.lastError}</p>
      {:else}
        <h1 tabindex="-1">Loading workbench…</h1>
      {/if}
    </div>
  {:else if route.view === 'not-found' || (route.view === 'job' && !route.jobId)}
    <div class="stack">
      <h1 tabindex="-1">Not found</h1>
      <p>This page does not exist. <a href="#/library">Open Library</a>.</p>
    </div>
  {:else if activeViewError}
    <div class="stack">
      <h1 tabindex="-1">Could not load view</h1>
      <p class="note bad" role="alert">{activeViewError}</p>
      <div>
        <button
          type="button"
          class="btn small"
          onclick={() => {
            if (route.view !== 'not-found') loadView(route.view);
          }}
        >
          Retry
        </button>
      </div>
    </div>
  {:else if activeView}
    {@const ActiveView = activeView}
    <svelte:boundary>
      {#if route.view === 'job' && route.jobId}
        <ActiveView id={route.jobId} />
      {:else}
        <ActiveView />
      {/if}
      {#snippet failed(err, reset)}
        <div class="stack">
          <h1 tabindex="-1">View error</h1>
          <p class="note bad" role="alert">{errorText(err)}</p>
          <div><button type="button" class="btn small" onclick={reset}>Retry</button></div>
        </div>
      {/snippet}
    </svelte:boundary>
  {:else}
    <div class="boot">
      <p class="muted small" role="status">Loading view…</p>
    </div>
  {/if}
</main>

<style>
  .skip {
    position: absolute;
    left: var(--s-3);
    top: -100px;
    z-index: 20;
    padding: var(--s-2) var(--s-3);
    background: var(--accent);
    color: var(--accent-text);
    border-radius: var(--r-md);
    font-weight: 600;
  }
  .skip:focus-visible {
    top: var(--s-2);
  }
  .release {
    display: flex;
    flex-direction: column;
    gap: var(--s-1);
    padding: var(--s-3) var(--s-5);
    background: linear-gradient(var(--warn-bg), var(--warn-bg)), var(--surface);
    border-bottom: 1px solid var(--warn-line);
  }
  @media (max-width: 760px) {
    .release {
      padding-inline: var(--s-3);
    }
  }
  /* Chrome follows the Halogen Dashboard header bar. */
  .top {
    position: sticky;
    top: 0;
    z-index: 10;
    display: flex;
    align-items: center;
    gap: var(--s-3) var(--s-5);
    padding: 10px var(--s-5);
    background: var(--header-bg);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--line-soft);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 1.0625rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--accent);
    white-space: nowrap;
  }
  .mark {
    width: 13px;
    height: 17px;
    background: currentColor;
    clip-path: polygon(15% 0, 85% 0, 100% 100%, 0 100%);
  }
  .qualification {
    margin: 0;
    font-weight: 400;
    letter-spacing: normal;
  }
  nav {
    flex: 1;
    min-width: 0;
  }
  /* Sections wrap when they do not fit. None is ever hidden. */
  nav .seg {
    display: flex;
    flex-wrap: wrap;
    width: fit-content;
  }
  .seg {
    display: inline-flex;
    gap: 0;
    margin: 0;
    padding: 2px;
    list-style: none;
    border: 1px solid var(--line);
    border-radius: var(--r-md);
    background: var(--surface);
    min-width: 0;
  }
  nav a,
  .seg label {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    min-height: 28px;
    padding: 0 10px;
    border-radius: var(--r-sm);
    color: var(--text-2);
    text-decoration: none;
    font-size: var(--fs-sm);
    font-weight: 500;
    white-space: nowrap;
    cursor: pointer;
    user-select: none;
    touch-action: manipulation;
    -webkit-tap-highlight-color: transparent;
  }
  nav a:hover,
  .seg label:hover {
    color: var(--text);
    background: var(--accent-soft);
  }
  nav a[aria-current='page'],
  .seg label.on {
    background: var(--accent);
    color: var(--accent-text);
    font-weight: 600;
  }
  nav a:focus-visible {
    outline-offset: 1px;
  }
  .seg input {
    position: absolute;
    inset: 0;
    opacity: 0;
    margin: 0;
    cursor: pointer;
  }
  .seg label:has(input:focus-visible) {
    outline: 2px solid var(--focus);
    outline-offset: 1px;
  }
  .theme label {
    padding: 0 7px;
  }
  .count {
    min-width: 18px;
    padding: 0 5px;
    border-radius: var(--r-pill);
    background: var(--accent-soft);
    color: var(--accent);
    font-size: var(--fs-xs);
    line-height: 1.5;
    text-align: center;
  }
  nav a[aria-current='page'] .count {
    background: var(--accent-text);
    color: var(--accent);
  }
  .controls {
    display: flex;
    align-items: center;
    gap: var(--s-3);
    margin-left: auto;
  }
  .conn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: var(--fs-sm);
    color: var(--text-2);
    white-space: nowrap;
  }
  .cdot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    border: 1.5px solid currentColor;
  }
  .c-live {
    color: var(--text);
  }
  .c-live .cdot {
    background: var(--accent);
    border-color: var(--accent);
    animation: pulse 2s var(--ease) infinite;
  }
  .c-retrying .cdot {
    border-color: var(--warn);
  }
  .c-retrying .cdot,
  .c-connecting .cdot {
    animation: blink 1s steps(2, start) infinite;
  }
  @keyframes pulse {
    0% {
      box-shadow: 0 0 0 0 var(--accent-soft);
    }
    70% {
      box-shadow: 0 0 0 6px transparent;
    }
    100% {
      box-shadow: 0 0 0 0 transparent;
    }
  }
  @keyframes blink {
    to {
      visibility: hidden;
    }
  }
  main {
    max-width: 1280px;
    margin: 0 auto;
    padding: var(--s-5);
  }
  main :global(h1) {
    font-size: 1.375rem;
    font-weight: 600;
    letter-spacing: -0.01em;
  }
  main :global(h1:focus) {
    outline: none;
  }
  .boot {
    padding: var(--s-6) 0;
    display: flex;
    flex-direction: column;
    gap: var(--s-3);
  }
  .stale {
    position: sticky;
    top: var(--pinned);
    z-index: 9;
    padding: var(--s-2) var(--s-5);
    background: linear-gradient(var(--warn-bg), var(--warn-bg)), var(--surface);
    border-bottom: 1px solid var(--warn-line);
    font-size: var(--fs-sm);
  }
  /* 15 sections need a row of their own below this width. The first row
     scrolls away and the sections stay. */
  @media (max-width: 1560px) {
    .top {
      flex-wrap: wrap;
      gap: var(--s-2) var(--s-5);
      top: calc(-1 * (var(--brand-row) + 10px));
    }
    .brand,
    .controls {
      height: var(--brand-row);
    }
    nav {
      order: 3;
      flex: 1 0 100%;
    }
  }
  /* The sections need two rows: a sticky header would take too much height. */
  @media (max-width: 1120px) {
    .top {
      position: static;
    }
  }
  @media (max-width: 760px) {
    /* On phones the header scrolls away, as in Halogen Dashboard: a sticky
       two-row header would take a sixth of the screen and cover focused fields. */
    .top {
      gap: var(--s-2) var(--s-3);
      padding: var(--s-2) var(--s-3);
    }
    .stale {
      padding-inline: var(--s-3);
    }
    .brand,
    .controls {
      height: auto;
    }
    .brand {
      flex: 1;
      min-height: 32px;
    }
    nav .seg {
      width: auto;
    }
    nav li {
      flex: 1 1 auto;
    }
    nav a {
      width: 100%;
      min-height: 32px;
      padding: 0 8px;
    }
    main {
      padding: var(--s-4) var(--s-3);
    }
  }
</style>
