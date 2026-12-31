<script lang="ts">
  import { onMount } from 'svelte';
  import Badge from '../components/Badge.svelte';
  import FlowBuilder from '../components/flows/FlowBuilder.svelte';
  import FlowRun from '../components/flows/FlowRun.svelte';
  import LoadError from '../components/LoadError.svelte';
  import { api, errorText } from '../lib/api';
  import type { Flow, FlowDetail, FlowListResponse, HfTokenStatus, HfTokenVaultStatus } from '../lib/contract.gen';
  import { feed } from '../lib/feed';
  import { FLOW_QUALIFICATION, flowStatusLabel, flowStatusTone } from '../lib/flows';
  import { formatTime, shortHash } from '../lib/format';
  import { keyed } from '../lib/keyed.svelte';
  import { Poller } from '../lib/poller';
  import { hashParam, route } from '../lib/route.svelte';

  const FLOW_POLL_MS = 2_000;

  let flows = $state<Flow[]>([]);
  let loaded = $state(false);
  let listError = $state<string | null>(null);
  let selectedId = $state<string | null>(hashParam(route.hash, 'id'));
  let detail = $state<FlowDetail | null>(null);
  let detailError = $state<string | null>(null);
  let showBuilder = $state(true);
  let builderToggled = $state(false);
  let hfTokenStatus = $state<HfTokenVaultStatus | null>(null);
  let workerHfTokens = $state<HfTokenStatus[] | null>(null);

  const activeFlow = $derived(flows.find((f) => f.id === selectedId) ?? (detail?.id === selectedId ? detail : null));
  const detailActive = $derived(activeFlow?.status === 'running' || activeFlow?.status === 'awaiting_approval');
  let detailPoller: Poller<FlowDetail | null> | null = null;

  async function refreshToken() {
    const [vaultRes, workerRes] = await Promise.allSettled([
      api.hfTokenStatus(),
      api.hfTokens(),
    ]);
    hfTokenStatus = vaultRes.status === 'fulfilled' ? vaultRes.value : null;
    workerHfTokens = workerRes.status === 'fulfilled' && Array.isArray(workerRes.value?.hosts)
      ? workerRes.value.hosts
      : null;
  }

  const listPoller = new Poller<FlowListResponse | null>({
    load: feed.follow('flow', (signal) => api.flows({}, signal)),
    every: () => FLOW_POLL_MS,
    done: (res) => {
      if (res) {
        flows = Array.isArray(res.flows) ? res.flows : [];
        if (!selectedId && flows.length > 0) {
          selectFlow(flows[0].id, false);
        }
        if (!builderToggled && flows.length > 0) showBuilder = false;
      }
      loaded = true;
      listError = null;
    },
    failed: (err) => {
      loaded = true;
      listError = errorText(err);
    },
  });

  onMount(() => {
    void refreshToken();
    listPoller.start();
    return () => listPoller.stop();
  });

  keyed(() => hashParam(route.hash, 'id'), (id) => {
    if (id && id !== selectedId) selectedId = id;
  });

  function selectFlow(id: string, userInitiated = true) {
    selectedId = id;
    detailError = null;
    if (userInitiated) {
      route.replaceQuery(`#/flows?id=${encodeURIComponent(id)}`);
    }
  }

  keyed(() => selectedId, (id) => {
    detail = null;
    detailError = null;
    if (!id) return;
    // Follow all SSE events while viewing a flow so live publish_hf job.updated progress streams immediately.
    const poller = new Poller<FlowDetail | null>({
      load: feed.follow(undefined, (signal) => api.flow(id, signal)),
      every: () => (detailActive || !detail ? FLOW_POLL_MS : null),
      done: (next) => {
        if (next && selectedId === id) {
          detail = next;
          detailError = null;
          flows = flows.some((f) => f.id === next.id)
            ? flows.map((f) => (f.id === next.id ? next : f))
            : [next, ...flows];
        }
      },
      failed: (err) => {
        if (selectedId === id) detailError = errorText(err);
      },
    });
    detailPoller = poller;
    poller.start();
    return () => {
      if (detailPoller === poller) detailPoller = null;
      poller.stop();
    };
  });

  function handleCreated(created: Flow) {
    flows = [created, ...flows.filter((f) => f.id !== created.id)];
    detail = { ...created };
    selectedId = created.id;
    builderToggled = true;
    showBuilder = false;
    route.replaceQuery(`#/flows?id=${encodeURIComponent(created.id)}`);
    void listPoller.refresh();
  }

  function handleUpdated(updated: Flow | FlowDetail) {
    flows = flows.map((f) => (f.id === updated.id ? updated : f));
    if (detail?.id === updated.id) {
      detail = {
        ...updated,
        child_state: 'child_state' in updated ? updated.child_state : detail.child_state,
      };
    }
    void listPoller.refresh();
    void detailPoller?.refresh();
  }
</script>

<div class="stack">
  <div class="page-head">
    <div class="head-text">
      <h1 tabindex="-1">Flows</h1>
      <p class="muted small">
        Durable multi-step release DAGs that survive disconnects and controller restarts.
        All outputs are <strong>{FLOW_QUALIFICATION}</strong>.
      </p>
    </div>
    <button
      type="button"
      class="btn {showBuilder ? '' : 'primary'}"
      aria-expanded={showBuilder}
      onclick={() => {
        builderToggled = true;
        showBuilder = !showBuilder;
      }}
    >
      {showBuilder ? 'Hide builder' : '+ New Flow'}
    </button>
  </div>

  {#if showBuilder}
    <FlowBuilder {hfTokenStatus} {workerHfTokens} onCreated={handleCreated} onRefreshToken={() => void refreshToken()} />
  {/if}

  {#if listError}
    <LoadError text="Flows could not be loaded: {listError}" retry={() => void listPoller.refresh()} />
  {/if}

  {#if !loaded && !listError}
    <p class="muted small" role="status">Loading flows…</p>
  {:else if flows.length === 0 && !listError}
    <p class="empty panel">No flows yet. Use a template above to launch a branching release pipeline.</p>
  {:else if flows.length > 0}
    <div class="layout">
      <nav class="panel list" aria-label="Flows">
        <ul>
          {#each flows as item (item.id)}
            <li>
              <button
                type="button"
                class="flow-item"
                aria-current={item.id === selectedId ? 'true' : undefined}
                onclick={() => selectFlow(item.id)}
              >
                <span class="row item-top">
                  <span class="item-name break">{item.name || shortHash(item.id)}</span>
                  <Badge tone={flowStatusTone(item.status)} label={flowStatusLabel(item.status)} />
                </span>
                <span class="xs muted num">{formatTime(item.updated_at_ms)}</span>
              </button>
            </li>
          {/each}
        </ul>
      </nav>

      <div class="stack">
        {#if detailError}
          <LoadError text="Flow details could not be loaded: {detailError}" retry={() => {
            if (selectedId) {
              const id = selectedId;
              void api.flow(id).then((next) => { if (selectedId === id) { detail = next; detailError = null; } }, (err) => { if (selectedId === id) detailError = errorText(err); });
            }
          }} />
        {/if}
        {#if detail && detail.id === selectedId}
          <FlowRun flow={detail} onUpdated={handleUpdated} />
        {:else if selectedId && !detailError}
          <p class="muted small" role="status">Loading flow details…</p>
        {/if}
      </div>
    </div>
  {/if}
</div>

<style>
  .page-head {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    justify-content: space-between;
    gap: var(--s-3);
  }
  .head-text {
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
  }
  .layout {
    display: grid;
    grid-template-columns: minmax(220px, 280px) minmax(0, 1fr);
    gap: var(--s-4);
    align-items: start;
  }
  .list ul {
    list-style: none;
    margin: 0;
    padding: 4px;
  }
  .flow-item {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 4px;
    width: 100%;
    padding: 8px 10px;
    border: 1px solid transparent;
    border-radius: var(--r-md);
    background: transparent;
    cursor: pointer;
    text-align: left;
  }
  .flow-item:hover {
    background: var(--accent-soft);
  }
  .flow-item[aria-current='true'] {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  .item-top {
    width: 100%;
    justify-content: space-between;
    align-items: center;
  }
  .item-name {
    font-weight: 600;
    font-size: var(--fs-sm);
  }
  @media (max-width: 760px) {
    .layout {
      grid-template-columns: minmax(0, 1fr);
    }
    .list {
      max-height: 15rem;
      overflow-y: auto;
    }
  }
</style>
