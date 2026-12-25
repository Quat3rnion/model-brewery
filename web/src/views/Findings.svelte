<script lang="ts">
  // X10 findings: a list of versioned hypotheses and one finding's evidence.
  // Routes: #/findings and #/findings/<id>. The view reads with GET only.
  import { tick } from 'svelte';
  import { api, errorText, type Page } from '../lib/api';
  import { keyed } from '../lib/keyed.svelte';
  import { appendOlder, mergeNewest } from '../lib/pages';
  import { Poller } from '../lib/poller';
  import { reuse } from '../lib/reuse';
  import { route } from '../lib/route.svelte';
  import { findingIdFromHash, parseFinding, parseFindingSummaries, type Finding, type FindingSummary } from '../lib/findings';
  import FindingList from '../components/findings/FindingList.svelte';
  import FindingDetail from '../components/findings/FindingDetail.svelte';

  const id = $derived(findingIdFromHash(route.hash));
  const badRoute = $derived(/^#\/findings\/./.test(route.hash) && id === null);

  const LIST_MS = 5000;
  const DETAIL_MS = 3000;

  // ---- List, newest first. It reads again only while a finding runs. ----
  let list = $state.raw<FindingSummary[] | null>(null);
  let listError = $state<string | null>(null);
  /** Cursor of the next older page, or null when all findings are in the list. */
  let olderCursor = $state<string | null>(null);
  let olderBusy = $state(false);
  let olderError = $state<string | null>(null);
  const listPoll = new Poller<Page>({
    load: (signal) => api.findings(signal),
    done: ({ rows, next }) => {
      const r = parseFindingSummaries(rows);
      listError = r.ok ? null : r.error;
      if (!r.ok) return;
      if (list === null) olderCursor = next;
      list = reuse(list, mergeNewest(list ?? [], r.value));
    },
    failed: (e) => { listError = errorText(e); },
    every: () => (list?.some((f) => f.state === 'running') ? LIST_MS : null),
  });
  keyed(() => id === null && !badRoute, (open) => {
    if (!open) return;
    void listPoll.refresh();
    return () => listPoll.stop();
  });
  async function loadOlder() {
    if (olderBusy || !olderCursor) return;
    olderBusy = true;
    olderError = null;
    try {
      const { rows, next } = await api.findings(undefined, { cursor: olderCursor });
      const r = parseFindingSummaries(rows);
      if (!r.ok) throw new Error(r.error);
      list = appendOlder(list ?? [], r.value);
      olderCursor = next;
    } catch (e) {
      olderError = errorText(e);
    } finally { olderBusy = false; }
  }

  // ---- One finding. It reads again until the experiments end. ----
  let detail = $state.raw<Finding | null>(null);
  let detailError = $state<string | null>(null);
  let ended = $state(false);
  const detailPoll = new Poller<unknown>({
    load: (signal) => api.finding(id!, signal),
    done: (raw) => {
      const r = parseFinding(raw);
      detailError = !r.ok ? r.error : r.value.id !== id ? 'The controller returned a finding with another ID.' : null;
      if (!r.ok || detailError) return;
      if (detail?.state === 'running' && r.value.state !== 'running') ended = true;
      detail = reuse(detail, r.value);
    },
    failed: (e) => { detailError = errorText(e); },
    every: () => (detail?.state === 'running' ? DETAIL_MS : null),
  });
  keyed(() => id, (target) => {
    detail = null;
    detailError = null;
    ended = false;
    if (target === null) return;
    void detailPoll.refresh();
    return () => detailPoll.stop();
  });

  // ---- Newer versions and replays of the open finding ----
  const MAX_PAGES = 10;
  let related = $state.raw<{ rows: FindingSummary[]; complete: boolean } | null>(null);
  keyed(() => detail?.id, (target) => {
    related = null;
    if (!target) return;
    const ac = new AbortController();
    // The list is newest first, so every version that follows comes before the finding itself.
    async function read(target: string) {
      let rows: FindingSummary[] = [];
      let cursor: string | undefined;
      for (let i = 0; i < MAX_PAGES; i++) {
        const page = await api.findings(ac.signal, { cursor, limit: 200 });
        const r = parseFindingSummaries(page.rows);
        if (!r.ok) throw new Error(r.error);
        rows = appendOlder(rows, r.value);
        const complete = page.next === null || r.value.some((f) => f.id === target);
        if (complete || i === MAX_PAGES - 1) {
          related = { rows, complete };
          return;
        }
        cursor = page.next ?? undefined;
      }
    }
    read(target).catch(() => { if (!ac.signal.aborted) related = { rows: [], complete: false }; });
    return () => ac.abort();
  });

  // App moves focus only when the section changes. Between list and detail, do it here.
  let root: HTMLElement | undefined = $state();
  let shown: string | null | undefined;
  $effect(() => {
    const target = id;
    if (shown !== undefined && shown !== target) tick().then(() => root?.querySelector<HTMLElement>('h1')?.focus());
    shown = target;
  });
</script>

<div class="stack" bind:this={root}>
  {#if badRoute}
    <h1 tabindex="-1">Finding</h1>
    <p class="note bad small" role="alert">The finding link is not valid. <a href="#/findings">Open all findings</a>.</p>
  {:else if id === null}
    <FindingList findings={list} error={listError} more={olderCursor !== null} busy={olderBusy} moreError={olderError} onmore={loadOlder} />
  {:else}
    <FindingDetail {id} finding={detail} error={detailError} {ended} {related} pollSeconds={DETAIL_MS / 1000} />
  {/if}
</div>
