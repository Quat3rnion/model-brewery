<script lang="ts">
  import { tick } from 'svelte';
  import { brewery } from '../lib/store.svelte';
  import { hostName, modelLabel } from '../lib/format';
  import { portableReport, type PortableReport, type PortableTensor } from '../lib/portable';
  import { Submitter } from '../lib/submit.svelte';
  import { weightCapability } from '../lib/weight-access';
  import type { Model } from '../lib/types';
  import { JobReader } from '../lib/job-reader.svelte';
  import { keyed } from '../lib/keyed.svelte';
  import Submit from './Submit.svelte';
  import JobLink from './JobLink.svelte';

  let { source, close }: { source: Model; close: () => void } = $props();
  const hosts = $derived(brewery.state?.hosts ?? []);
  const access = $derived(weightCapability(hosts.find(h => h.id === source.host), 'portable_inspect', source.host));
  const blocker = $derived(source.available === false ? source.reason || 'The source is unavailable.' : access.reason);
  const read = new Submitter('library.portable');
  let page = $state<PortableReport>();
  let selected = $state<PortableTensor>();
  let slice = $state<{ start: number; values: NonNullable<PortableTensor['values']> }>();
  let start = $state(0), count = $state(16);
  let pending = $state(false);
  let failure = $state('');
  let ended = $state('');
  let heading: HTMLHeadingElement;
  let firstIndex = $state<HTMLInputElement>();
  const busy = $derived(read.busy || pending);
  const elements = $derived(selected?.shape.reduce((n, d) => n * d, 1) ?? 0);
  const blockers = $derived([
    ...(blocker ? [blocker] : []),
    ...(!Number.isSafeInteger(start) || start < 0 ? ['Use a non-negative start index.'] : []),
    ...(!Number.isSafeInteger(count) || count < 1 || count > 1024 ? ['Read 1 to 1,024 values.']
      : start + count > elements ? [`The tensor has ${elements} values. Choose a smaller range.`] : []),
  ]);

  async function select(t: PortableTensor) {
    selected = t;
    slice = undefined;
    start = 0;
    count = Math.min(16, elements);
    await tick();
    firstIndex?.focus();
  }

  type Request = { offset: number; limit: number } | { tensor: string; start: number; count: number };
  let request = $state<Request>();
  async function inspect(event: MouseEvent, options: Request) {
    if (busy || blocker || ('tensor' in options && blockers.length)) return;
    await read.submit({ kind: 'portable_inspect', host: source.host, input_ids: [source.id], options }, event, false,
      () => { failure = ''; }, () => {
        request = options;
        pending = true;
      });
  }

  export function open(event: MouseEvent) {
    heading.focus();
    heading.scrollIntoView({ block: 'start' });
    void inspect(event, { offset: 0, limit: 64 });
  }

  // Follow the accepted ID, including replay receipts that have no state and
  // jobs outside the recent queue window. One failed read does not end this.
  const reader = new JobReader(() => {
    const id = pending ? read.job?.id : undefined;
    return id ? { id, state: brewery.state?.jobs.find(j => j.id === id)?.state } : null;
  }, { follow: 1500 });
  const status = $derived(!pending ? ended : reader.error ? `Could not read the result: ${reader.error} The page tries again.`
    : reader.detail?.state ?? 'Loading inspection…');
  function finish(state: string, problem = '') {
    ended = state;
    failure = problem;
    pending = false;
  }
  keyed(() => reader.finished ? 'finished' : reader.notFound ? 'missing' : '', outcome => {
    const options = request;
    if (!outcome || !options) return;
    const job = reader.finished;
    if (!job) return finish('missing', 'This job does not exist or was removed.');
    if (job.state !== 'succeeded') return finish(job.state, job.error || `Inspection ${job.state}.`);
    const report = portableReport(job.result);
    if (!report) return finish(job.state, 'The job did not return a valid inspection report.');
    if ('tensor' in options) {
      const t = report.tensors[0];
      if (t?.name !== options.tensor || !t.values) return finish(job.state, 'The worker did not return values for this tensor.');
      slice = { start: options.start, values: t.values };
    } else {
      page = report;
      selected = undefined;
      slice = undefined;
    }
    finish(job.state);
  });
</script>

<section class="panel" aria-labelledby="inspection-h">
  <header>
    <h2 id="inspection-h" bind:this={heading} tabindex="-1">Inspect weights</h2>
    <button type="button" class="btn small" onclick={close}>Close inspection</button>
  </header>
  <div class="body stack">
    <p class="small break"><strong>{modelLabel(source)}</strong> on {hostName(hosts, source.host)} · Read only. This checks tensor data, not HGN conversion eligibility.</p>
    <div aria-live="polite" class="small break">
      {#if blocker}<p class="note warn">{blocker}</p>
      {:else if read.busy}Submitting…
      {:else if read.job}<JobLink id={read.job.id} /> · {status}{/if}
      {#if failure || read.error}<p role="alert" class="note bad">{failure || read.error}</p>{/if}
    </div>
    {#if page}
      <div class="row">
        <strong class="small">{page.format} · {page.total} tensors</strong>
        <button class="btn small" disabled={busy || !!blocker || !page.offset} onclick={e => inspect(e, { offset: Math.max(0, page!.offset - 64), limit: 64 })}>Previous page</button>
        <button class="btn small" disabled={busy || !!blocker || page.next_offset === null} onclick={e => inspect(e, { offset: page!.next_offset!, limit: 64 })}>Next page</button>
      </div>
      {#if selected}
        <div class="stack">
          <strong class="mono small break">{selected.name}</strong>
          <div class="grid-2">
            <label class="field">Start index<input class="input num" type="number" min="0" step="1" bind:this={firstIndex} bind:value={start} /></label>
            <label class="field">Value count<input class="input num" type="number" min="1" max="1024" step="1" bind:value={count} /></label>
          </div>
          <Submit {blockers} busy={read.busy} disabled={pending} onclick={e => inspect(e, { tensor: selected!.name, start, count })}>Read values</Submit>
          <div aria-live="polite">
            {#if slice}
              <p class="hint">Values from index {slice.start}</p>
              <p class="mono small break">{slice.values.map(v => v ?? 'null').join(', ') || 'No values.'}</p>
            {/if}
          </div>
        </div>
      {/if}
      {#if page.tensors.length}
        <div class="table-wrap">
          <table class="data stackable">
            <caption class="small">{page.tensors.length === 1 ? `Tensor ${page.offset + 1}` : `Tensors ${page.offset + 1}–${page.offset + page.tensors.length}`}</caption>
            <thead><tr><th scope="col">Tensor</th><th scope="col">Type</th><th scope="col">Shape</th><th scope="col">Bytes</th><th scope="col">Values</th></tr></thead>
            <tbody>
              {#each page.tensors as t}
                <tr>
                  <th class="mono break" scope="row">{t.name}</th>
                  <td data-label="Type" class="break">{t.dtype}</td>
                  <td data-label="Shape" class="num break">{t.shape.join(' × ') || 'Scalar'}</td>
                  <td data-label="Bytes" class="num">{t.bytes}</td>
                  <td><button class="btn small" disabled={busy || t.shape.includes(0)} aria-label="Select {t.name}" onclick={() => select(t)}>Select</button></td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      {:else}<p class="empty">No tensors on this page.</p>{/if}
    {:else if !busy && !blocker}
      <button class="btn small" onclick={open}>Load tensors</button>
    {/if}
  </div>
</section>

<style>
  h2 { scroll-margin-top: calc(var(--s-6) * 3); }
</style>
