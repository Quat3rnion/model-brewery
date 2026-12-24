<script lang="ts">
  // Saved SAEs with all their versions. The list route gives the latest version
  // only, so the older ones are read one by one when the operator opens this.
  import { api, errorText } from '../../lib/api';
  import { formatBytes, formatTime } from '../../lib/format';
  import { parseSaes, parseSaeVersion, type SaeVersion } from '../../lib/sae';
  import Confirm from '../Confirm.svelte';
  import LoadError from '../LoadError.svelte';

  let { modelName }: { modelName: (id: string) => string } = $props();
  let open = $state(false);
  let rows = $state.raw<SaeVersion[] | null>(null);
  let error = $state<string | null>(null);
  let request: AbortController | undefined;
  $effect(() => () => request?.abort());

  async function load() {
    request?.abort();
    const { signal } = (request = new AbortController());
    error = null;
    try {
      const latest = parseSaes(await api.saes(signal));
      const all: SaeVersion[] = [];
      for (const sae of latest) {
        all.push(sae);
        for (let v = sae.version - 1; v >= 1; v--) all.push(parseSaeVersion(await api.saeVersion(sae.id, v, signal)));
      }
      if (!signal.aborted) rows = all;
    } catch (e) {
      if (!signal.aborted) error = errorText(e);
    }
  }
  const key = (s: SaeVersion) => `${s.id}-${s.version}`;
  async function remove(sae: SaeVersion) {
    const next = parseSaeVersion(await api.removeSaeWeights(sae.id, sae.version));
    rows = (rows ?? []).map((x) => (key(x) === key(next) ? next : x));
  }
</script>

<section class="panel" aria-labelledby="sae-h">
  <header><h2 id="sae-h">Saved SAEs</h2></header>
  <div class="body">
    <details class="disclosure" bind:open ontoggle={() => { if (open && !rows) void load(); }}>
      <summary><span class="small">Versions and weights</span></summary>
      <div class="list">
        <p class="small muted">A trace can name the sparse autoencoder (SAE) features of its activations. Add an SAE through the API. Removed weights do not come back, and their version number is not used again.</p>
        {#if error}<LoadError text="The SAE list could not be loaded: {error}" retry={load} />
        {:else if !rows}<p class="small muted" role="status">Reading SAE versions…</p>
        {:else if !rows.length}<p class="empty">No saved SAEs.</p>
        {:else}
          <div class="table-wrap">
            <table class="data stackable">
              <caption class="sr-only">SAE versions</caption>
              <thead><tr><th scope="col">SAE</th><th scope="col">Model</th><th scope="col">Activations</th><th scope="col">Created</th><th scope="col">Weights</th></tr></thead>
              <tbody>
                {#each rows as sae (key(sae))}
                  <tr>
                    <th scope="row" class="break">{sae.name} <span class="num">v{sae.version}</span></th>
                    <td data-label="Model" class="break">{modelName(sae.model_id)}</td>
                    <td data-label="Activations"><span class="num">Layer {sae.layer}</span>, <span class="mono">{sae.role}</span>, <span class="num">{sae.d_sae} features</span></td>
                    <td data-label="Created" class="num">{formatTime(sae.created_at_ms)}</td>
                    <td data-label="Weights">
                      {#if sae.removed_at_ms !== undefined}
                        <span id="sae-gone-{key(sae)}" tabindex="-1">Removed on {formatTime(sae.removed_at_ms)}</span>
                      {:else}
                        <span class="weights"><span class="num">{formatBytes(sae.weights_bytes)}</span>
                          <Confirm trigger="Remove weights…" triggerLabel="Remove weights of {sae.name} v{sae.version}" name="Confirm weight removal" keep="Keep weights" confirm="Remove weights" busyLabel="Removing…"
                            action={() => remove(sae)} next={() => document.getElementById(`sae-gone-${key(sae)}`)}>
                            Traces cannot use this version after that. Its record stays.
                          </Confirm></span>
                      {/if}
                    </td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        {/if}
      </div>
    </details>
  </div>
</section>

<style>
  .list {
    display: flex;
    flex-direction: column;
    gap: var(--s-3);
    padding-bottom: var(--s-3);
  }
  .weights {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--s-2) var(--s-3);
  }
</style>
