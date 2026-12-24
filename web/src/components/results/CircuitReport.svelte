<script lang="ts">
  import { NOT_RELEASE_QUALIFIED } from '../../lib/reports';

  type Site = {
    layer: number;
    position: number;
    role: string;
    attribution: number;
    patched_delta: number | null;
  };
  let { result, jobId }: { result: Record<string, unknown>; jobId: string } = $props();
  const sites = $derived((Array.isArray(result.sites) ? result.sites : []) as Site[]);
  const roles = $derived([...new Set(sites.map((site) => site.role))].sort());
  const layers = $derived([...new Set(sites.map((site) => site.layer))].sort((a, b) => a - b));
  const positions = $derived([...new Set(sites.map((site) => site.position))].sort((a, b) => a - b));
  const clean = $derived(Array.isArray(result.clean_tokens) ? result.clean_tokens : []);
  const corrupt = $derived(Array.isArray(result.corrupt_tokens) ? result.corrupt_tokens : []);
  const measured = $derived(sites.map((site, index) => ({ ...site, rank: index + 1 }))
    .filter((site) => typeof site.patched_delta === 'number'));
  const peak = $derived(sites.reduce((max, s) => Math.max(max, Math.abs(s.attribution)), 0));
  let selected = $state('');
  const role = $derived(roles.includes(selected) ? selected : (roles[0] ?? ''));
  const displayed = $derived(new Map(sites.filter((s) => s.role === role)
    .map((s) => [`${s.layer}:${s.position}`, s.attribution])));

  function intensity(value: number) {
    return peak > 0 ? 44 * Math.abs(value) / peak : 0;
  }
</script>

<section class="stack" aria-labelledby="circuit-h">
  <h3 id="circuit-h">Activation attribution</h3>
  <p class="muted small">{NOT_RELEASE_QUALIFIED}</p>
  <p>
    Objective: token {String(result.target_id)} logit{#if typeof result.contrast_id === 'number'}{' '}minus token {result.contrast_id} logit{/if}.
    Clean: <span class="num">{String(result.clean_metric)}</span>.
    Corrupt: <span class="num">{String(result.corrupt_metric)}</span>.
  </p>
  <p class="muted small">
    Rows are layers. Columns show positions and clean to corrupt token IDs.
    Amber shows negative attribution. Blue shows positive attribution.
    The color scale is the same for all roles.
  </p>
  <label class="field role"><span>Node role</span>
    <select class="input" value={role} onchange={(event) => { selected = event.currentTarget.value; }}>
      {#each roles as r (r)}<option value={r}>{r}</option>{/each}
    </select>
  </label>
  <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users must be able to scroll this table.) -->
  <div class="table-wrap" tabindex="0" role="region" aria-label="Attribution, scrollable">
    <table class="data num" aria-label="Attribution by layer and position">
      <thead>
        <tr><th scope="col">Layer</th>
          {#each positions as p (p)}<th scope="col">{p} ({clean[p]} → {corrupt[p]})</th>{/each}
        </tr>
      </thead>
      <tbody>
        {#each layers as layer (layer)}
          <tr><th scope="row" class="num">{layer}</th>
            {#each positions as p (p)}
              {@const value = displayed.get(`${layer}:${p}`)}
              {#if value === undefined}
                <td class="muted">Not measured</td>
              {:else}
                <td class="num heat" class:negative={value < 0} style:--heat={`${intensity(value)}%`}>
                  {String(value)}
                </td>
              {/if}
            {/each}
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
  <h4>Measured activation patches</h4>
  <p class="small">Pearson r: {typeof result.pearson_r === 'number' ? String(result.pearson_r) : 'undefined'}</p>
  <p class="small">Spearman rho: {typeof result.spearman_rho === 'number' ? String(result.spearman_rho) : 'undefined'}</p>
  {#if typeof result.pearson_r !== 'number' || typeof result.spearman_rho !== 'number'}
    <p class="muted small">A correlation needs four or more patched sites, and the values must not all be equal.</p>
  {/if}
  <p class="muted small">Each patch replaces one corrupt activation with its clean value.
    The measured change is relative to the unpatched corrupt prompt.
    The correlation uses only the sites that were patched.</p>
  <!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard users must be able to scroll this table.) -->
  <div class="table-wrap" tabindex="0" role="region" aria-label="Patches, scrollable">
    <table class="data num" aria-label="Measured activation patches">
      <thead><tr>
        <th scope="col">Rank</th><th scope="col">Layer</th><th scope="col">Position</th><th scope="col">Role</th>
        <th scope="col">Attribution</th><th scope="col">Measured change</th>
      </tr></thead>
      <tbody>
        {#each measured as site (`${site.layer}:${site.position}:${site.role}`)}
          <tr>
            <td class="num">{site.rank}</td>
            <td class="num">{site.layer}</td><td class="num">{site.position}</td><td>{site.role}</td>
            <td class="num">{String(site.attribution)}</td><td class="num">{String(site.patched_delta)}</td>
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
  <p><a href={`/api/jobs/${encodeURIComponent(jobId)}/circuit`}>Circuit artifact (JSON)</a></p>
</section>

<style>
  .role {
    max-width: 16rem;
  }
  h4 {
    font-size: var(--fs-md);
  }
  .heat {
    background: color-mix(in srgb, var(--info) var(--heat), var(--surface));
  }
  .heat.negative {
    background: color-mix(in srgb, var(--warn) var(--heat), var(--surface));
  }
  table th[scope='row'] {
    white-space: nowrap;
  }
  /* The layer stays in view while the positions scroll. */
  tr > th:first-child {
    position: sticky;
    left: 0;
    z-index: 1;
    background: var(--surface);
  }
</style>
