<script lang="ts">
  import { api, errorText } from '../lib/api';
  import { brewery } from '../lib/store.svelte';
  import { focusWhenRemoved, pageHeading } from '../lib/focus';
  import { basename } from '../lib/format';

  let { host, path, kind }: { host: string; path: string; kind: string } = $props();
  let busy = $state(false);
  let error = $state<string | null>(null);
  const entry = $derived((brewery.state?.models ?? []).find((m) => m.host === host && m.path === path));
  let link: HTMLElement | undefined = $state();

  async function add() {
    if (busy) return;
    busy = true;
    error = null;
    try {
      await api.addModel({ host, path, kind, name: `${basename(path)} (copy on ${host})` });
      await brewery.refresh();
    } catch (e) {
      error = errorText(e);
    } finally {
      busy = false;
    }
  }
</script>

{#if entry}
  <a class="xs" bind:this={link} href="#/library?entry={encodeURIComponent(entry.id)}">View in Library</a>
{:else}
  <button type="button" class="btn small" aria-disabled={busy} onclick={add} {@attach focusWhenRemoved(() => link ?? pageHeading())}>{busy ? 'Adding…' : 'Add copy to library'}</button>
  {#if error}<span class="xs" style="color:var(--bad)" role="alert">{error}</span>{/if}
{/if}
