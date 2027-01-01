import { untrack } from 'svelte';

/**
 * Run an effect only when a primitive key changes. State polls replace jobs,
 * hosts and revisions, so an effect that reads such an object runs again on
 * each poll. Derive the key from IDs and states. `run` is not tracked. It can
 * return a cleanup function.
 */
export function keyed<K extends string | number | boolean | null | undefined>(
  key: () => K,
  run: (key: K) => void | (() => void),
) {
  const current = $derived.by(key);
  $effect(() => {
    const value = current;
    return untrack(() => run(value));
  });
}
