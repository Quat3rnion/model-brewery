import { tick } from 'svelte';
import { keyed } from './keyed.svelte';

/** Below this width a list and its detail are in one column (Edits and Agent). */
const ONE_COLUMN = '(max-width: 960px)';

/**
 * A list with a detail panel. In one column the panel is below the list, so a
 * selection by the operator moves to the panel heading. A link from another
 * view does not. Create it during component setup.
 */
export class DetailFocus {
  #picked = false;

  constructor(
    id: () => string | null,
    private heading: () => HTMLElement | null | undefined,
  ) {
    keyed(id, () => {
      if (this.#picked) void this.show();
      this.#picked = false;
    });
  }

  /** Click handler of a list link. */
  pick = (event: MouseEvent, isSelected: boolean) => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (isSelected) void this.show();
    else this.#picked = true;
  };

  /** Show the panel heading when it is below the list. */
  show = async () => {
    if (!window.matchMedia(ONE_COLUMN).matches) return;
    await tick();
    const heading = this.heading();
    heading?.focus({ preventScroll: true });
    heading?.scrollIntoView({ block: 'start' });
  };
}
