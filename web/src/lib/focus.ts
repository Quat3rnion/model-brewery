import { tick } from 'svelte';
import { route } from './route.svelte';

/** Move focus from a submit control only if the operator has not moved on. */
export function captureResultFocus(event: MouseEvent) {
  const trigger = event.currentTarget;
  if (trigger !== document.activeElement) return;
  const visit = route.capture();
  const preventScroll = event.detail > 0;
  return async (result: () => HTMLElement | null | undefined) => {
    await tick();
    if (visit.canPresent() && (document.activeElement === trigger || document.activeElement === document.body)) {
      result()?.focus({ preventScroll });
    }
  };
}

/** Focus the next control after an update removes the focused control. */
export async function focusAfterRemoval(update: () => void, next: () => HTMLElement | null | undefined) {
  const previous = document.activeElement;
  update();
  await tick();
  if (previous && !previous.isConnected && document.activeElement === document.body) next()?.focus();
}

/** The heading of the current view. It is the focus target of last resort. */
export const pageHeading = () => document.querySelector<HTMLElement>('main h1');

/**
 * Attachment. If an update removes this element while it holds focus, move
 * focus to `next`. It does nothing if the operator moved on first.
 */
export function focusWhenRemoved(next: () => HTMLElement | null | undefined) {
  return (element: HTMLElement) => {
    let held = element.contains(document.activeElement);
    // A browser can send focusout for a removed element, so watch where focus or the pointer goes.
    // A prevented mousedown does not move focus.
    const observe = (event: Event) => {
      const inside = event.target instanceof Node && element.contains(event.target);
      if (inside || !event.defaultPrevented) held = inside;
    };
    document.addEventListener('focusin', observe);
    document.addEventListener('mousedown', observe);
    return () => {
      document.removeEventListener('focusin', observe);
      document.removeEventListener('mousedown', observe);
      if (!held) return;
      const visit = route.capture();
      void tick().then(() => {
        if (visit.current() && document.activeElement === document.body) next()?.focus();
      });
    };
  };
}
