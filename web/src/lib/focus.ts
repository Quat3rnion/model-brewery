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

/** Bring a heading to the top of the window and focus it, for a part that opens below the control. */
export async function openAt(heading: () => HTMLElement | null | undefined) {
  await tick();
  const el = heading();
  el?.scrollIntoView({ block: 'start' });
  el?.focus({ preventScroll: true });
}

/**
 * Run an action whose button is disabled or removed while it runs. If focus was
 * on that button, put it back there, or on the next control when the button is gone.
 */
export async function keepFocus<T>(action: () => Promise<T>, next: () => HTMLElement | null | undefined): Promise<T> {
  const trigger = document.activeElement;
  try {
    return await action();
  } finally {
    await tick();
    if (trigger instanceof HTMLElement && trigger !== document.body && document.activeElement === document.body) {
      if (trigger.isConnected && !trigger.matches(':disabled')) trigger.focus({ preventScroll: true });
      if (document.activeElement === document.body) next()?.focus();
    }
  }
}
