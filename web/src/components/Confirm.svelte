<script lang="ts">
  // The one way to confirm an action: a trigger that opens a safe and a
  // dangerous choice in its place.
  // - The safe choice gets focus. Escape and the safe choice return focus to the trigger.
  // - The dangerous choice does not appear under the pointer, and a repeat of
  //   the click that opened the group does nothing.
  // - After the action, focus goes to the trigger. If the trigger is gone or
  //   disabled, focus goes to `next`, or to the page heading.
  import { tick, type Snippet } from 'svelte';
  import { errorText } from '../lib/api';
  import { focusWhenRemoved, pageHeading } from '../lib/focus';

  let {
    trigger, triggerLabel, name, keep, confirm, busyLabel, action, next,
    open = $bindable(false), disabled = false, blocked = false, small = true, boxed = false,
    triggerId, triggerClass = 'danger', describedby, title, children,
  }: {
    /** Text of the button that opens the choice. */
    trigger: string;
    /** Accessible name of the trigger, when its text does not name the object. */
    triggerLabel?: string;
    /** Accessible name of the group, for example "Confirm removal". */
    name: string;
    /** The safe choice, for example "Keep files". */
    keep: string;
    /** The dangerous choice. Name the action, not "OK". */
    confirm: string;
    busyLabel?: string;
    /** Return false to keep the choice open. A thrown error is shown in the group. */
    action: (event: MouseEvent) => unknown;
    /** Focus target when the trigger is gone or disabled after the action. */
    next?: () => HTMLElement | null | undefined;
    open?: boolean;
    /** Disables the trigger. */
    disabled?: boolean;
    /** Disables only the dangerous choice, for example while the object is in use. */
    blocked?: boolean;
    small?: boolean;
    /** Show the choice as a warning note. */
    boxed?: boolean;
    triggerId?: string;
    triggerClass?: string;
    describedby?: string;
    title?: string;
    /** One line on the consequence. */
    children?: Snippet;
  } = $props();

  const REPEAT_MS = 500;
  const SLOP_PX = 12;
  const NEAR_PX = 4;
  const uid = $props.id();
  let triggerButton: HTMLButtonElement | undefined = $state();
  let keepButton: HTMLButtonElement | undefined = $state();
  let confirmButton: HTMLButtonElement | undefined = $state();
  let busy = $state(false);
  let error = $state<string | null>(null);
  // How the two choices sit: in a row, in a reversed row, or in a column in either order.
  const LAYOUTS = ['', 'flip', 'column', 'column flip'];
  let layout = $state('');
  let from: { rect: DOMRect; time: number } | undefined = $state.raw();

  // Each part gives the focus target for the moment an update removes it.
  const target = () => next?.() ?? pageHeading();
  const afterTrigger = () => open ? keepButton : target();
  const afterGroup = () => triggerButton && !triggerButton.disabled ? triggerButton : target();

  async function ask(event: MouseEvent) {
    from = { rect: (event.currentTarget as HTMLElement).getBoundingClientRect(), time: performance.now() };
    error = null;
    open = true;
    const { detail, clientX: x, clientY: y } = event;
    // Use the first layout that keeps the dangerous choice away from the pointer.
    for (const choice of LAYOUTS) {
      layout = choice;
      await tick();
      // Scroll now. Focus would scroll after the check, and could move the choice under the pointer.
      confirmButton?.scrollIntoView({ block: 'nearest' });
      const b = confirmButton?.getBoundingClientRect();
      if (!b || !detail || x < b.left - NEAR_PX || x > b.right + NEAR_PX || y < b.top - NEAR_PX || y > b.bottom + NEAR_PX) return;
    }
  }

  /** True for the second click or tap of the press that opened the group. */
  function repeated(event: MouseEvent) {
    if (event.detail > 1) return true;
    if (event.detail === 0 || !from || performance.now() - from.time > REPEAT_MS) return false;
    const { left, right, top, bottom } = from.rect;
    return event.clientX > left - SLOP_PX && event.clientX < right + SLOP_PX
      && event.clientY > top - SLOP_PX && event.clientY < bottom + SLOP_PX;
  }

  function dismiss(event: MouseEvent) {
    if (!busy && !repeated(event)) open = false;
  }

  async function run(event: MouseEvent) {
    if (busy || blocked || repeated(event)) return;
    busy = true;
    error = null;
    try {
      if (await action(event) !== false) open = false;
    } catch (cause) {
      error = errorText(cause);
    } finally {
      busy = false;
    }
  }

  /** The second press can land beside the safe choice. Keep its focus. */
  function onmousedown(event: MouseEvent) {
    if (open && repeated(event)) event.preventDefault();
  }

  function onkeydown(event: KeyboardEvent) {
    if (event.key !== 'Escape' || busy) return;
    event.preventDefault();
    event.stopPropagation();
    open = false;
  }
</script>

<svelte:window onmousedowncapture={onmousedown} />

{#if open}
  <!-- svelte-ignore a11y_no_noninteractive_element_interactions (Escape is a shortcut for the safe button.) -->
  <div class="confirm {layout}" class:note={boxed} class:warn={boxed} role="group" aria-label={name}
    {onkeydown} {@attach focusWhenRemoved(afterGroup)}>
    {#if children}<div class="text {small && !boxed ? 'xs' : 'small'}" id="{uid}-text">{@render children()}</div>{/if}
    <div class="choices">
      <button type="button" class="btn" class:small bind:this={keepButton} aria-disabled={busy}
        aria-describedby={children ? `${uid}-text` : undefined}
        style:min-width={from && `${from.rect.width}px`} onclick={dismiss}>{keep}</button>
      <button type="button" class="btn danger" class:small bind:this={confirmButton} aria-disabled={busy || blocked} aria-busy={busy}
        onclick={run}>{busy && busyLabel ? busyLabel : confirm}</button>
    </div>
    {#if error}<p class="xs err break" role="alert">{error}</p>{/if}
  </div>
{:else}
  <button type="button" id={triggerId} class="btn {triggerClass}" class:small bind:this={triggerButton} {disabled} {title}
    aria-label={triggerLabel} aria-describedby={describedby} onclick={ask} {@attach focusWhenRemoved(afterTrigger)}>{trigger}</button>
{/if}

<style>
  .confirm {
    display: inline-flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 6px;
    min-width: 0;
    max-width: 100%;
    text-align: start;
    white-space: normal;
  }
  .note {
    display: flex;
  }
  .text {
    max-width: 60ch;
    color: var(--text-2);
  }
  .note .text {
    color: inherit;
  }
  .choices {
    display: flex;
    flex-wrap: wrap;
    gap: var(--s-2);
  }
  /* The trigger was at the right edge: keep the safe choice under the pointer. */
  .flip {
    align-items: flex-end;
    text-align: end;
  }
  .flip .choices {
    flex-direction: row-reverse;
  }
  .column .choices {
    flex-direction: column;
  }
  .column.flip {
    align-items: flex-start;
    text-align: start;
  }
  .column.flip .choices {
    flex-direction: column-reverse;
  }
  .err {
    color: var(--bad);
  }
</style>
