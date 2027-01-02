import type { FixReason, Host } from './types';

export interface Blocker {
  text: string;
  field?: string;
  host?: string;
  fixAnchor?: string;
}

export function blockerText({ text, host }: Blocker): string {
  const message = text.trim();
  return `${host ? `${host}: ` : ''}${message}${/[.!?]$/.test(message) ? '' : '.'}`;
}

export function visibleBlockers(
  blockers: Blocker[],
  touched: Readonly<Record<string, boolean>>,
  attempted = false,
): Blocker[] {
  return attempted
    ? blockers
    : blockers.filter(({ field }) => field !== undefined && touched[field] === true);
}

export function fieldError(blockers: Blocker[], field: string): string | undefined {
  const first = blockers.find((blocker) => blocker.field === field);
  return first && blockerText(first);
}

export interface ReasonGroup {
  /** The reason without the host name. */
  text: string;
  first: FixReason;
  hosts: { id: string; name: string; reason: FixReason }[];
  /** The host can never do this work, so there is nothing to set up. */
  unsupported: boolean;
}

/** Put equal reasons of several hosts together. The host comes from the fix link. */
export function groupReasons(reasons: readonly FixReason[], hosts: readonly Host[]): ReasonGroup[] {
  const groups = new Map<string, ReasonGroup>();
  for (const reason of reasons) {
    const id = new URLSearchParams(reason.fix_anchor.split('?')[1]).get('host');
    const name = id && (hosts.find((h) => h.id === id)?.name ?? id);
    const text = name
      ? reason.text
          .replace(`${name}: `, '')
          .replace(`Hosts > ${name} >`, 'Hosts > the host >')
          .replace(`Settings for ${name}.`, 'Settings for the host.')
      : reason.text;
    let group = groups.get(text);
    if (!group)
      groups.set(
        text,
        (group = {
          text,
          first: reason,
          hosts: [],
          unsupported: /does not support this operation/i.test(text),
        }),
      );
    if (id && name && !group.hosts.some((h) => h.id === id)) group.hosts.push({ id, name, reason });
  }
  return [...groups.values()];
}
