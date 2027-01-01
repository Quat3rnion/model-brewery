type Row = Record<string, unknown>;
const plain = (v: unknown): v is Row => !!v && typeof v === 'object' && !Array.isArray(v);

/**
 * Return `previous` when `next` has the same content. Otherwise return `next`
 * with each unchanged part replaced by the previous object, so readers of
 * unchanged jobs, hosts or models do not run again. Rows with an ID are
 * matched by ID. `next` must be freshly parsed JSON; this changes it in place.
 */
export function reuse<T>(previous: unknown, next: T): T {
  if (Object.is(previous, next)) return next;
  if (Array.isArray(next) && Array.isArray(previous)) {
    const byId = new Map(
      previous.flatMap((row) =>
        plain(row) && typeof row.id === 'string' ? [[row.id, row] as const] : [],
      ),
    );
    let same = previous.length === next.length;
    for (let i = 0; i < next.length; i++) {
      const row: unknown = next[i];
      next[i] = reuse(
        plain(row) && typeof row.id === 'string' ? byId.get(row.id) : previous[i],
        row,
      );
      if (!Object.is(next[i], previous[i])) same = false;
    }
    return same ? (previous as T) : next;
  }
  if (plain(next) && plain(previous)) {
    const keys = Object.keys(next);
    let same = keys.length === Object.keys(previous).length;
    for (const key of keys) {
      (next as Row)[key] = reuse(previous[key], next[key]);
      if (!Object.hasOwn(previous, key) || !Object.is(next[key], previous[key])) same = false;
    }
    return same ? (previous as T) : next;
  }
  return next;
}
