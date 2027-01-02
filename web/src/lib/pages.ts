/**
 * Rows of a newest-first list after the newest page was read again. Rows that
 * moved off that page stay, so the pages that were read before stay joined.
 */
export function mergeNewest<T extends { id: string }>(
  known: readonly T[],
  newest: readonly T[],
): T[] {
  const ids = new Set(newest.map((row) => row.id));
  return [...newest, ...known.filter((row) => !ids.has(row.id))];
}

/** Rows after an older page was read. */
export function appendOlder<T extends { id: string }>(
  known: readonly T[],
  older: readonly T[],
): T[] {
  const ids = new Set(known.map((row) => row.id));
  return [...known, ...older.filter((row) => !ids.has(row.id))];
}
