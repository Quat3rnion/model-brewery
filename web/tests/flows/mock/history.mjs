// The bounded reads of crates/controller/src/store/history.rs.
export const ENDED_KEPT = 200;
const ENDED = ['succeeded', 'failed', 'cancelled'];
const ACTIVE = ['queued', 'running'];
const STATES = [...ENDED, ...ACTIVE, 'active', 'ended'];
const ended = (row) => ENDED.includes(row.state);

/** Rows that are not ended, and the ones that ended last, in submission order. */
export function snapshot(rows, endedAt) {
  const kept = new Set(
    rows
      .map((row, seq) => ({ row, seq }))
      .filter(({ row }) => ended(row))
      .sort((a, b) => endedAt(b.row) - endedAt(a.row) || b.seq - a.seq)
      .slice(0, ENDED_KEPT)
      .map(({ row }) => row),
  );
  return rows.filter((row) => !ended(row) || kept.has(row));
}
export const endedTotal = (rows) => rows.filter(ended).length;

/** One page, newest first. `filters` maps each allowed query name to its test. Returns an error text for a bad query. */
export function page(rows, search, filters) {
  const query = new URLSearchParams(search);
  for (const name of query.keys()) {
    if (![...Object.keys(filters), 'state', 'prefix', 'limit', 'cursor'].includes(name))
      return { error: `unknown field \`${name}\`` };
  }
  const state = query.get('state');
  if (state !== null && !STATES.includes(state)) return { error: 'unknown state filter' };
  const prefix = query.get('prefix');
  if (prefix !== null && !/^[0-9A-Za-z-]{1,64}$/.test(prefix))
    return { error: 'prefix must be 1 to 64 letters, digits or hyphens' };
  const limit = Number(query.get('limit') ?? 50);
  if (!Number.isInteger(limit) || limit < 1 || limit > 200)
    return { error: 'limit must be from 1 to 200' };
  const cursor = query.get('cursor');
  if (cursor !== null && !/^\d+$/.test(cursor))
    return { error: 'cursor must come from next_cursor' };
  if (query.has('input_id') && !query.has('kind')) return { error: 'input_id needs a kind filter' };
  const found = rows
    .map((row, seq) => ({ row, seq }))
    .reverse()
    .filter(
      ({ row, seq }) =>
        (cursor === null || seq < Number(cursor)) &&
        (prefix === null || row.id.startsWith(prefix)) &&
        (state === null ||
          (state === 'ended'
            ? ended(row)
            : state === 'active'
              ? ACTIVE.includes(row.state)
              : row.state === state)) &&
        Object.entries(filters).every(
          ([name, test]) => !query.has(name) || test(row, query.get(name)),
        ),
    );
  const shown = found.slice(0, limit);
  return {
    rows: shown.map(({ row }) => row),
    next: found.length > limit ? String(shown.at(-1).seq) : null,
  };
}
