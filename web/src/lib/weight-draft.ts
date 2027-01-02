import { MAX_EDITS, type Edit } from './weights';

export interface DraftEdit extends Edit {
  observed?: { before: number; sha: string; packed: boolean };
  /** The number that the operator typed, when the tensor type cannot store it. `value` is the stored form. */
  requested?: number;
}

/** The edit that a proposal sends. The worker rounds the typed number and reports both values. */
export const requestedEdit = ({ tensor, index, op, value, requested }: DraftEdit): Edit => ({
  tensor,
  index,
  op,
  value: requested ?? value,
});

/** Put the edits of a failed proposal back. Newer edits of the same cells stay. Returns the number restored. */
export function restoreDraftEdits(
  draft: Map<string, DraftEdit>,
  edits: readonly DraftEdit[],
): number {
  let restored = 0;
  for (const edit of edits) {
    if (draft.size >= MAX_EDITS) break;
    if (draft.has(editKey(edit))) continue;
    draft.set(editKey(edit), edit);
    restored += 1;
  }
  return restored;
}

export const editKey = ({ tensor, index }: Pick<Edit, 'tensor' | 'index'>) =>
  `${tensor}|${index.join(',')}`;

/** Add typed edits as a group, or leave the draft unchanged. */
export function addDraftEdits(draft: Map<string, DraftEdit>, edits: Edit[]): string | null {
  const keys = edits.map(editKey);
  if (new Set(keys).size !== keys.length || keys.some((key) => draft.has(key))) {
    return 'A tensor and coordinate can appear only once. Remove the duplicate edit first.';
  }
  if (draft.size + edits.length > MAX_EDITS)
    return `Use at most ${MAX_EDITS} edits in one proposal.`;
  edits.forEach((edit, i) => draft.set(keys[i], edit));
  return null;
}

export interface CellChange {
  index: number[];
  before: number;
  /** Null: the tensor type cannot store the value. */ after: number | null;
  typed?: number;
}

/** Check a bulk change before it starts. A change that does not fit must not change any cell. */
export function planChanges(
  draft: ReadonlyMap<string, DraftEdit>,
  tensor: string,
  cells: readonly CellChange[],
) {
  const changes: (CellChange & { after: number })[] = [];
  let range = 0,
    text = 0,
    added = 0,
    freed = 0;
  for (const { after, ...cell } of cells) {
    const current = draft.get(editKey({ tensor, index: cell.index }));
    if (current && !current.observed) text++;
    else if (after === null) range++;
    else {
      changes.push({ ...cell, after });
      if (!current && after !== cell.before) added++;
      else if (current && after === cell.before) freed++;
    }
  }
  const room = MAX_EDITS - draft.size + freed;
  return { changes, range, text, added, room, fits: added <= room };
}
