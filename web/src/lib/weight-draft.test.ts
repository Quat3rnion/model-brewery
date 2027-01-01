import { expect, it } from 'vitest';
import { editKey, requestedEdit, restoreDraftEdits, type DraftEdit } from './weight-draft';
import { MAX_EDITS } from './weights';

const edit = (i: number, value = 1, over: Partial<DraftEdit> = {}): DraftEdit => ({
  tensor: 't',
  index: [i],
  op: 'set',
  value,
  ...over,
});

it('sends the typed number, not its stored form', () => {
  expect(
    requestedEdit(
      edit(0, 0.0999755859375, {
        requested: 0.1,
        observed: { before: 1, sha: 'a', packed: false },
      }),
    ),
  ).toEqual({ tensor: 't', index: [0], op: 'set', value: 0.1 });
  expect(requestedEdit(edit(0, 0.5)).value).toBe(0.5);
});

it('gives failed edits back and keeps newer edits', () => {
  const draft = new Map([[editKey(edit(1)), edit(1, 7)]]);
  expect(restoreDraftEdits(draft, [edit(0), edit(1, 3)])).toBe(1);
  expect([...draft.values()].map((e) => [e.index[0], e.value])).toEqual([
    [1, 7],
    [0, 1],
  ]);
});

it('stays within the edit limit', () => {
  const draft = new Map<string, DraftEdit>();
  expect(
    restoreDraftEdits(
      draft,
      Array.from({ length: MAX_EDITS + 5 }, (_, i) => edit(i)),
    ),
  ).toBe(MAX_EDITS);
});
