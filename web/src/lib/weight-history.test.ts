import { expect, it } from 'vitest';
import { planChanges, type DraftEdit } from './weight-draft';
import { DraftHistory } from './weight-history.svelte';
import { MAX_EDITS } from './weights';

const observed = { before: 0, sha: 'a', packed: false };
const edit = (i: number, value = 1): DraftEdit => ({
  tensor: 't',
  index: [i],
  op: 'set',
  value,
  observed,
});
const fill = (n: number) => new Map(Array.from({ length: n }, (_, i) => [`t|${i}`, edit(i)]));

it('undoes the last action and a discard of the whole draft', () => {
  const draft = fill(2);
  const history = new DraftHistory(draft);
  history.record('nudge', () => {
    draft.set('t|0', edit(0, 5));
  });
  history.record('discard', () => draft.clear());
  expect(history.undo()).toBe('discard');
  expect([...draft.values()].map((e) => e.value)).toEqual([5, 1]);
  expect(history.undo()).toBe('nudge');
  expect([...draft.values()].map((e) => e.value)).toEqual([1, 1]);
  expect(history.undo()).toBeNull();
});

it('keeps no step for an action without a change, and one step for one slider move', () => {
  const draft = fill(1);
  const history = new DraftHistory(draft);
  history.record('set', () => {
    draft.set('t|0', edit(0));
  });
  expect(history.last).toBeNull();
  const move = {};
  for (const value of [2, 3, 4])
    history.record(
      'shift',
      () => {
        draft.set('t|0', edit(0, value));
      },
      move,
    );
  history.undo();
  expect(draft.get('t|0')?.value).toBe(1);
  expect(history.last).toBeNull();
});

it('refuses a bulk change that is larger than the room in the proposal', () => {
  const draft = fill(200);
  const cells = Array.from({ length: 100 }, (_, i) => ({ index: [i + 150], before: 0, after: 2 }));
  // 50 of the 100 cells are in the draft: 50 new edits fit in the 56 free places.
  expect(planChanges(draft, 't', cells)).toMatchObject({
    added: 50,
    room: MAX_EDITS - 200,
    fits: true,
  });
  const more = Array.from({ length: 60 }, (_, i) => ({ index: [i + 300], before: 0, after: 2 }));
  expect(planChanges(draft, 't', more)).toMatchObject({ added: 60, room: 56, fits: false });
});

it('reports range failures and text edits apart from the limit, and counts a reset as free room', () => {
  const draft = fill(MAX_EDITS);
  draft.set('t|0', { tensor: 't', index: [0], op: 'set', value: 1 });
  const plan = planChanges(draft, 't', [
    { index: [0], before: 0, after: 2 },
    { index: [1], before: 0, after: null },
    { index: [2], before: 0, after: 0 },
    { index: [900], before: 0, after: 3 },
  ]);
  expect(plan).toMatchObject({ text: 1, range: 1, added: 1, room: 1, fits: true });
  expect(plan.changes.map((c) => c.index[0])).toEqual([2, 900]);
});
