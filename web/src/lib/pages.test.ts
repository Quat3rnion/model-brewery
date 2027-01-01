import { expect, it } from 'vitest';
import { appendOlder, mergeNewest } from './pages';

const rows = (...ids: string[]) => ids.map((id) => ({ id, n: 0 }));
const ids = (list: { id: string }[]) => list.map((row) => row.id);

it('keeps rows that moved off the newest page, and takes the newest copy of a row', () => {
  const next = mergeNewest(rows('c', 'b', 'a'), [
    { id: 'd', n: 1 },
    { id: 'c', n: 1 },
  ]);
  expect(ids(next)).toEqual(['d', 'c', 'b', 'a']);
  expect(next[1].n).toBe(1);
});

it('adds an older page once', () => {
  expect(ids(appendOlder(rows('c', 'b'), rows('b', 'a')))).toEqual(['c', 'b', 'a']);
});
