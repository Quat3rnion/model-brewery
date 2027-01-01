import { expect, it } from 'vitest';
import { Outcomes, outcomeText } from './outcomes';
import type { JobSummary } from './types';

const job = (id: string, state: string): JobSummary => ({
  id,
  kind: 'compare',
  state,
  input_ids: [],
});

it('reports each job once, and only when it ends after the first list', () => {
  const outcomes = new Outcomes();
  expect(outcomes.observe([job('old', 'failed'), job('a', 'running'), job('b', 'queued')])).toEqual(
    [],
  );
  expect(
    outcomes
      .observe([job('old', 'failed'), job('a', 'failed'), job('b', 'running')])
      .map((j) => j.id),
  ).toEqual(['a']);
  expect(outcomes.observe([job('old', 'failed'), job('a', 'failed'), job('b', 'running')])).toEqual(
    [],
  );
  expect(outcomes.observe([job('b', 'succeeded')]).map((j) => j.id)).toEqual(['b']);
});

it('names one or two jobs and counts more', () => {
  expect(outcomeText([job('a', 'failed')])).toBe('Prompt comparison a: Failed.');
  expect(outcomeText([job('a', 'failed'), job('b', 'succeeded'), job('c', 'succeeded')])).toBe(
    '3 jobs ended: 1 failed, 2 finished.',
  );
  expect(outcomeText([])).toBe('');
});
