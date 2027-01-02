import { expect, it } from 'vitest';
// @ts-expect-error the generator is a plain Node script
import { outputs } from '../../scripts/contract.mjs';

it('the generated types and kind tables are current (npm run contract)', () => {
  const stale = outputs().filter(
    (file: { present: string; wanted: string }) => file.present !== file.wanted,
  );
  expect(stale.map((file: { path: string }) => file.path)).toEqual([]);
});
