import { readdirSync, readFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { kindTitle } from './format';

const crates = new URL('../../../crates/', import.meta.url);
const read = (path: string) => readFileSync(new URL(path, crates), 'utf8');

/** Each job kind that the controller accepts, and each kind that a crate names with a JOB constant. */
function kinds(): string[] {
  const list = /pub const KINDS: &\[&str\] = &\[([^\]]*)\]/.exec(
    read('controller/src/domain.rs'),
  )![1];
  const found = new Set([...list.matchAll(/"(\w+)"/g)].map((m) => m[1]));
  for (const crate of ['worker/src/', 'controller/src/']) {
    for (const file of readdirSync(new URL(crate, crates), { recursive: true }).map(String)) {
      if (!file.endsWith('.rs')) continue;
      for (const m of read(crate + file).matchAll(
        /const (?:JOB|REGISTER|PUBLISH|INSPECT|VERIFY): &str = "(\w+)"/g,
      ))
        found.add(m[1]);
    }
  }
  return [...found];
}

it('has a readable title for each job kind', () => {
  expect(kinds().length).toBeGreaterThan(30);
  expect(kinds().filter((kind) => kindTitle(kind) === kind)).toEqual([]);
});
