import { expect, it } from 'vitest';
import { groupReasons } from './blockers';
import type { Host } from './types';

const hosts = Array.from({ length: 12 }, (_, i) => ({ id: `h${i}`, name: `Host ${i}` })) as Host[];
const reason = (i: number, text: string) => ({
  text: `${text} Turn it on in Settings > Hosts > Host ${i} > Policy.`,
  fix_anchor: `#/settings/infrastructure?host=h${i}`,
});

it('gives one reason for twelve hosts with the same reason', () => {
  const groups = groupReasons(
    hosts.map((_, i) => reason(i, 'Configure the runtime.')),
    hosts,
  );
  expect(groups).toHaveLength(1);
  expect(groups[0].text).toBe(
    'Configure the runtime. Turn it on in Settings > Hosts > the host > Policy.',
  );
  expect(groups[0].hosts.map((h) => h.name)).toEqual(hosts.map((h) => h.name));
});

it('separates hosts that cannot do the work, and keeps a reason without a host', () => {
  const groups = groupReasons(
    [
      reason(1, 'Dedicated worker does not support this operation.'),
      { text: 'Configure a host.', fix_anchor: '#/settings' },
    ],
    hosts,
  );
  expect(groups.map((g) => [g.unsupported, g.hosts.length])).toEqual([
    [true, 1],
    [false, 0],
  ]);
});
