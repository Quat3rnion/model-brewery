import { describe, expect, it } from 'vitest';
import { reuse } from './reuse';

describe('reuse', () => {
  it('returns the previous value when the content is the same', () => {
    const a = { jobs: [{ id: 'a', options: { n: [1, 2] } }], error: null };
    expect(reuse(a, structuredClone(a))).toBe(a);
  });
  it('replaces only what changed and matches rows by ID', () => {
    const a = {
      hosts: [{ id: 'h' }],
      jobs: [
        { id: 'a', state: 'running' },
        { id: 'b', state: 'queued' },
      ],
    };
    const b = reuse(a, {
      hosts: [{ id: 'h' }],
      jobs: [
        { id: 'c', state: 'queued' },
        { id: 'a', state: 'running' },
        { id: 'b', state: 'running' },
      ],
    });
    expect(b.hosts).toBe(a.hosts);
    expect(b.jobs[1]).toBe(a.jobs[0]);
    expect(b.jobs[2]).not.toBe(a.jobs[1]);
    expect(b.jobs.map((j) => j.state)).toEqual(['queued', 'running', 'running']);
  });
  it('sees removed rows, removed keys and a change of order', () => {
    const rows = [{ id: 'a' }, { id: 'b' }];
    expect(reuse(rows, [{ id: 'a' }])).toEqual([{ id: 'a' }]);
    expect(reuse(rows, [{ id: 'b' }, { id: 'a' }])).toEqual([{ id: 'b' }, { id: 'a' }]);
    expect(reuse({ a: 1, b: 2 }, { a: 1 })).toEqual({ a: 1 });
    expect(reuse({ a: undefined }, { b: undefined })).toEqual({ b: undefined });
    expect(reuse([1], null)).toBeNull();
  });
});
