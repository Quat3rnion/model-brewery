import { describe, expect, it } from 'vitest';
import { LeftHistory, parse } from './route.svelte';

describe('hash routes', () => {
  it('uses Library only for the empty route and known Library links', () => {
    expect(parse('').view).toBe('library');
    expect(parse('#/library?entry=source-a').view).toBe('library');
    expect(parse('#/unknown?entry=source-a').view).toBe('not-found');
    expect(parse('#/library/unknown').view).toBe('not-found');
  });

  it('accepts both job routes and rejects missing or malformed IDs', () => {
    const detail = { view: 'job', jobId: 'encoded/id' };
    expect(parse('#/jobs/encoded%2Fid')).toEqual(detail);
    expect(parse('#/job/encoded%2Fid?filter=a')).toEqual(detail);
    for (const hash of ['#/jobs/', '#/job/%FF', '#/jobs/id/other']) {
      expect(parse(hash)).toEqual({ view: 'not-found', jobId: null });
    }
  });

  it('keeps exact Settings fix routes recognized', () => {
    expect(parse('#/settings/evaluation?host=worker-a').view).toBe('settings');
    expect(parse('#/settings/infrastructure?host=worker-b&section=policy').view).toBe('settings');
  });
});

describe('LeftHistory', () => {
  it('evicts the least recently used entries beyond its cap', () => {
    const left = new LeftHistory(3);
    left.set('a', { y: 10, link: '#/jobs/1', top: 20 });
    left.set('b', { y: 20, link: '#/jobs/2', top: 30 });
    left.set('c', { y: 30, link: '#/jobs/3', top: 40 });
    // Reading 'a' refreshes its recency so 'b' becomes the oldest.
    expect(left.get('a')).toEqual({ y: 10, link: '#/jobs/1', top: 20 });
    left.set('d', { y: 40, link: '#/jobs/4', top: 50 });
    expect(left.size).toBe(3);
    expect(left.get('b')).toBeNull();
    expect(left.get('a')).not.toBeNull();
    expect(left.get('c')).not.toBeNull();
    expect(left.get('d')).not.toBeNull();
  });
});
