import { afterEach, expect, it, vi } from 'vitest';
import { api, rejectedSubmission, submissionError, writeRefused } from './api';
import { readRelease } from './release.svelte';

afterEach(() => {
  vi.unstubAllGlobals();
});
const answer = (status: number, body: unknown, headers = {}) =>
  vi.stubGlobal(
    'fetch',
    vi.fn(
      async () =>
        new Response(JSON.stringify(body), {
          status,
          headers: { 'Content-Type': 'application/json', 'Brewery-Error': '1', ...headers },
        }),
    ),
  );
const caught = (p: Promise<unknown>) =>
  p.then(
    () => null,
    (e: unknown) => e,
  );

it('a write that a release drain refuses says so, and it is not an unknown outcome', async () => {
  const notified = vi.fn();
  writeRefused.add(notified);
  answer(503, {
    error: 'Controller is draining for release activation; check /api/releases/activation.',
  });
  const error = await caught(api.addPrompt({ name: 'a', text: 'b' }));
  expect(rejectedSubmission(error)).toBe(true);
  expect(submissionError(error)).toBe(
    'The controller is installing a release and accepts no new work now. It did not accept this request. Send it again after the update ends.',
  );
  expect(notified).toHaveBeenCalledTimes(1);
  writeRefused.delete(notified);
});

it('another 503, or one from a proxy, stays an unknown outcome', async () => {
  answer(503, { error: 'scratch editor is busy' });
  expect(rejectedSubmission(await caught(api.addPrompt({ name: 'a', text: 'b' })))).toBe(false);
  answer(503, { error: 'draining for release activation' }, { 'Brewery-Error': '' });
  expect(rejectedSubmission(await caught(api.addPrompt({ name: 'a', text: 'b' })))).toBe(false);
});

it('reads only the release states that refuse work', () => {
  expect(
    readRelease({ state: 'draining', message: 'Waiting', release: 'abc', busy: true }),
  ).toEqual({
    state: 'draining',
    label: 'Waiting for running work',
    release: 'abc',
    message: 'Waiting',
    busy: true,
  });
  for (const state of ['idle', 'disabled', 'succeeded', 'aborted', 'rolled_back', 'constructor'])
    expect(readRelease({ state })).toBeNull();
});
