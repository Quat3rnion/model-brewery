import { expect, it } from 'vitest';
import { jobFixHint } from './job-hint';

it('gives specific guidance and direct view links only for known errors', () => {
  expect(jobFixHint('write: No space left on device (os error 28)')).toMatchObject({
    text: 'Free space on the host before you try again.',
    href: '#/settings/infrastructure',
  });
  expect(
    jobFixHint(
      'SafeTensors source requires a valid immutable publication or an explicit verification allowance within the size limit',
    ),
  ).toMatchObject({
    text: 'Select a verified SafeTensors source in Weights before you try again.',
    href: '#/weights',
  });
  expect(jobFixHint('Unknown error')).toBeNull();
});

it('names the host and the file of the private engine log', () => {
  const error =
    'Native engine failed; inspect the private worker log (exit status: 2; engine-stderr.log)';
  const hint = jobFixHint(error, 'worker-b', 'job-1');
  expect(hint?.text).toContain('worker-b');
  expect(hint?.path).toBe('<root>/jobs/job-1/engine-stderr.log');
  expect(
    jobFixHint(`No space left on device. ${error}`, 'worker-b', 'job-1')?.path,
  ).toBeUndefined();
});

it('sends the reader to the control that updates an old worker', () => {
  expect(
    jobFixHint(
      'Update the worker on this host. Set up the weight editor again in Settings.',
      'worker-b',
    )?.href,
  ).toBe('#/settings/infrastructure?host=worker-b&section=weights');
  expect(
    jobFixHint(
      'Update the worker on this host. For an SSH host, plan and install the worker again.',
      'worker-b',
    )?.href,
  ).toBe('#/settings/infrastructure');
});
