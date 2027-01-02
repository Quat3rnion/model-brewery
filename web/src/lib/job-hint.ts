export function jobFixHint(
  error: string | null | undefined,
  host?: string,
  jobId?: string,
): { text: string; href?: string; label?: string; path?: string } | null {
  if (!error) return null;
  const infrastructure = host
    ? `#/settings/infrastructure?host=${encodeURIComponent(host)}&section=policy`
    : '#/settings/infrastructure';
  if (
    /no space left on device|not enough (free |disk )?space|insufficient (free |disk )?space|disk space is insufficient/i.test(
      error,
    )
  ) {
    return {
      text: 'Free space on the host before you try again.',
      href: infrastructure,
      label: 'Infrastructure settings',
    };
  }
  if (
    /safetensors (source requires a valid immutable publication|immutable publication could not be verified)/i.test(
      error,
    )
  ) {
    return {
      text: 'Select a verified SafeTensors source in Weights before you try again.',
      href: '#/weights',
      label: 'Weights',
    };
  }
  if (/^Update the worker on this host\./.test(error)) {
    const section =
      /weight editor/.test(error) && host
        ? infrastructure.replace('section=policy', 'section=weights')
        : '#/settings/infrastructure';
    return {
      text: 'The worker on this host is older than the controller.',
      href: section,
      label: 'Infrastructure settings',
    };
  }
  if (/permission denied/i.test(error)) {
    return {
      text: 'Check that the worker has permission to read the input and write the output.',
      href: infrastructure,
      label: 'Infrastructure settings',
    };
  }
  // The worker keeps this log private, so name the file and do not show its content.
  if (/engine-stderr\.log/.test(error) && jobId) {
    return {
      text: `The engine wrote the cause to a log that stays on the worker. On ${host ? `host ${host}` : 'the worker host'}, read this file. <root> is the "root" directory in the worker configuration.`,
      path: `<root>/jobs/${jobId}/engine-stderr.log`,
    };
  }
  return null;
}
