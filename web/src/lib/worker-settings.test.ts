import { describe, expect, it } from 'vitest';
import type { WorkerLane } from './contract.gen';
import { ApiError, api, rejectedSubmission } from './api';
import {
  SETTINGS,
  changedFields,
  compose,
  convert,
  editValue,
  fromQuantity,
  isCheckOf,
  laneForSection,
  matches,
  needsRecord,
  outsideModels,
  preparation,
  readLanes,
  settingLabel,
  showValue,
  toQuantity,
  tooOld,
  toolAnswer,
  toolFamilies,
  toolLabel,
  uncheckedTools,
  verifiedText,
  weightFix,
} from './worker-settings';

const GiB = 1024 ** 3;
const setting = (name: string) => SETTINGS.find((s) => s.name === name)!;
const lane = (over: Partial<WorkerLane> = {}): WorkerLane => ({
  id: 'editor',
  label: 'Weight editor',
  revision: 2,
  status: 'verified',
  requested: {},
  proofs: [],
  fields: SETTINGS.map((s) => ({ name: s.name, group: s.section, editable: true })),
  ...over,
});

describe('units', () => {
  it('reads and writes sizes and times in units of a person', () => {
    expect(fromQuantity(setting('min_free_ram_bytes'), { text: '1.5', unit: 'GiB' })).toBe(
      1.5 * GiB,
    );
    expect(fromQuantity(setting('engine_deadline_secs'), { text: '2', unit: 'days' })).toBe(172800);
    expect(toQuantity(setting('engine_stall_secs'), 5400)).toEqual({ text: '1.5', unit: 'hours' });
    expect(toQuantity(setting('disk_reserve_bytes'), 0)).toEqual({ text: '0', unit: 'GiB' });
    expect(showValue(setting('engine_deadline_secs'), 3600)).toBe('1 hour');
    expect(showValue(setting('disk_reserve_bytes'), 16 * GiB)).toBe('16 GiB');
    expect(showValue(setting('verify_bytes'), 1)).toBe('1 byte');
  });
  it('keeps the exact number when only the unit changes', () => {
    const s = setting('engine_stall_secs');
    for (const n of [100, 7, 86399])
      for (const unit of s.units!) expect(fromQuantity(s, convert(n, unit))).toBe(n);
    expect(fromQuantity(setting('verify_bytes'), convert(1, 'MiB'))).toBe(1);
  });
  it('refuses text that is not a plain number', () => {
    for (const text of ['', '-1', '1e3', '4 GiB', 'x'])
      expect(fromQuantity(setting('min_free_ram_bytes'), { text, unit: 'GiB' })).toBeNull();
    expect(fromQuantity(setting('cpu_threads'), { text: '2.5', unit: '' })).toBeNull();
  });
});

describe('drafts', () => {
  const saved = lane({
    requested: {
      cpu_threads: 8,
      formats: { visual: true, hgn: false },
      tools: { gguf_quantizer: { path: '/opt/q', sha256: 'a'.repeat(64) } },
    },
  });
  it('changes only the edited fields of the latest saved settings', () => {
    const { overrides, errors } = compose(saved, {
      'formats.hgn': null,
      min_free_ram_bytes: { text: '4', unit: 'GiB' },
      directories: ['/models'],
    });
    expect(errors).toEqual({});
    expect(overrides).toEqual({
      cpu_threads: 8,
      formats: { visual: true },
      min_free_ram_bytes: 4 * GiB,
      directories: ['/models'],
      tools: saved.requested.tools,
    });
    expect(saved.requested.formats).toEqual({ visual: true, hgn: false });
  });
  it('a reset removes the override, and an empty group', () => {
    expect(
      compose(saved, {
        cpu_threads: null,
        'formats.visual': null,
        'formats.hgn': null,
        'tools.gguf_quantizer': null,
      }).overrides,
    ).toEqual({});
  });
  it('counts a field as changed only when the value differs or the text is not valid', () => {
    expect(
      changedFields(saved, {
        cpu_threads: { text: '8', unit: '' },
        'formats.visual': true,
        concurrency: null,
      }),
    ).toEqual([]);
    expect(
      changedFields(saved, { cpu_threads: { text: 'many', unit: '' }, 'formats.hgn': true }),
    ).toEqual(['cpu_threads', 'formats.hgn']);
  });
  it('names the bounds of the worker in an error', () => {
    const bounded = lane({
      fields: [{ name: 'cpu_threads', group: 'resources', editable: true, min: 1, max: 12 }],
    });
    expect(compose(bounded, { cpu_threads: { text: '13', unit: '' } }).errors).toEqual({
      cpu_threads: 'Enter a whole number from 1 to 12.',
    });
  });
  it('asks for a check of each new tool path, not of a saved one', () => {
    expect(
      uncheckedTools(saved, {
        'tools.gguf_quantizer': { path: '/opt/q' },
        'tools.weight_edit': { path: '/opt/e' },
        'tools.eval': null,
      }),
    ).toEqual(['tools.weight_edit']);
  });
  it('does not take an answer for another path', () => {
    const answered = {
      overrides: { cpu_threads: 2, tools: { eval: { path: '/opt/old' } } },
      status: 'verified' as const,
      effective: {
        values: {},
        bounds: {},
        supported: [],
        directories: [],
        worker_build: '1',
        protocol: 3,
        tools: { eval: { requested_path: '/opt/old', ok: true } },
      },
    };
    expect(isCheckOf(answered, { tools: { eval: { path: '/opt/old' } }, cpu_threads: 2 })).toBe(
      true,
    );
    expect(isCheckOf(answered, { cpu_threads: 2 })).toBe(false);
    expect(toolAnswer(answered, 'tools.eval', '/opt/new')).toBeNull();
    expect(toolAnswer(answered, 'tools.eval', '/opt/old')?.ok).toBe(true);
  });
});

it('says when the worker limited a value and when it follows its default', () => {
  expect(verifiedText(setting('cpu_threads'), { value: 4, source: 'clamped' }, 8)).toBe(
    '4, limited by the worker (you asked for 8)',
  );
  expect(verifiedText(setting('cpu_threads'), { value: 4, source: 'baseline' })).toBe(
    '4, the worker’s default',
  );
});

it('names tools for a person and puts each one in one family', () => {
  expect(toolLabel('gguf_llama_server')).toBe('GGUF llama server');
  expect(toolLabel('llama_cpp')).toBe('llama.cpp');
  const groups = toolFamilies([
    'tools.gguf_python',
    'tools.gguf_split',
    'tools.weight_edit',
    'tools.new_thing',
  ]);
  expect(groups).toEqual([
    { family: 'Weight editing', tools: ['tools.weight_edit'] },
    { family: 'GGUF and llama.cpp', tools: ['tools.gguf_python', 'tools.gguf_split'] },
    { family: 'Other', tools: ['tools.new_thing'] },
  ]);
});

it('opens the lane that reads weights, and tells an old worker from a new one', () => {
  const worker = lane({
    id: 'worker',
    fields: [{ name: 'cpu_threads', group: 'resources', editable: true }],
  });
  expect(laneForSection([worker, lane()], 'weight-reading', 'worker')?.id).toBe('editor');
  expect(laneForSection([worker, lane()], 'resources', 'editor')?.id).toBe('editor');
  expect(tooOld(lane({ status: 'unsupported' }))).toBe(true);
  expect(tooOld(lane())).toBe(false);
  expect(readLanes(undefined)).toBeNull();
  expect(readLanes([{ id: 'editor' }, lane()])).toHaveLength(1);
});

it('names the registered models that a folder list leaves out, by the rule of the controller', () => {
  const model = (id: string, path: string, over = {}) => ({
    id,
    name: id,
    host: 'frame',
    kind: 'hf',
    path,
    ...over,
  });
  const models = [
    model('in', '/models/a'),
    model('root', '/models'),
    model('near', '/models-old/a'),
    model('up', '/models/../etc/a'),
    model('output', '/state/a', { job_id: 'j' }),
    model('other', '/x', { host: 'b' }),
    model('kind', '/x', { kind: 'imatrix' }),
  ];
  expect(outsideModels(models, 'frame', ['/models/']).map((m) => m.id)).toEqual(['near', 'up']);
  expect(outsideModels(models, 'frame', []).map((m) => m.id)).toEqual(['in', 'root', 'near', 'up']);
});

it('search needs each word', () => {
  expect(matches('free ram', 'Free RAM to keep', 'memory')).toBe(true);
  expect(matches('free disk', 'Free RAM to keep')).toBe(false);
});

describe('preparation', () => {
  const model = { id: 'm', host: 'frame', path: '/m', kind: 'hf' };
  const proof = {
    model_id: 'm',
    bundle_sha256: 'a'.repeat(64),
    bytes: 1,
    members: 1,
    completed_at_ms: 1,
    state: 'changed' as const,
  };
  const job = (state: string, created_at: number) => ({
    id: `${created_at}`,
    kind: 'weight_prepare',
    host: 'frame',
    input_ids: ['m'],
    state,
    created_at,
  });
  it('gives the state of the newest evidence', () => {
    expect(preparation(lane(), model, []).state).toBe('none');
    expect(preparation(lane(), model, [job('failed', 1)]).state).toBe('failed');
    expect(preparation(lane(), model, [job('cancelled', 1)]).state).toBe('none');
    expect(
      preparation(lane({ proofs: [proof] }), model, [job('failed', 1), job('running', 2)]).state,
    ).toBe('preparing');
    expect(preparation(lane({ proofs: [proof] }), model, [job('succeeded', 1)]).state).toBe(
      'changed',
    );
    expect(preparation(lane(), model, [{ ...job('running', 1), host: 'other' }]).state).toBe(
      'none',
    );
  });
  it('an unknown size counts as large', () => {
    expect(needsRecord(model)).toBe(true);
    expect(needsRecord({ ...model, kind: 'safetensors', bytes: 453864 })).toBe(false);
    expect(needsRecord({ ...model, kind: 'gguf' })).toBe(false);
  });
});

it('links each failed weight read to its setting', () => {
  const job = {
    kind: 'weight_inspect',
    state: 'failed',
    host: 'frame b',
    input_ids: ['m'],
    error: 'x',
  };
  const href = '#/settings/infrastructure?host=frame%20b&section=weight-reading&model=m';
  for (const error_code of [
    'weight_prepare_required',
    'weight_source_changed',
    'weight_proof_invalid',
    'setting_unavailable',
  ] as const)
    expect(weightFix({ ...job, error_code })?.href).toBe(href);
  const old = {
    ...job,
    error:
      'Worker could not prepare the inputs; check source access, target storage and worker configuration',
  };
  expect(weightFix(old)?.href).toBe(href);
  expect(weightFix({ ...old, kind: 'compare' })).toBeNull();
  expect(weightFix(job)).toBeNull();
});

it('an error reply keeps its code and field', async () => {
  const fetch = globalThis.fetch;
  globalThis.fetch = async () =>
    new Response(JSON.stringify({ error: 'no', code: 'invalid_setting', field: 'cpu_threads' }), {
      status: 422,
      headers: { 'Content-Type': 'application/json', 'Brewery-Error': '1' },
    });
  try {
    const error = await api.adminAction({}).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ code: 'invalid_setting', field: 'cpu_threads' });
    expect(rejectedSubmission(error)).toBe(true);
  } finally {
    globalThis.fetch = fetch;
  }
});

it('names the device choice and keeps the automatic one', () => {
  const device = SETTINGS.find((s) => s.name === 'answer_device')!;
  expect(['gpu', 'cpu', null, undefined].map((v) => showValue(device, v))).toEqual([
    'GPU',
    'CPU',
    'Automatic',
    'Automatic',
  ]);
  const lane = { requested: {}, fields: [] } as unknown as Parameters<typeof editValue>[0];
  expect(editValue(lane, 'answer_device', 'gpu')).toEqual({ value: 'gpu' });
  expect(editValue(lane, 'answer_device', null)).toEqual({});
  expect(compose(lane, { answer_device: 'cpu' }).overrides).toEqual({ answer_device: 'cpu' });
});

it('edits the GPU libraries as one path on each line', () => {
  const libraries = SETTINGS.find((s) => s.name === 'gpu_libraries')!;
  const lane = {
    requested: { gpu_libraries: ['/opt/rocm/lib'] },
    fields: [],
  } as unknown as Parameters<typeof editValue>[0];
  expect(
    editValue(lane, 'gpu_libraries', ['/opt/rocm/lib', ' /usr/share/libdrm/amdgpu.ids ', '']),
  ).toEqual({ value: ['/opt/rocm/lib', '/usr/share/libdrm/amdgpu.ids'] });
  expect(editValue(lane, 'gpu_libraries', ['', ' '])).toEqual({});
  expect(editValue(lane, 'gpu_libraries', ['rocm/lib']).error).toMatch(/absolute path/);
  expect(compose(lane, { gpu_libraries: null }).overrides).toEqual({});
  // The worker reports one joined value; a draft holds the list.
  expect(showValue(libraries, '/opt/rocm/lib:/usr/x')).toBe('/opt/rocm/lib, /usr/x');
  expect(showValue(libraries, ['/opt/rocm/lib'])).toBe('/opt/rocm/lib');
  expect(showValue(libraries, null)).toBe('Not set');
});

it('names the GPU queue for what it reserves', () => {
  expect(toolLabel('exl3_gpu_queue')).toBe('GPU queue');
  expect(toolFamilies(['tools.exl3_gpu_queue', 'tools.exl3_checkpoint'])).toEqual([
    { family: 'GPU', tools: ['tools.exl3_gpu_queue'] },
    { family: 'EXL3', tools: ['tools.exl3_checkpoint'] },
  ]);
  expect(settingLabel('offline_system_libraries')).toBe('System libraries of the offline tools');
});

it('handles live-daemon settings in human units and labels read-only pins', () => {
  expect(showValue(setting('live_lease_ttl_secs'), 60)).toBe('1 minute');
  expect(showValue(setting('live_lease_ttl_secs'), 15)).toBe('15 seconds');
  expect(showValue(setting('live_max_edit_bytes'), 67_108_864)).toBe('64 MiB');
  expect(showValue(setting('live_max_edit_bytes'), 4096)).toBe('4 KiB');
  expect(showValue(setting('live_random_controls_default'), 10)).toBe('10');
  expect(showValue(setting('live_drain_timeout_secs'), 15)).toBe('15 seconds');
  expect(showValue(setting('live_isolated_enabled'), false)).toBe('Off');
  expect(showValue(setting('live_isolated_enabled'), true)).toBe('On');

  const testLane = lane();
  expect(
    compose(testLane, {
      live_lease_ttl_secs: { text: '2', unit: 'minutes' },
      live_max_edit_bytes: { text: '64', unit: 'MiB' },
      live_random_controls_default: { text: '12', unit: '' },
      live_drain_timeout_secs: { text: '30', unit: 'seconds' },
      live_isolated_enabled: true,
    }),
  ).toEqual({
    errors: {},
    overrides: {
      live_lease_ttl_secs: 120,
      live_max_edit_bytes: 64 * 1024 ** 2,
      live_random_controls_default: 12,
      live_drain_timeout_secs: 30,
      live_isolated_enabled: true,
    },
  });

  expect(
    compose(testLane, {
      live_lease_ttl_secs: { text: '5', unit: 'seconds' },
      live_random_controls_default: { text: '2', unit: '' },
      live_drain_timeout_secs: { text: '0', unit: 'seconds' },
      live_max_edit_bytes: { text: '1', unit: 'KiB' },
    }).errors,
  ).toEqual({
    live_lease_ttl_secs: 'Enter a value from 15 seconds to 10 minutes.',
    live_random_controls_default: 'Enter a whole number from 3 to 20.',
    live_drain_timeout_secs: 'Enter a value from 1 second to 2 minutes.',
    live_max_edit_bytes: 'Enter a value from 4 KiB to 256 MiB.',
  });

  expect(settingLabel('BREWERY_LIVE_DAEMON_SOCKET')).not.toBe('BREWERY_LIVE_DAEMON_SOCKET');
  expect(settingLabel('BREWERY_LIVE_DAEMON_TOKEN_PATH')).not.toBe('BREWERY_LIVE_DAEMON_TOKEN_PATH');
  expect(settingLabel('BREWERY_LIVE_PROBE_IMAGE_ID')).not.toBe('BREWERY_LIVE_PROBE_IMAGE_ID');
  expect(settingLabel('BREWERY_LIVE_ALLOWED_CONTAINER_PREFIX')).not.toBe(
    'BREWERY_LIVE_ALLOWED_CONTAINER_PREFIX',
  );
});
