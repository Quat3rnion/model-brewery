// Worker lanes of the mock controller: the overlay of the requested settings,
// the checks, the update and the weight preparation.
const MiB = 1024 ** 2,
  GiB = 1024 ** 3;
export const TOOL_SHA = 'b'.repeat(64);
export const PIN = 'c'.repeat(64);
const checkedAt = Date.UTC(2026, 0, 1, 9);

const VALUES = {
  'formats.visual': true,
  'formats.packed': false,
  'formats.hgn': false,
  'formats.safetensors': true,
  verify_bytes: 64 * MiB,
  cpu_threads: 4,
  min_free_ram_bytes: 8 * GiB,
  disk_reserve_bytes: 16 * GiB,
  concurrency: 1,
  engine_deadline_secs: 86400,
  engine_stall_secs: 1800,
  engine_log_cap_bytes: 64 * MiB,
  gpu_libraries: null,
};
const BOUNDS = {
  cpu_threads: [1, 16],
  min_free_ram_bytes: [0, 128 * GiB],
  disk_reserve_bytes: [0, 1024 ** 5],
  concurrency: [1, 4],
  verify_bytes: [1, 64 * MiB],
  engine_deadline_secs: [1, 2592000],
  engine_stall_secs: [1, 2592000],
  engine_log_cap_bytes: [4096, 4 * GiB],
};
const TOOLS = {
  weight_edit: '/opt/brewery/bin/weight-edit',
  weight_tune: '/opt/brewery/bin/weight-tune',
  gguf_quantizer: '/opt/llama.cpp/bin/llama-quantize',
  gguf_llama_server: '/opt/llama.cpp/bin/llama-server',
  exl3_gpu_queue: null,
  qwen4_quantizer: '/opt/qwen4/bin/llama-quantize',
};
const group = (name) =>
  /^formats/.test(name) ? 'formats' : /^engine|^verify/.test(name) ? 'limits' : 'resources';
const FIXED = [
  {
    name: 'root',
    group: 'installation',
    editable: false,
    reason: 'Private state location. A change means a new installation.',
  },
  {
    name: 'BREWERY_HALOGEN_IMAGE_ID',
    group: 'installation',
    editable: false,
    reason: 'Mandated runtime pin.',
  },
  {
    name: 'tools.qsa_trainer',
    group: 'tools',
    editable: false,
    reason: 'QSA training is not configured on this worker.',
  },
];

/** What a worker answers for these overrides. */
function effective(overrides, supported) {
  const number = (name, asked) => {
    const [min, max] = BOUNDS[name];
    const value = Math.min(max, Math.max(min, asked));
    return { value, source: value === asked ? 'override' : 'clamped' };
  };
  const values = Object.fromEntries(
    Object.entries(VALUES).map(([name, baseline]) => {
      const asked = name.startsWith('formats.')
        ? overrides.formats?.[name.slice(8)]
        : overrides[name];
      return [
        name,
        asked === undefined
          ? { value: baseline, source: 'baseline' }
          : typeof asked === 'boolean'
            ? { value: asked, source: 'override' }
            : Array.isArray(asked)
              ? { value: asked.join(':'), source: 'override' }
              : number(name, asked),
      ];
    }),
  );
  const tools = Object.fromEntries(
    Object.entries(TOOLS).flatMap(([id, path]) => {
      const choice = overrides.tools?.[id];
      if (!path && !choice) return [];
      const wrong = choice?.path.includes('missing');
      return [
        [
          id,
          {
            ...(choice ? { requested_path: choice.path } : {}),
            ...(wrong ? {} : { resolved_path: choice?.path ?? path, sha256: TOOL_SHA }),
            ...(id === 'gguf_llama_server' ? { required_sha256: choice?.sha256 ?? TOOL_SHA } : {}),
            ok: !wrong,
            ...(wrong ? { reason: 'The file does not exist.' } : {}),
          },
        ],
      ];
    }),
  );
  return {
    values,
    tools,
    bounds: Object.fromEntries(
      Object.entries(BOUNDS).map(([name, [min, max]]) => [name, { min, max }]),
    ),
    supported,
    worker_build: '0.9.4+3f21c07',
    protocol: 3,
    directories: (overrides.directories ?? ['/models']).map((path) =>
      path.includes('missing')
        ? { path, ok: false, reason: 'The folder does not exist.' }
        : { path, ok: true },
    ),
  };
}

export function lane(id, label, fields = {}) {
  const names = [
    ...Object.keys(VALUES),
    'directories',
    ...Object.keys(TOOLS).map((tool) => `tools.${tool}`),
  ];
  const entry = {
    id,
    label,
    revision: 3,
    status: 'verified',
    requested: {},
    proofs: [],
    build: '0.9.4+3f21c07',
    fields: [
      ...names.map((name) => ({
        name,
        group: name.startsWith('tools.') ? 'tools' : group(name),
        editable: true,
        ...(BOUNDS[name] ? { min: BOUNDS[name][0], max: BOUNDS[name][1] } : {}),
      })),
      ...FIXED,
    ],
    update: { available: false, can_update: false, rollback_available: false },
    ...fields,
  };
  if (['verified', 'stale', 'failed'].includes(entry.status) && !('verified' in fields))
    verify(entry);
  return entry;
}
function verify(entry) {
  entry.verified = {
    revision: entry.revision,
    checked_at_ms: checkedAt,
    effective: effective(
      entry.requested,
      entry.fields.filter((f) => f.editable).map((f) => f.name),
    ),
  };
}
function settle(entry) {
  const answer = effective(entry.requested, []);
  const wrong = [...Object.values(answer.tools), ...answer.directories].find((state) => !state.ok);
  Object.assign(
    entry,
    wrong ? { status: 'failed', reason: wrong.reason } : { status: 'verified', reason: undefined },
  );
  if (!wrong) verify(entry);
}

/** The parts of each host that only the administration state has. */
export function workerSettings(hosts) {
  return Object.fromEntries(
    hosts.map((host, i) => [
      host.id,
      {
        directories: { available: true, configured: ['/fixtures'], granted: ['/fixtures'] },
        lanes:
          host.lanes ??
          (i % 2
            ? [lane('worker', 'Main worker', { status: 'unchecked', verified: undefined })]
            : [lane('editor', 'Weight editor')]),
        ...host.admin,
      },
    ]),
  );
}

/** The lane with the names of the registered models that its saved folders leave out. */
export function withOutside(data, host, entry) {
  const roots = entry.requested.directories;
  if (!roots) return entry;
  const names = data.models
    .filter(
      (m) =>
        m.host === host &&
        !m.job_id &&
        !roots.some((root) => m.path === root || m.path.startsWith(`${root}/`)),
    )
    .map((m) => m.name);
  return names.length ? { ...entry, outside_models: names } : entry;
}

const refuse = (status, code, message, field) => ({
  status,
  json: { error: message, code, ...(field ? { field } : {}) },
});

/** Apply one lane action. Returns an error reply, or null after a change. */
export function laneAction(data, body) {
  const entry = data.workers[body.worker]?.lanes.find((l) => l.id === body.lane);
  if (!entry) return refuse(404, 'not_found', 'Unknown worker lane.');
  if (body.revision !== entry.revision)
    return refuse(409, 'revision_conflict', 'The settings changed. Read them again.');
  if (body.action === 'update_worker' || body.action === 'rollback_worker') {
    const back = body.action === 'rollback_worker';
    if (!(back ? entry.update.rollback_available : entry.update.can_update))
      return refuse(409, 'worker_busy', entry.update.reason ?? 'Not possible now.');
    entry.build = back ? '0.8.0+1c0ffee' : '0.9.4+3f21c07';
    entry.update = { available: back, can_update: back, rollback_available: !back };
    entry.reason = undefined;
    settle(entry);
    return null;
  }
  if (entry.status === 'unsupported')
    return refuse(409, 'worker_update_required', 'Update this worker first.');
  const threads = body.overrides?.cpu_threads;
  if (threads > 64)
    return refuse(422, 'invalid_setting', 'cpu_threads: must be between 1 and 64', 'cpu_threads');
  if (body.action === 'set_worker_settings') {
    entry.requested = structuredClone(body.overrides);
    entry.revision += 1;
  } else if (body.overrides) {
    // Like the controller, keep the answer beside the saved settings. A slow worker answers later.
    const answer = effective(body.overrides, []);
    const wrong = [...Object.values(answer.tools), ...answer.directories].find(
      (state) => !state.ok,
    );
    const draft = {
      overrides: structuredClone(body.overrides),
      status: wrong ? 'failed' : 'verified',
      ...(wrong ? { reason: wrong.reason } : {}),
      checked_at_ms: checkedAt,
      effective: answer,
    };
    entry.draft = data.slowChecks ? { overrides: draft.overrides, status: 'checking' } : draft;
    if (data.slowChecks)
      setTimeout(() => {
        entry.draft = draft;
      }, 500);
    return null;
  }
  delete entry.draft;
  settle(entry);
  return null;
}

/** Queue one preparation, or give the active one of the same source. */
export function prepareWeights(data, body, create) {
  const entry = data.workers[body.worker]?.lanes.find((l) => l.id === body.lane);
  const model = data.models.find((m) => m.id === body.model_id && m.host === body.worker);
  if (!entry || !model) return refuse(404, 'not_found', 'Unknown model or lane.');
  if (entry.status === 'unsupported')
    return refuse(409, 'worker_update_required', 'Update this worker first.');
  const active = data.jobs.find(
    (j) =>
      j.kind === 'weight_prepare' &&
      j.input_ids[0] === model.id &&
      ['queued', 'running'].includes(j.state),
  );
  if (active) return { status: 202, json: { job_id: active.id } };
  const job = create({
    host: model.host,
    input_ids: [model.id],
    state: 'running',
    started_at: Date.now(),
    progress: 'Reading weights',
    progress_detail: {
      phase: 'reading_weights',
      completed: 28 * GiB,
      total: 112 * GiB,
      unit: 'bytes',
      files_completed: 8,
      files_total: 33,
      updated_at_ms: Date.now(),
    },
  });
  data.jobs.push(job);
  return { status: 202, json: { job_id: job.id } };
}
export const proof = (model_id, state = 'ready') => ({
  model_id,
  bundle_sha256: 'd'.repeat(64),
  bytes: 112 * GiB,
  members: 33,
  completed_at_ms: checkedAt,
  state,
});

/** End the preparation of a model: with its record, or with an error. */
export function endPreparation(data, modelId, error) {
  const job = data.jobs.findLast((j) => j.kind === 'weight_prepare' && j.input_ids[0] === modelId);
  Object.assign(job, {
    state: error ? 'failed' : 'succeeded',
    progress: '',
    progress_detail: undefined,
    finished_at: Date.now(),
    ...(error ? { error } : {}),
  });
  if (error) return;
  const { model_id, state, ...record } = proof(modelId);
  Object.assign(job, {
    has_result: true,
    result: {
      kind: 'weight_prepare',
      basis: 'operator_local',
      index_sha256: 'e'.repeat(64),
      index_bytes: 9 * MiB,
      ...record,
    },
  });
  const lanes = data.workers[job.host].lanes;
  const entry = lanes.find((l) => l.id === 'editor') ?? lanes[0];
  entry.proofs = [...entry.proofs.filter((p) => p.model_id !== modelId), proof(modelId)];
}

/** Twelve hosts, as on a large installation, with each state of a lane. */
export function fleet(base) {
  const host = (id, name, lanes, admin, capabilities = {}) => ({
    ...base,
    id,
    name,
    lanes,
    admin,
    capabilities: { ...base.capabilities, ...capabilities },
  });
  const remote = {
    directories: {
      available: false,
      configured: [],
      granted: [],
      reason: 'This worker has no controller-managed local editor.',
    },
  };
  const reads = { weight_inspect: true, weight_visual: true, weight_safetensors: true };
  const old = {
    status: 'unsupported',
    verified: undefined,
    build: '0.8.0+1c0ffee',
    reason: 'The worker uses protocol 2.',
    update: { available: true, can_update: true, rollback_available: false },
  };
  const update = { available: true, can_update: true, rollback_available: true };
  return [
    host(
      'frame',
      'Frame',
      [
        lane('worker', 'Main worker', {
          fields: lane('worker', '').fields.filter(
            (f) => !/^formats|^verify|^directories/.test(f.name),
          ),
        }),
        lane('editor', 'Remote weight editor', { update }),
      ],
      remote,
      reads,
    ),
    host(
      'frame-old',
      'Frame Hy4 Flash (gate-Q8 only, old worker)',
      [lane('editor', 'Remote weight editor', old)],
      remote,
      reads,
    ),
    host(
      'local-failed',
      'local-components',
      [
        lane('editor', 'Weight editor', {
          status: 'failed',
          reason: 'The worker did not answer in time.',
          requested: { cpu_threads: 12 },
        }),
      ],
      undefined,
      reads,
    ),
    host('local-stale', 'Local native HGN HT3/HT4 (CPU only)', [
      lane('editor', 'Weight editor', {
        status: 'stale',
        reason: 'The worker program changed after this check.',
        requested: { min_free_ram_bytes: 32 * GiB },
      }),
    ]),
    host('local-new', 'Local EXL3 (CPU only)', [
      lane('editor', 'Weight editor', { status: 'unchecked', verified: undefined }),
    ]),
    host('backend-hf', 'Backend downloads', [lane('download', 'Downloader')], remote, reads),
    ...[
      'Frame Hy4 Flash (plan only)',
      'Frame Qwen4 GGUF',
      'local-eval',
      'local-gguf',
      'Local weight inspection',
      'local-sm120-with-a-very-long-worker-name-that-has-no-spaces-in-it',
    ].map((name, i) =>
      host(`worker-${i + 7}`, name, [
        lane('worker', 'Main worker', { status: i % 2 ? 'unchecked' : 'verified' }),
      ]),
    ),
  ];
}
export const fleetModels = [
  {
    id: 'big-hf',
    name: 'Qwen4-35B-A3B c06f0c19',
    host: 'frame',
    path: '/arboretum/qwen4-35b-a3b/snapshot',
    kind: 'hf',
    available: null,
    reason: 'The controller could not check this path on the worker.',
  },
  {
    id: 'small-st',
    name: 'Small adapter',
    host: 'frame',
    path: '/models/adapter.safetensors',
    kind: 'safetensors',
    bytes: 453864,
  },
  { id: 'gguf-frame', name: 'Frame GGUF', host: 'frame', path: '/models/a.gguf', kind: 'gguf' },
  { id: 'old-hf', name: 'Hy4 Flash b2498eba', host: 'frame-old', path: '/models/hy4', kind: 'hf' },
];
