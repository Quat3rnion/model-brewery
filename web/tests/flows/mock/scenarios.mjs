// Synthetic controller records. Use the wire shape, not data from a live host.
import { readFileSync } from 'node:fs';
import { fleet, fleetModels, workerSettings } from './worker-settings.mjs';

const time = Date.UTC(2026, 0, 1);
const sha = 'a'.repeat(64);
export const catalog = new URL(
  '../../../../crates/controller/src/profile_catalog.json',
  import.meta.url,
);
export const ggufCatalog = new URL(
  '../../../../crates/controller/src/gguf_catalog.json',
  import.meta.url,
);

const offered = [
  'baseline',
  'benchmark',
  'cache_cleanup',
  'compare',
  'convert',
  'evaluate',
  'exl3_layer',
  'generate',
  'hf_download',
  'inspect',
  'plan',
  'transfer',
  'transfer_preview',
  'verify',
  'weight_apply',
  'weight_inspect',
  'weight_propose',
  'weight_tune',
  'gguf_output',
  'gguf_hf_output',
  'gguf_safetensors_output',
  'gguf_rocmfpx_output',
];

// The host map names every job kind and each extra capability, as on the wire.
const { components } = JSON.parse(
  readFileSync(new URL('../../../../api/openapi.json', import.meta.url), 'utf8'),
);
const jobKinds = components.schemas.JobKind.enum;
const kinds = [...jobKinds, ...components.schemas.HostCapabilityMap.propertyNames.anyOf[1].enum];
const offByDefault = new Set(['hf_download', ...kinds.filter((kind) => !offered.includes(kind))]);
const capabilities = (allowed) =>
  Object.fromEntries(kinds.map((kind) => [kind, allowed.includes(kind)]));
const stages = ['inspect', 'plan', 'convert', 'verify'];
const simple = [
  'compare',
  'generate',
  'baseline',
  'evaluate',
  'benchmark',
  'transfer',
  'transfer_preview',
];
const conversions = [
  'managed_conversion',
  'component_conversion',
  'custom_profile_conversion',
  'pool_conversion',
  'pool_component_conversion',
  'pool_custom_profile_conversion',
];
const sourceKinds = ['gguf', 'hf', 'safetensors'];
const workflows = [...simple, ...conversions, 'gguf_output', 'register_manual'];
const entry = (reasons) => ({ eligible: !reasons.length, reasons });

function reason(host, text, evaluation = false) {
  const hostParam = encodeURIComponent(host.id);
  return {
    text: `${text} Check Settings for ${host.name}.`,
    fix_anchor: evaluation
      ? `#/settings/evaluation?host=${hostParam}`
      : `#/settings/infrastructure?host=${hostParam}&section=policy`,
  };
}

function any(entries) {
  if (entries.some((e) => e.eligible)) return entry([]);
  const reasons = new Map(
    entries.flatMap((e) => e.reasons.map((r) => [`${r.text}\n${r.fix_anchor}`, r])),
  );
  return entry(
    reasons.size
      ? [...reasons.values()]
      : [{ text: 'Configure a host in Settings.', fix_anchor: '#/settings/infrastructure' }],
  );
}

function eligibility(hosts, allOff) {
  const byHost = Object.fromEntries(
    hosts.map((host) => {
      const needs = (...kinds) =>
        kinds
          .filter((kind) => !host.capabilities[kind])
          .map((kind) => host.capability_reasons[kind]);
      const ggufByKind = (extra) =>
        Object.fromEntries(
          sourceKinds.map((kind) => [
            kind,
            entry(
              needs(
                'gguf_output',
                ...(kind === 'gguf' ? [] : [`gguf_${kind}_output`]),
                ...extra,
                ...stages,
              ),
            ),
          ]),
        );
      const gguf = ggufByKind([]);
      return [
        host.id,
        {
          ...Object.fromEntries(simple.map((kind) => [kind, entry(needs(kind))])),
          ...Object.fromEntries(
            conversions.map((workflow) => {
              const blockers = needs(...stages);
              if (
                workflow.startsWith('pool_') &&
                hosts.some((h) => h.quantization_pool) &&
                !host.quantization_pool
              ) {
                blockers.push(reason(host, 'This host is not in the conversion pool.'));
              }
              return [workflow, entry(blockers)];
            }),
          ),
          gguf_output: any(Object.values(gguf)),
          gguf_output_by_kind: gguf,
          gguf_rocmfpx_by_kind: ggufByKind(['gguf_rocmfpx_output']),
          register_manual: entry(
            allOff ? [reason(host, 'Manual registration is not available.')] : [],
          ),
        },
      ];
    }),
  );
  return {
    hosts: byHost,
    global: Object.fromEntries(
      workflows.map((workflow) => [
        workflow,
        any(Object.values(byHost).map((host) => host[workflow])),
      ]),
    ),
  };
}
const target = { id: 'fixture-endpoint', label: 'Fixture endpoint' };
const suite = { id: 'smoke', label: 'Endpoint smoke' };
const workers = [
  {
    id: 'worker-a',
    name: 'Worker A',
    quantization_pool: true,
    quantization_backends: { ht: ['cpu'] },
    baseline_sources: [{ id: 'fixture-baseline', label: 'Fixture baseline' }],
    benchmark_targets: [target],
    benchmarks: [suite],
    capabilities: capabilities(kinds.filter((k) => !offByDefault.has(k))),
  },
  {
    id: 'worker-b',
    name: 'Worker B',
    quantization_pool: false,
    benchmark_targets: [],
    benchmarks: [],
    baseline_sources: [],
    capabilities: capabilities(['transfer', 'transfer_preview', 'cache_cleanup']),
  },
].map((host) => ({
  quantization_backends: {},
  ...host,
  scheduling_paused: false,
  reasons: Object.fromEntries(
    kinds
      .filter((kind) => !host.capabilities[kind])
      .map((kind) => [kind, `${kind} is not configured on this worker.`]),
  ),
}));

const models = [
  {
    id: 'source-a',
    name: 'Fixture checkpoint',
    host: 'worker-a',
    path: '/fixtures/checkpoint',
    kind: 'hf',
  },
  {
    id: 'bundle-a',
    name: 'Fixture bundle',
    host: 'worker-a',
    path: '/fixtures/sample.hgn',
    kind: 'hgn',
  },
  {
    id: 'gguf-a',
    name: 'Fixture GGUF',
    host: 'worker-a',
    path: '/fixtures/sample.gguf',
    kind: 'gguf',
  },
  {
    id: 'gguf-b',
    name: 'Fixture GGUF copy',
    host: 'worker-b',
    path: '/fixtures/cache/sample.gguf',
    kind: 'gguf',
  },
];

export function job(id, kind, fields = {}) {
  return {
    id,
    kind,
    host: 'worker-a',
    input_ids: [],
    options: {},
    state: 'queued',
    cancel_requested: false,
    has_result: false,
    progress: '',
    pool_slot: false,
    created_at: time,
    updated_at: time,
    ...fields,
  };
}

export function detail(summary, result) {
  return {
    prompt_text: null,
    ...summary,
    has_result: result !== undefined,
    result,
    events: [{ state: summary.state, progress: summary.progress, at: summary.updated_at }],
  };
}

/** Ended jobs in submission order, one minute apart, all older than the rows of each scenario. */
export function oldJobs(count, fields = () => ({})) {
  return Array.from({ length: count }, (_, i) => {
    const at = time - (count - i) * 60_000;
    return detail(
      job(`${(i + 0x10000000).toString(16)}-0000-4000-8000-000000000000`, 'transfer', {
        state: 'succeeded',
        input_ids: ['gguf-a'],
        created_at: at,
        updated_at: at,
        started_at: at,
        finished_at: at,
        ...fields(i),
      }),
      {},
    );
  });
}

const activeJobs = [
  detail(
    job('running-job', 'inspect', {
      input_ids: ['source-a'],
      state: 'running',
      progress: 'Scanning tensors',
      started_at: time,
      progress_detail: {
        phase: 'scanning_tensors',
        completed: 50,
        total: 100,
        unit: 'items',
        updated_at_ms: time,
      },
    }),
  ),
  detail(job('queued-job', 'verify', { input_ids: ['bundle-a'] })),
  detail(
    job('cancelling-job', 'transfer', {
      input_ids: ['gguf-a'],
      host: 'worker-b',
      state: 'running',
      cancel_requested: true,
      started_at: time,
    }),
  ),
];

const finished = (id, kind, fields, result) =>
  detail(
    job(id, kind, {
      state: 'succeeded',
      started_at: time,
      finished_at: time + 1000,
      ...fields,
    }),
    result,
  );

const matrix = { name: 'blk.0.ffn_down.weight', dtype: 'F32', shape: [2, 33] };

export function weightRead(id, body, model) {
  const { mode, offset, tensor, origin, shape } = body.options;
  if (mode === 'tile') {
    return finished(id, body.kind, body, {
      report: {
        mode,
        source_sha256: sha,
        tensor,
        origin,
        tile_shape: shape,
        shape: matrix.shape,
        dtype: matrix.dtype,
        values: Array.from({ length: shape[0] }, () => Array(shape[1]).fill(0.5)),
      },
    });
  }
  const gguf = model.kind === 'gguf';
  const tensors = !gguf
    ? [{ ...matrix, name: 'model.layers.0.mlp.down_proj.weight' }]
    : offset === 0
      ? [
          matrix,
          ...Array.from({ length: 127 }, (_, i) => ({
            name: `blk.0.fixture_${i}.weight`,
            dtype: 'F32',
            shape: [1],
          })),
        ]
      : [{ name: 'blk.1.output.weight', dtype: 'F32', shape: [1] }];
  return finished(id, body.kind, body, {
    inputs: [
      { id: model.id, source_host: model.host, kind: model.kind, sha256: sha, bundle_sha256: sha },
    ],
    report: {
      mode,
      source_format: model.kind,
      source_sha256: sha,
      offset,
      tensors,
      total: gguf ? 129 : 1,
      next_offset: gguf && offset === 0 ? 128 : null,
    },
  });
}

const results = [
  finished(
    'evaluation-result',
    'evaluate',
    { input_ids: ['bundle-a'] },
    {
      dataset: { full_split: false },
      identity: { synthetic: true },
      score: { correct: 3, total: 4, unparsed: 0 },
    },
  ),
  finished(
    'benchmark-result',
    'benchmark',
    { options: { benchmark_target: target.id, benchmarks: [suite.id] } },
    {
      schema: 'brewery-benchmark-report-v1',
      target: target.id,
      model: 'fixture-model',
      status: 'complete',
      runs: [
        {
          benchmark: suite.id,
          version: '1',
          protocol: 'fixture-v1',
          status: 'succeeded',
          samples: 4,
          metrics: [{ name: 'latency', value: 23, unit: 'ms', direction: 'lower' }],
        },
      ],
      release_qualified: false,
    },
  ),
  finished(
    'compare-result',
    'compare',
    { input_ids: ['gguf-a', 'gguf-b'] },
    {
      kind: 'compare',
      traces: [
        { meta: { model: 'Fixture GGUF' }, output_text: 'Fixture answer A' },
        { meta: { model: 'Fixture GGUF copy' }, output_text: 'Fixture answer B' },
      ],
      alignment: {
        status: 'not_aligned',
        matched_prefix_tokens: 0,
        reason: 'The fixture checkpoints differ.',
      },
    },
  ),
  ...['transfer_preview', 'transfer'].map((kind) =>
    finished(
      `${kind}-result`,
      kind,
      { host: 'worker-b', input_ids: ['gguf-a'] },
      {
        bytes: 2048,
        missing_bytes: 2048,
        available_bytes: 8192,
        inputs: [
          {
            source_host: 'worker-a',
            host: 'worker-b',
            path: '/fixtures/cache/sample.gguf',
            kind: 'gguf',
            bytes: 2048,
            bundle_sha256: sha,
            cached: false,
          },
        ],
      },
    ),
  ),
];

const conversionJobs = [
  finished(
    'inspect-stage',
    'inspect',
    { input_ids: ['source-a'] },
    { file_verification: { status: 'not_performed' } },
  ),
  finished(
    'plan-stage',
    'plan',
    { input_ids: ['source-a'] },
    { file_verification: { status: 'not_performed' } },
  ),
  finished(
    'convert-stage',
    'convert',
    { input_ids: ['source-a'] },
    { artifact: '/fixtures/sample.hgn' },
  ),
  finished(
    'verify-stage',
    'verify',
    { input_ids: ['bundle-a'] },
    { file_verification: { status: 'passed' }, report: { passed: true } },
  ),
];

export function conversion(id, fields = {}) {
  return {
    id,
    host: 'worker-a',
    state: 'running',
    stage: 'inspect',
    job_ids: {},
    input_ids: ['source-a'],
    options: { profile: 'v2' },
    cancel_requested: false,
    created_at: time,
    updated_at: time,
    ...fields,
  };
}

const runs = [
  conversion('completed-conversion', {
    state: 'succeeded',
    stage: 'verify',
    artifact_model_id: 'bundle-a',
    job_ids: {
      inspect: 'inspect-stage',
      plan: 'plan-stage',
      convert: 'convert-stage',
      verify: 'verify-stage',
    },
  }),
  conversion('active-conversion', { job_ids: { inspect: 'running-job' } }),
];

const revision = { created_at: time, overrides: {} };
function savedProfiles(catalogSha) {
  return [
    {
      ...revision,
      format: 'hgn',
      name: 'Fixture HGN profile',
      revision: sha,
      catalog_sha256: catalogSha,
      base: 'v2',
      size: { base_bytes: 2048, predicted_bytes: 2048, delta_bytes: 0 },
      architecture: 'qwen4',
    },
    {
      ...revision,
      format: 'gguf',
      name: 'Fixture GGUF profile',
      revision: 'b'.repeat(64),
      preset: 'Q8_0',
      encoder_revision: 'fixture-encoder',
      requires_imatrix: false,
    },
  ];
}

function policyReason(id, text) {
  return { text, fix_anchor: `#/settings/infrastructure?host=${id}&section=policy` };
}

function settings(hosts) {
  return hosts.map(({ id, name, capabilities, capability_reasons, reasons, scheduling_paused }) => {
    const readiness = Object.fromEntries(
      ['benchmark', 'baseline', 'evaluate', 'generate'].map((kind) => {
        const reason = !capabilities[kind]
          ? (capability_reasons?.[kind] ?? policyReason(id, reasons[kind]))
          : scheduling_paused
            ? policyReason(id, 'Resume job scheduling.')
            : undefined;
        return [kind, { ready: !reason, ...(reason ? { reason } : {}) }];
      }),
    );
    const reason = readiness.evaluate.reason;
    return {
      id,
      name,
      managed: true,
      management: {
        href: `#/settings/infrastructure?host=${id}`,
        available: true,
        state_url: '/api/admin/state',
        action_url: '/api/admin/actions',
        actions: [],
      },
      evaluation: {
        status: 'managed',
        ...(reason ? { reason: reason.text, reason_detail: reason } : {}),
      },
      ready: Object.values(readiness).some((row) => row.ready),
      readiness,
      revision: 1,
      approved_ports: [8081],
      evaluation_allowed: capabilities.evaluate,
      baseline_allowed: capabilities.baseline,
      approved_suites: capabilities.benchmark ? [suite] : [],
      benchmark_targets: capabilities.benchmark
        ? [{ ...target, endpoint: 'http://127.0.0.1:8081/v1', model: 'fixture-model' }]
        : [],
      enabled_suites: capabilities.benchmark ? [suite.id] : [],
      baseline_endpoints: [],
      evaluation_enabled: capabilities.evaluate,
    };
  });
}

export function scenario(name, catalogSha) {
  const base = {
    hosts: workers,
    models,
    prompts: [{ id: 'prompt-a', name: 'Fixture prompt', text: 'Say hello.' }],
  };
  let data;
  switch (name) {
    case 'empty':
      data = { hosts: [], models: [], prompts: [] };
      break;
    case 'live-shaped':
      data = {
        ...base,
        jobs: [...activeJobs, ...conversionJobs, ...results],
        conversions: runs,
        profiles: savedProfiles(catalogSha),
      };
      break;
    case 'capabilities-off':
      data = {
        ...base,
        hosts: workers.map((host) => ({
          ...host,
          capabilities: capabilities([]),
          reasons: Object.fromEntries(kinds.map((kind) => [kind, 'Disabled in this scenario.'])),
        })),
      };
      break;
    case 'active-jobs':
      data = { ...base, jobs: activeJobs };
      break;
    case 'conversions':
      data = { ...base, jobs: [...conversionJobs, activeJobs[0]], conversions: runs };
      break;
    case 'gguf':
      data = { ...base, models: models.filter((model) => model.kind === 'gguf') };
      break;
    case 'weight-reads':
      data = {
        ...base,
        finishWeightReads: true,
        hosts: workers.map((host) =>
          host.id === 'worker-a'
            ? {
                ...host,
                capabilities: {
                  ...host.capabilities,
                  weight_visual: true,
                  weight_safetensors: true,
                },
              }
            : host,
        ),
      };
      break;
    case 'fleet':
      data = { ...base, finishWeightReads: true, hosts: fleet(workers[0]), models: fleetModels };
      break;
    case 'results':
      data = { ...base, jobs: results };
      break;
    case 'full-split':
      data = {
        ...base,
        jobs: [
          finished(
            'full-split-result',
            'evaluate',
            { input_ids: ['bundle-a'] },
            {
              dataset: { full_split: true },
              identity: { synthetic: false },
              score: { correct: 1000, total: 1319, unparsed: 0 },
            },
          ),
        ],
      };
      break;
    case 'settings-blocked':
      data = {
        ...base,
        hosts: [
          workers[0],
          {
            ...workers[1],
            scheduling_paused: true,
            capabilities: capabilities(['benchmark']),
            reasons: Object.fromEntries(
              kinds
                .filter((kind) => kind !== 'benchmark')
                .map((kind) => [kind, `${kind} is not configured on this worker.`]),
            ),
            capability_reasons: {
              evaluate: policyReason('worker-b', 'Allow evaluation in the worker policy.'),
            },
          },
        ],
      };
      break;
    case 'live-cached':
      data = {
        ...base,
        liveContainers: [
          {
            id: 'ctr-cached-1',
            name: 'halogen-cached-fixture',
            image: 'fixture/halogen:0.27.0',
            status: 'running',
            engine_kind: 'halogen',
            checkpoint_path: '/fixtures/sample.hgn',
            checkpoint_format: 'hgn',
            prompt_cache_mode: '1',
            cache_dir_set: true,
            api_port: 8081,
          },
        ],
        liveSessions: [],
        liveEdits: {},
        liveRuns: {},
      };
      break;
    case 'live-isolated':
      data = {
        ...base,
        liveContainers: [],
        liveSessions: [],
        liveEdits: {},
        liveRuns: {},
        livePreset: 'isolated-fixture',
      };
      break;
    case 'saved-profiles':
      data = { ...base, profiles: savedProfiles(catalogSha) };
      break;
    case 'api-404':
    case 'api-500':
    case 'api-503':
      data = { ...base, status: Number(name.slice(4)) };
      break;
    case 'controller-down':
      data = { ...base, down: true };
      break;
    default:
      throw new Error(`Unknown controller scenario: ${name}`);
  }
  const hosts = data.hosts.map(({ lanes, admin, ...host }) => ({
    ...host,
    capability_reasons: Object.fromEntries(
      Object.entries(host.reasons).map(([kind, text]) => [
        kind,
        reason(
          host,
          `${text}${name === 'capabilities-off' ? ` ${kind} is not configured.` : ''}`,
          ['evaluate', 'generate', 'baseline', 'benchmark'].includes(kind),
        ),
      ]),
    ),
  }));
  return structuredClone({
    jobs: [],
    conversions: [],
    profiles: [],
    liveContainers: [],
    liveSessions: [],
    liveEdits: {},
    liveRuns: {},
    eventCursor: 10,
    settings: settings(data.hosts),
    workers: workerSettings(data.hosts),
    capabilities: Object.fromEntries(
      jobKinds.map((kind) => [kind, data.hosts.some((host) => host.capabilities[kind])]),
    ),
    ...data,
    hosts,
    eligibility: eligibility(hosts, name === 'capabilities-off'),
  });
}

// Model the destination checks needed by flow tests, not the full admission validator.
export function conversionEligibility(data, body) {
  const reject = (text) => entry([{ text, fix_anchor: '#/convert' }]);
  if (!Array.isArray(body?.input_ids) || body.input_ids.length < 1 || body.input_ids.length > 5) {
    return reject('Select a source and up to four auxiliary inputs.');
  }
  const inputs = body.input_ids.map((id) => data.models.find((model) => model.id === id));
  if (inputs.some((input) => !input)) return reject('Unknown model ID.');
  if (
    body.profile_revision &&
    !data.profiles.some((profile) => profile.revision === body.profile_revision)
  ) {
    return reject('Unknown profile revision.');
  }
  const host = body.host ?? inputs[0].host;
  const pooled = host === 'auto';
  if (!pooled && !data.eligibility.hosts[host]) return reject('Unknown worker host.');
  const hosts = pooled ? Object.values(data.eligibility.hosts) : [data.eligibility.hosts[host]];
  const decisions = hosts.map((entry) => {
    if (body.format === 'gguf') {
      const byKind =
        body.options?.preset === 'Q8_0_ROCMFPX'
          ? entry.gguf_rocmfpx_by_kind
          : entry.gguf_output_by_kind;
      return byKind[inputs[0].kind] ?? reject('Select a GGUF, HF or SafeTensors source.');
    }
    const workflow = body.profile_revision
      ? 'custom_profile_conversion'
      : inputs.length > 1
        ? 'component_conversion'
        : 'managed_conversion';
    return entry[
      pooled
        ? workflow === 'managed_conversion'
          ? 'pool_conversion'
          : `pool_${workflow}`
        : workflow
    ];
  });
  const decision = any(decisions);
  return entry(decision.reasons.slice(0, 1));
}
