// Scratch revisions in the shape that the controller sends (ScratchRevision,
// ScratchCheckBundle and ScratchOfflineReport in api/openapi.json). Without an
// operator limit, smoke and behavior are `measured`. They pass or fail only
// against `thresholds`.
export const SHA = 'a'.repeat(64);
export const PARENT_SHA = 'b'.repeat(64);
export const uuid = (n) => `00000000-0000-4000-8000-${String(n).padStart(12, '0')}`;
const time = Date.UTC(2026, 0, 1);

const values = {
  perplexity: [13.4, 13.6],
  counterfact_efficacy: [0.02, 0.98],
  counterfact_paraphrase: [0.05, 0.91],
  counterfact_locality_probability: [0.95, 0.94],
  counterfact_target_rank: [40, 1],
};
const better = (name) =>
  name === 'perplexity' || name.endsWith('_rank')
    ? 'lower'
    : name.includes('locality')
      ? 'neither'
      : 'higher';
export const measured = (
  over = {},
  replies = ['Paris is the capital of France.', 'Rome is the capital of France.'],
) => ({
  schema: 'brewery.scratch-behavior.v1',
  qualification: 'not release-qualified',
  metrics: Object.entries({ ...values, ...over }).map(([name, [parent, child]]) => ({
    name,
    parent,
    child,
    better: better(name),
  })),
  parent_generation: replies[0],
  child_generation: replies[1],
});

export const bundle = (over = {}) => ({
  schema: 'brewery.scratch-checks.v1',
  id: uuid(900),
  revision_sha256: SHA,
  parent_sha256: PARENT_SHA,
  created_at_ms: time + 60_000,
  qualification: 'not release-qualified',
  integrity: { status: 'passed' },
  smoke: { status: 'measured' },
  behavior: { status: 'measured' },
  measured_report: measured(),
  measured_job_id: uuid(901),
  job_refs: [],
  acknowledged_at_ms: null,
  ...over,
});

export const revision = (
  n,
  { parent = 'library-source', method = 'direct', provenance = {}, ...over } = {},
) => ({
  id: uuid(n),
  kind: 'scratch',
  state: 'scratch',
  sha256: SHA,
  qualification: 'not release-qualified',
  library_model_id: null,
  provenance: {
    schema: 'brewery.scratch-provenance.v1',
    parent_id: parent,
    parent_sha256: PARENT_SHA,
    revision_id: uuid(n),
    revision_sha256: SHA,
    worker: 'worker-a',
    method,
    operations: [],
    tensors: [],
    tool: 'brewery SafeTensors scratch editor',
    tool_version: '0.9.0',
    runtime_version: 'fixture',
    created_at_ms: time + n,
    ...provenance,
  },
  delta: {
    schema: 'brewery.weight-delta.v1',
    parent_sha256: PARENT_SHA,
    revision_sha256: SHA,
    changed_tensors: 1,
    changed_bytes: 4,
    delta_bytes: 128,
    delta_sha256: SHA,
  },
  ...over,
});
export const gguf = {
  sha256: SHA,
  revision_sha256: SHA,
  converter_version: 'fixture',
  bytes: 1048576,
  job_id: uuid(902),
};
