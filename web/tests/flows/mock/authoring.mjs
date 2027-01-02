import { detail, job, scenario } from './scenarios.mjs';

export const sha = 'a'.repeat(64);

/** A worker that reads a long tensor list in pages, and tiles of any shape. */
export function largeWeights(controller, { source = 'gguf-a', tensors, hosts, jobs = [] }) {
  const state = scenario('weight-reads');
  hosts?.(state.hosts);
  state.jobs.push(...jobs);
  for (const entry of jobs) controller.respond('GET', `/api/jobs/${entry.id}`, { json: entry });
  const model = state.models.find((m) => m.id === source);
  controller.respond('GET', '/api/state', () => ({ json: state }));
  let seq = 0;
  controller.respond('POST', '/api/jobs', ({ body }) => {
    const id = `author-${++seq}`;
    const { mode, offset, tensor, origin, shape } = body.options;
    let report;
    if (mode === 'inventory') {
      const end = Math.min(tensors.length, offset + 128);
      report = {
        mode,
        source_format: model.kind,
        source_sha256: sha,
        offset,
        total: tensors.length,
        next_offset: end === tensors.length ? null : end,
        tensors: tensors.slice(offset, end),
      };
    } else if (mode === 'tile') {
      const full = tensors.find((t) => t.name === tensor);
      report = {
        mode,
        source_sha256: sha,
        tensor,
        origin,
        tile_shape: shape,
        shape: full.shape,
        dtype: full.dtype,
        values: Array.from({ length: shape[0] }, (_, r) =>
          Array.from({ length: shape[1] }, (_, c) => (((r + c) % 9) - 4) / 8),
        ),
      };
    }
    const entry = detail(
      job(id, body.kind, {
        ...body,
        ...(report ? { state: 'succeeded' } : {}),
        created_at: Date.now(),
      }),
      report && {
        inputs: [
          {
            id: model.id,
            source_host: model.host,
            kind: model.kind,
            sha256: sha,
            bundle_sha256: sha,
          },
        ],
        report,
      },
    );
    state.jobs.push(entry);
    controller.respond('GET', `/api/jobs/${id}`, { json: entry });
    return { status: 201, json: entry };
  });
  return state;
}

export const matrix = (name, shape = [64, 64], dtype = 'F16') => ({
  name,
  dtype,
  shape,
  editable: true,
});
const dense = [
  ['self_attn.q_proj', [256, 256]],
  ['self_attn.k_proj', [128, 256]],
  ['self_attn.v_proj', [128, 256]],
  ['self_attn.o_proj', [256, 256]],
  ['mlp.gate_proj', [512, 256]],
  ['mlp.up_proj', [512, 256]],
  ['mlp.down_proj', [256, 512]],
];
/** 80 dense layers of an HF checkpoint. Layers 78 and 79 have a shape that HT3 and HT4 do not support. */
export const denseLayers = Array.from({ length: 80 }, (_, layer) =>
  dense.map(([role, shape]) =>
    matrix(
      `model.layers.${layer}.${role}.weight`,
      layer < 78 || role !== 'self_attn.k_proj' ? shape : [64, 256],
      'BF16',
    ),
  ),
).flat();
export const ggufLayers = Array.from({ length: 80 }, (_, layer) =>
  Array.from({ length: 11 }, (_, i) => matrix(`blk.${layer}.role_${i}.weight`)),
).flat();

export const proposalJob = (i) =>
  detail(
    job(`proposal-${i}`, 'weight_propose', {
      state: 'succeeded',
      input_ids: ['gguf-a'],
      created_at: Date.UTC(2026, 0, 1) + i * 1000,
    }),
    {
      report: {
        proposal: {
          schema: 'brewery.weight-edit-proposal.v1',
          source_sha256: sha,
          edits: Array.from({ length: 256 }, (_, n) => ({
            tensor: 'blk.0.a.weight',
            index: [n >> 5, n % 32],
            op: 'set',
            value: 1,
            dtype: 'F16',
            before: 0.5,
            after: 1,
          })),
        },
      },
    },
  );
