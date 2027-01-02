import { once } from 'node:events';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { endedTotal, page, snapshot } from './history.mjs';
import { check } from './validate.mjs';
import { laneAction, prepareWeights, withOutside } from './worker-settings.mjs';
import {
  catalog,
  ggufCatalog,
  conversion,
  conversionEligibility,
  detail,
  job,
  scenario,
  weightRead,
} from './scenarios.mjs';

const hgnCatalog = JSON.parse(readFileSync(catalog, 'utf8'));
const gguf = JSON.parse(readFileSync(ggufCatalog, 'utf8'));
const json = (body, status = 200) => ({ status, json: body });
const codes = {
  403: 'forbidden',
  404: 'not_found',
  409: 'conflict',
  500: 'internal_error',
  503: 'unavailable',
};
const error = (status, message) =>
  json({ error: message, code: codes[status] ?? 'invalid_request' }, status);
const summary = ({ result, events, prompt_text, ...rest }) => rest;
const canonical = (body) =>
  JSON.stringify(body, (_, value) =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(
          Object.keys(value)
            .sort()
            .map((key) => [key, value[key]]),
        )
      : value,
  );

// Only model the response and state transitions that browser tests need.
// Tests can set a response for additional endpoints without changing defaults.
export async function startController(assets) {
  const log = [];
  const violations = [];
  const responses = new Map();
  const submissions = new Map();
  const fingerprints = new Map();
  let data = scenario('live-shaped', hgnCatalog.catalog_sha256);
  let seq = 0;
  // The change feed. While a test overrides a followed read, its answers can
  // change at any time, so the feed reports a change of that subject.
  const streams = new Set();
  const FOLLOWED = {
    'GET /api/state': 'job.updated',
    'GET /api/conversions': 'conversion.updated',
    'GET /api/scratch': 'scratch.updated',
  };
  const send = (kind, entity_id = 'fixture') => {
    data.eventCursor += 1;
    for (const stream of streams)
      stream.write(
        `event: change\nid: ${data.eventCursor}\ndata: ${JSON.stringify({ id: data.eventCursor, kind, entity_id })}\n\n`,
      );
  };
  const closeStreams = () => {
    for (const stream of streams)
      stream.end(
        `event: resync\ndata: ${JSON.stringify({ reason: 'stale', event_cursor: data.eventCursor })}\n\n`,
      );
  };
  function events(req, res, after) {
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
    res.write(': heartbeat\n\n');
    streams.add(res);
    // Changes between the snapshot and this request.
    if (after < data.eventCursor)
      res.write(
        `event: change\nid: ${data.eventCursor}\ndata: ${JSON.stringify({ id: data.eventCursor, kind: 'job.updated', entity_id: 'fixture' })}\n\n`,
      );
    const timer = setInterval(() => {
      for (const [path, kind] of Object.entries(FOLLOWED)) if (responses.has(path)) send(kind);
    }, 500);
    res.on('close', () => {
      clearInterval(timer);
      streams.delete(res);
    });
  }
  const id = (prefix) => `${prefix}-mock-${++seq}`;
  const key = (method, path) => `${method} ${path}`;
  function submit(path, body, headers, create) {
    const header = headers['idempotency-key'];
    if (
      header !== undefined &&
      (!header.length || header.length > 128 || /[^A-Za-z0-9._-]/.test(header))
    )
      return error(400, 'invalid Idempotency-Key');
    const scope = key(path, header);
    const fingerprint = canonical(body);
    const prior = header === undefined ? undefined : submissions.get(scope);
    if (prior) {
      if (prior.fingerprint !== fingerprint)
        return error(409, 'Idempotency-Key already used for a different request');
      return json(path === '/api/jobs' ? { id: prior.record.id } : prior.record);
    }
    const group = path === '/api/jobs' ? data.jobs : data.conversions;
    const now = Date.now();
    const groupKey = key(path, fingerprint);
    const active = (id) =>
      ['queued', 'running', 'cancelling'].includes(group.find((row) => row.id === id)?.state);
    const candidates = (fingerprints.get(groupKey) ?? []).filter(
      (entry) => now - entry.at < 10_000 || active(entry.id),
    );
    const match = headers['brewery-allow-duplicate'] === '1' ? undefined : candidates[0];
    if (match) {
      const record = group.find((row) => row.id === match.id);
      if (header !== undefined) submissions.set(scope, { fingerprint, record });
      return {
        ...json({ ...(path === '/api/jobs' ? { id: match.id } : record), duplicate_of: true }),
        headers: { 'Brewery-Duplicate': match.id },
      };
    }
    const record = create();
    fingerprints.set(groupKey, [...candidates, { id: record.id, at: now }]);
    if (header !== undefined) submissions.set(scope, { fingerprint, record });
    return json(record, 201);
  }
  const admin = () => ({
    workers: [],
    audit: data.audit ?? [],
    unavailable: {},
    hosts: data.hosts.map((host) => {
      const jobs = Object.keys(data.capabilities).filter((kind) => host.capabilities[kind]);
      const { directories, lanes } = data.workers[host.id];
      return {
        id: host.id,
        name: host.name,
        revision: 1,
        paused: false,
        draining: false,
        installed_jobs: jobs,
        allowed_jobs: jobs,
        disabled_jobs: [],
        resources: {},
        effective_resources: {},
        resource_bounds: null,
        weight_editor: {
          available: host.capabilities.weight_inspect,
          enabled: false,
          capabilities: host.capabilities,
        },
        model_directories: directories,
        lanes: lanes.map((lane) => withOutside(data, host.id, lane)),
      };
    }),
  });
  const api = async (method, path, body, headers, search) => {
    switch (key(method, path)) {
      case 'GET /api/state':
        return json({
          hosts: data.hosts,
          models: data.models,
          prompts: data.prompts,
          jobs: snapshot(data.jobs, (row) => row.finished_at ?? row.updated_at ?? 0).map(summary),
          ended_jobs_total: endedTotal(data.jobs),
          capabilities: data.capabilities,
          eligibility: data.eligibility,
          event_cursor: data.eventCursor,
        });
      case 'GET /api/jobs': {
        const found = page(data.jobs, search, {
          kind: (row, kind) => row.kind === kind,
          host: (row, host) => row.host === host,
          input_id: (row, input) => row.input_ids.includes(input),
        });
        return found.error
          ? error(400, found.error)
          : json({
              jobs: found.rows.map(summary),
              next_cursor: found.next,
              ended_jobs_total: endedTotal(data.jobs),
            });
      }
      case 'GET /api/conversions':
        return json(snapshot(data.conversions, (row) => row.updated_at ?? 0));
      case 'GET /api/conversions/history': {
        const found = page(data.conversions, search, {
          format: (row, format) => (row.format ?? 'hgn') === format,
          host: (row, host) => row.host === host,
        });
        return found.error
          ? error(400, found.error)
          : json({
              conversions: found.rows,
              next_cursor: found.next,
              ended_conversions_total: endedTotal(data.conversions),
            });
      }
      case 'GET /api/profiles':
        return json(data.profiles);
      case 'GET /api/profiles/catalog':
        return json(hgnCatalog);
      case 'GET /api/profiles/gguf-catalog':
        return json(gguf);
      case 'GET /api/settings':
        return json({
          hosts: data.settings,
          trace: { default_byte_cap: 2097152, max_byte_cap: 16777216, retain_jobs: 8 },
        });
      case 'GET /api/settings/hf-tokens':
        return json({ hosts: [] });
      case 'GET /api/settings/hf-token':
        return json(data.hfTokenVault ?? { configured: false, updated_at_ms: null, hint: null });
      case 'PUT /api/settings/hf-token': {
        if (
          !body ||
          typeof body.token !== 'string' ||
          !/^hf_[A-Za-z0-9_-]+$/.test(body.token) ||
          body.token.length < 4 ||
          body.token.length > 256
        ) {
          return error(400, 'invalid Hugging Face token format');
        }
        const t = body.token;
        const hint = t.length <= 8 ? `${t.slice(0, 3)}…` : `${t.slice(0, 4)}…${t.slice(-2)}`;
        data.hfTokenVault = { configured: true, updated_at_ms: Date.now(), hint };
        return json(data.hfTokenVault);
      }
      case 'DELETE /api/settings/hf-token':
        data.hfTokenVault = { configured: false, updated_at_ms: null, hint: null };
        return json(data.hfTokenVault);
      case 'GET /api/flows':
        return json({ flows: data.flows ?? [], next_cursor: null });
      case 'GET /api/live/containers':
        return json({
          host_id: new URLSearchParams(search).get('host') || data.hosts[0]?.id || 'worker-a',
          containers: data.liveContainers ?? [],
        });
      case 'GET /api/live/sessions':
        return json({ sessions: data.liveSessions ?? [] });
      case 'POST /api/live/sessions': {
        const now = Date.now();
        const isAttach = body.mode === 'attach';
        const ctr = (data.liveContainers ?? []).find((c) => c.id === body.container_id);
        const promptCacheMode = isAttach ? (ctr?.prompt_cache_mode ?? '1') : '0';
        const selfEditAllowed = promptCacheMode === '0';
        const sid = isAttach ? 'live-cached-1' : 'live-iso-1';
        const record = {
          id: sid,
          daemon_session_id: `daemon-${sid}`,
          host_id: body.host_id || data.hosts[0]?.id || 'worker-a',
          mode: isAttach ? 'attach' : 'isolated',
          status: 'ready',
          container_id: isAttach ? (ctr?.id ?? body.container_id ?? 'ctr-1') : 'ctr-iso-1',
          container_name: isAttach ? (ctr?.name ?? 'halogen-fixture') : 'halogen-isolated-fixture',
          checkpoint_path: isAttach
            ? (ctr?.checkpoint_path ?? '/fixtures/sample.hgn')
            : body.checkpoint_path || '/fixtures/sample.loom',
          checkpoint_format: isAttach
            ? (ctr?.checkpoint_format ?? 'hgn')
            : body.checkpoint_format || 'loom',
          api_port: isAttach ? (ctr?.api_port ?? 8081) : 18081,
          self_edit_allowed: selfEditAllowed,
          ...(selfEditAllowed
            ? {}
            : {
                cache_blocking_reason: `Prefix caching is enabled (HALOGEN_PROMPT_CACHE=${promptCacheMode}); restart with HALOGEN_PROMPT_CACHE=0 or launch isolated mode for self-editing and graded validation.`,
              }),
          prompt_cache_mode: promptCacheMode,
          cache_dir_set: isAttach ? (ctr?.cache_dir_set ?? true) : false,
          total_tensors: 256,
          mapped_tensors: 240,
          editable_tensors: 192,
          readonly_tensors: 48,
          modified_tensors: [],
          lease_ttl_secs: body.lease_ttl_secs ?? 1800,
          lease_expires_at_ms: now + (body.lease_ttl_secs ?? 1800) * 1000,
          created_at_ms: now,
          updated_at_ms: now,
          release_qualified: false,
          qualification_notice: 'not release-qualified',
        };
        data.liveSessions = [record, ...(data.liveSessions ?? []).filter((s) => s.id !== sid)];
        data.liveEdits[sid] = [];
        return json(record, 201);
      }
      case 'GET /api/settings/agent-provider':
        return json({ provider: null, key_configured: false });
      case 'GET /api/agent/sessions':
        return json([]);
      case 'GET /api/interventions':
        return json([]);
      case 'GET /api/scratch':
        return json([]);
      case 'GET /api/rotation-lists':
        return json({ rotation_lists: [] });
      case 'GET /api/directions':
        return json({ directions: [] });
      case 'GET /api/evaluation-sets':
        return json({ sets: [], generation_sets: [] });
      case 'GET /api/answer-labels':
        return json({ labelled: {}, remaining: 0 });
      case 'GET /api/admin/state':
        return json(admin());
      case 'POST /api/admin/actions': {
        return laneAction(data, body) ?? json(admin());
      }
      case 'POST /api/admin/weight-prepare':
        return prepareWeights(data, body, (fields) =>
          detail(job(id('job'), 'weight_prepare', { created_at: Date.now(), ...fields })),
        );
      case 'GET /api/admin/ssh-hosts':
        return json({ hosts: [], available: true });
      case 'GET /api/admin/ssh-identities':
        return json({ identities: [], default_configured: false });
      case 'POST /api/suggestions/paths': {
        const paths = data.models.filter(
          (m) => m.host === body.host && m.path.startsWith(body.prefix),
        );
        return json({
          items: paths.map((m) => ({ path: m.path, kind: m.kind === 'hf' ? 'directory' : 'file' })),
          truncated: false,
        });
      }
      case 'POST /api/models': {
        const model = { ...body, id: id('model'), name: body.name ?? body.path.split('/').at(-1) };
        data.models.push(model);
        return json(model, 201);
      }
      case 'POST /api/prompts': {
        const prompt = { ...body, id: id('prompt') };
        data.prompts.push(prompt);
        return json(prompt, 201);
      }
      case 'POST /api/jobs':
        return submit(path, body, headers, () => {
          const jobId = id('job');
          const model = data.models.find((m) => m.id === body.input_ids[0]);
          const { prompt, ...request } = body;
          const entry =
            data.finishWeightReads && body.kind === 'weight_inspect' && model
              ? weightRead(jobId, body, model)
              : detail(
                  job(jobId, body.kind, {
                    ...request,
                    prompt_text: body.prompt_id
                      ? (data.prompts.find((p) => p.id === body.prompt_id)?.text ?? null)
                      : (prompt ?? null),
                  }),
                );
          data.jobs.push(entry);
          return summary(entry);
        });
      case 'POST /api/conversions/eligibility':
        return json(conversionEligibility(data, body));
      case 'POST /api/conversions':
        return submit(path, body, headers, () => {
          const { format, ...rest } = body;
          // Like the controller, name only a format other than HGN.
          const entry = conversion(id('conversion'), format && format !== 'hgn' ? body : rest);
          const child = detail(
            job(id('job'), 'inspect', { host: entry.host, input_ids: entry.input_ids }),
          );
          entry.job_ids.inspect = child.id;
          data.conversions.push(entry);
          data.jobs.push(child);
          return entry;
        });
      case 'POST /api/profiles': {
        const profile = {
          ...body,
          revision: (++seq).toString(16).padStart(64, '0'),
          created_at: Date.now(),
        };
        Object.assign(
          profile,
          body.format === 'gguf'
            ? {
                overrides: body.overrides ?? {},
                encoder_revision: 'fixture-encoder',
                requires_imatrix: false,
              }
            : {
                overrides: body.overrides ?? {},
                size: { base_bytes: 2048, predicted_bytes: 2048, delta_bytes: 0 },
                architecture: 'qwen4',
              },
        );
        data.profiles.push(profile);
        return json(profile, 201);
      }
      case 'POST /api/admin/model-directories/plan':
        return json({ ...body, confirmation: 'fixture-confirmation' });
    }

    if (method === 'GET' && /^\/api\/scratch\/[^/]+\/answer-runs$/.test(path)) return json([]);
    if (method === 'GET' && /^\/api\/scratch\/[^/]+\/lora$/.test(path))
      return json({ lora_exports: [] });
    if (method === 'GET' && path === '/api/lora-exports') return json({ lora_exports: [] });
    if (method === 'GET' && path === '/api/rotation-searches') return json([]);

    const liveRunMatch = /^\/api\/live\/self-edit\/([^/]+)(\/cancel)?$/.exec(path);
    if (liveRunMatch) {
      const runId = decodeURIComponent(liveRunMatch[1]);
      const run = data.liveRuns?.[runId];
      if (!run) return error(404, 'live self-edit run not found');
      if (liveRunMatch[2] && method === 'POST') {
        run.status = 'cancelled';
        run.updated_at_ms = Date.now();
        run.finished_at_ms = run.updated_at_ms;
        return json(run);
      }
      if (!liveRunMatch[2] && method === 'GET') return json(run);
    }

    const liveMatch = /^\/api\/live\/sessions\/([^/]+)(?:\/([^/]+))?$/.exec(path);
    if (liveMatch) {
      const sid = decodeURIComponent(liveMatch[1]);
      const sub = liveMatch[2] ?? '';
      const session = (data.liveSessions ?? []).find((s) => s.id === sid);
      if (!session) return error(404, 'live session not found');
      if (!sub && method === 'GET') {
        const runs = Object.values(data.liveRuns ?? {})
          .filter((r) => r.session_id === sid)
          .map((r) => r.summary);
        return json({ session, edits: data.liveEdits?.[sid] ?? [], runs });
      }
      if (!sub && method === 'DELETE') {
        session.status = 'closed';
        session.modified_tensors = [];
        session.updated_at_ms = Date.now();
        return json(session);
      }
      if (sub === 'tensors' && method === 'GET') {
        return json({
          offset: 0,
          limit: 128,
          total: 2,
          tensors: [
            {
              name: 'model.layers.0.mlp.down_proj.weight',
              dtype: 'BF16',
              shape: [64, 64],
              editable: true,
            },
            {
              name: 'model.embed_tokens.weight',
              dtype: 'BF16',
              shape: [128, 64],
              editable: false,
              readonly: true,
            },
          ],
        });
      }
      if (sub === 'read' && method === 'POST') {
        return json({
          tensor: body.tensor,
          dtype: 'BF16',
          shape: [64, 64],
          values: [0.125, -0.25, 0.5],
          source: 'memory',
        });
      }
      if (sub === 'check-restore' && method === 'POST') {
        return json({
          weights_clean: session.modified_tensors.length === 0,
          modified_tensors: session.modified_tensors,
          unexpected_changes: [],
        });
      }
      if (sub === 'restore' && method === 'POST') {
        const restored = [...session.modified_tensors];
        session.modified_tensors = [];
        session.updated_at_ms = Date.now();
        return json({ restored_tensors: restored, bytes_restored: restored.length * 4096 });
      }
      if (sub === 'ask' && method === 'POST') {
        return json({
          status: 200,
          content: '4 (fixture greedy reply)',
          reasoning_content: null,
          cache_n: 0,
          finish_reason: 'stop',
          raw: { choices: [] },
        });
      }
      if (sub === 'self-edit' && method === 'POST') {
        if (!session.self_edit_allowed)
          return error(409, session.cache_blocking_reason || 'prefix_cache_enabled');
        const now = Date.now();
        const runId = 'run-live-1';
        data.liveEdits[sid] = [
          {
            seq: 1,
            session_id: sid,
            edit_id: 'se-1',
            tensor: 'model.layers.0.mlp.down_proj.weight',
            op: 'add_scaled',
            params: { hypothesis: 'Boost arithmetic subspace', forecast: '+2 target' },
            bytes_modified: 4096,
            requested_norm: 0.2,
            stored_norm: 0.198,
            max_quant_error: 0.0021,
            spill_check_ok: true,
            patches: [],
            undone: false,
            created_at_ms: now,
          },
          {
            seq: 2,
            session_id: sid,
            edit_id: 'rb-1',
            tensor: 'model.layers.0.mlp.down_proj.weight',
            op: 'auto_rollback',
            params: {
              rolled_back_edit_id: 'se-1',
              reason: 'coherence_probe_failed',
              probe: { passed: false, reasons: ['repetition'] },
            },
            bytes_modified: 0,
            requested_norm: 0,
            stored_norm: 0,
            max_quant_error: 0,
            spill_check_ok: true,
            patches: [],
            undone: true,
            created_at_ms: now + 100,
          },
          {
            seq: 3,
            session_id: sid,
            edit_id: 'se-2',
            tensor: 'model.layers.1.mlp.down_proj.weight',
            op: 'add_scaled',
            params: {
              hypothesis: 'Apply smaller scaled delta',
              forecast: '+2 target, 0 neighbor loss',
            },
            bytes_modified: 2048,
            requested_norm: 0.1,
            stored_norm: 0.099,
            max_quant_error: 0.001,
            spill_check_ok: true,
            patches: [{ tensor: 'model.layers.1.mlp.down_proj.weight', bytes: 2048 }],
            undone: false,
            created_at_ms: now + 200,
          },
        ];
        const summaryObj = {
          id: runId,
          session_id: sid,
          status: 'succeeded',
          prompt_digest: 'a'.repeat(64),
          edits_attempted: 2,
          edits_accepted: 1,
          best_scale: 1.0,
          registered_eval: {
            snapshot_id: 'snap-1',
            verdict: 'passed',
            battery_kind: body.battery?.kind ?? 'custom',
            target: {
              total: 4,
              baseline_passed: 1,
              candidate_passed: 3,
              improved: 2,
              regressed: 0,
              gain: 2,
            },
            neighbor: {
              total: 2,
              baseline_passed: 2,
              candidate_passed: 2,
              improved: 0,
              regressed: 0,
              gain: 0,
            },
            held_out: {
              total: 2,
              baseline_passed: 0,
              candidate_passed: 2,
              improved: 2,
              regressed: 0,
              gain: 2,
            },
            stability_0_9x: {
              scale: 0.9,
              target: {
                total: 4,
                baseline_passed: 1,
                candidate_passed: 3,
                improved: 2,
                regressed: 0,
                gain: 2,
              },
              neighbor_regressions: 0,
              min_required_gain: 1,
              passed: true,
            },
            stability_1_1x: {
              scale: 1.1,
              target: {
                total: 4,
                baseline_passed: 1,
                candidate_passed: 3,
                improved: 2,
                regressed: 0,
                gain: 2,
              },
              neighbor_regressions: 0,
              min_required_gain: 1,
              passed: true,
            },
            reasons: ['all gates passed'],
            negative_rate_delta: -0.02,
            held_out_negative_rate_delta: 0.0,
            permutation_p_value: 0.0156,
            mcnemar_b: 0,
            mcnemar_c: 2,
            mcnemar_p_value: 0.0312,
            holm_adjusted_p_value: 0.0624,
            patches: [{ tensor: 'model.layers.1.mlp.down_proj.weight', bytes: 2048 }],
            release_qualified: false,
            qualification_notice: 'not release-qualified',
          },
          message: 'Completed with passing candidate snap-1 (not release-qualified).',
          created_at_ms: now,
          updated_at_ms: now + 300,
          finished_at_ms: now + 300,
          release_qualified: false,
          qualification_notice: 'not release-qualified',
        };
        const runRecord = {
          id: runId,
          session_id: sid,
          status: 'succeeded',
          config: { goal: body.goal, battery_kind: body.battery?.kind ?? 'custom' },
          summary: summaryObj,
          steps: [
            {
              step: 1,
              finish_reason: 'tool_calls',
              tokens: 120,
              content: 'Testing candidate edit on layer 0.',
              reasoning_content: 'Hypothesis: layer 0 down_proj carries arithmetic direction.',
              tool_calls: [{ id: 'tc-1', name: 'live_edit' }],
              tool_results: [
                {
                  id: 'tc-1',
                  name: 'live_edit',
                  result: {
                    edit_id: 'se-1',
                    coherence_probe: { passed: false, reasons: ['repetition'] },
                    auto_rolled_back: true,
                  },
                },
              ],
            },
            {
              step: 2,
              finish_reason: 'stop',
              tokens: 95,
              content: 'Smaller edit on layer 1 passed stability and random-control validation.',
              tool_calls: [{ id: 'tc-2', name: 'live_edit' }],
              tool_results: [
                {
                  id: 'tc-2',
                  name: 'live_edit',
                  result: { edit_id: 'se-2', coherence_probe: { passed: true, reasons: [] } },
                },
              ],
            },
          ],
          random_controls: [
            { snapshot_id: 'snap-old', control: { index: 0, target: { gain: 99 } } },
            { snapshot_id: 'snap-1', control: { index: 0, target: { gain: 0 } } },
            { snapshot_id: 'snap-1', control: { index: 1, target: { gain: -1 } } },
            { snapshot_id: 'snap-1', control: { index: 2, target: { gain: 0 } } },
          ],
          message: summaryObj.message,
          created_at_ms: now,
          updated_at_ms: now + 300,
          finished_at_ms: now + 300,
          release_qualified: false,
          qualification_notice: 'not release-qualified',
        };
        data.liveRuns[runId] = runRecord;
        return json(runRecord, 202);
      }
      if (sub === 'export' && method === 'POST') {
        return json({
          output_path: body.output_path,
          checkpoint_format: session.checkpoint_format,
          files_written: [`${body.output_path}/weights.bin`],
          files_linked: [],
          patches_applied: 1,
          provenance_path: `${body.output_path}/provenance.json`,
          release_qualified: false,
          qualification_notice: 'not release-qualified',
        });
      }
    }

    const match = /^\/api\/(jobs|conversions|models|settings)\/([^/]+)(\/cancel)?$/.exec(path);
    if (match) {
      const [, group, encoded, cancel] = match;
      const entries = data[group];
      const index = entries.findIndex((entry) => entry.id === decodeURIComponent(encoded));
      if (index === -1)
        return error(404, `${group === 'settings' ? 'host' : group.slice(0, -1)} not found`);
      const entry = entries[index];
      if (cancel && method === 'POST' && ['jobs', 'conversions'].includes(group)) {
        if (entry.state === 'queued') entry.state = 'cancelled';
        else if (entry.state === 'running') entry.cancel_requested = true;
        return json(group === 'jobs' ? summary(entry) : entry);
      }
      if (!cancel && method === 'GET' && ['jobs', 'conversions'].includes(group))
        return json(entry);
      if (!cancel && method === 'DELETE' && group === 'models') {
        entries.splice(index, 1);
        return { status: 204 };
      }
      if (!cancel && method === 'PUT' && group === 'settings') {
        if (body.revision !== entry.revision) return error(409, 'Settings revision changed');
        entries[index] = { ...entry, ...body, revision: entry.revision + 1 };
        return json(entries[index]);
      }
    }
    return error(404, 'API endpoint not found');
  };

  const server = createServer((req, res) => {
    const { pathname: path, search } = new URL(req.url, 'http://127.0.0.1');
    if (path !== '/api' && !path.startsWith('/api/') && path !== '/live-progress/current.json') {
      assets(req, res, () => {
        res.writeHead(404).end();
      });
      return;
    }
    const chunks = [];
    req.on('data', (chunk) => chunks.push(chunk));
    req.on('end', async () => {
      const method = req.method;
      const raw = Buffer.concat(chunks).toString();
      let body;
      try {
        body = raw ? JSON.parse(raw) : undefined;
      } catch {
        body = raw;
      }
      const request = { method, path, search, body, headers: { ...req.headers } };
      log.push(request);
      if (
        path === '/api/events' &&
        !data.down &&
        !data.status &&
        !responses.has(key(method, path))
      ) {
        events(req, res, Number(new URLSearchParams(search).get('after') ?? data.eventCursor));
        return;
      }
      try {
        const override = responses.get(key(method, path));
        const answer = override
          ? typeof override === 'function'
            ? await override(request)
            : override
          : data.down
            ? { down: true }
            : data.status
              ? error(data.status, `Fixture HTTP ${data.status}`)
              : await api(method, path, body, request.headers, search);
        // The mock's own replies must fit the contract. A reply that a test
        // sets, or an injected fault, is that test's partial or broken fake.
        if (!override && !data.down && !data.status) {
          const sent =
            answer.json === undefined ? undefined : JSON.parse(JSON.stringify(answer.json));
          violations.push(...check(method, path, answer.status ?? 200, sent));
        }
        if (method !== 'GET' && !data.down)
          send(
            path.startsWith('/api/conversions')
              ? 'conversion.updated'
              : path.startsWith('/api/flows')
                ? 'flow.updated'
                : path.startsWith('/api/live/self-edit') || path.includes('/self-edit')
                  ? 'live.run.updated'
                  : path.startsWith('/api/live/')
                    ? 'live.session.updated'
                    : 'job.updated',
          );
        if (answer.down) req.socket.destroy();
        else if (answer.status === 204) res.writeHead(204).end();
        else
          res
            .writeHead(answer.status ?? 200, {
              'Content-Type': 'application/json',
              'Cache-Control': 'no-store',
              ...(typeof answer.json?.error === 'string' ? { 'Brewery-Error': '1' } : {}),
              ...answer.headers,
            })
            .end(JSON.stringify(answer.json));
      } catch (cause) {
        res
          .writeHead(500, { 'Content-Type': 'application/json' })
          .end(JSON.stringify({ error: `Mock error: ${cause.message}` }));
      }
    });
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const origin = `http://127.0.0.1:${server.address().port}`;
  return {
    origin,
    violations,
    open: (page, route = 'library') => page.goto(`${origin}/#/${route}`),
    load(name) {
      data = scenario(name, hgnCatalog.catalog_sha256);
      closeStreams();
      responses.clear();
      submissions.clear();
      fingerprints.clear();
    },
    /** Put rows before the rows of the scenario: they are older. */
    seed({ jobs = [], conversions = [] }) {
      data.jobs.unshift(...structuredClone(jobs));
      data.conversions.unshift(...structuredClone(conversions));
      send('job.created');
      send('conversion.created');
    },
    /** Change the records and report it on the feed. */
    change(update, kind = 'job.updated') {
      update(data);
      send(kind);
    },
    /** Change something that the feed does not cover. */
    silent: (update) => update(data),
    respond: (method, path, response) => responses.set(key(method, path), response),
    requests: (method, path) =>
      structuredClone(
        log.filter((r) => (!method || r.method === method) && (!path || r.path === path)),
      ),
    close: () =>
      new Promise((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
        server.closeAllConnections();
      }),
  };
}
