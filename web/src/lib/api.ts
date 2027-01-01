import type * as wire from './contract.gen';
import type {
  BrewState,
  EligibilityEntry,
  FixReason,
  JobDetail,
  JobSummary,
  Model,
  NewJob,
  NewModel,
  NewPrompt,
  Prompt,
} from './types';

export interface HostReadiness {
  id: string;
  ready: boolean;
  readiness: Record<
    'benchmark' | 'baseline' | 'evaluate' | 'generate',
    { ready: boolean; reason?: FixReason }
  >;
  evaluation: { status: 'managed' | 'profile_only'; reason?: string; reason_detail?: FixReason };
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly controllerError = false,
    /** The controller refused the write before any handler saw it: a release is being installed. */
    readonly draining = false,
    /** Stable machine code of the controller. */
    readonly code?: string,
    /** With invalid_setting: the name of the refused setting. */
    readonly field?: string,
  ) {
    super(message);
  }
}

/** Length of the response text for a parsed body, so a cache can limit its size. */
export const bodyChars = new WeakMap<object, number>();

/** Called when the controller refuses a write because it installs a release. */
export const writeRefused = new Set<() => void>();
const DRAINING =
  'The controller is installing a release and accepts no new work now. It did not accept this request. Send it again after the update ends.';

export type JobReceipt = JobSummary | { id: string; duplicate_of?: true };

export interface DirectionSummary {
  id: string;
  version: 1 | 2;
  origin: 'fitted' | 'imported';
  model_id: string;
  model_sha256: string;
  created_at_ms: number;
}

export interface RunHereticRequest {
  parent_id: string;
  base_sha256: string;
  profile: string;
  assets_id?: string;
  trials: number;
  trial_index: number;
  seed: number;
}

export interface AblateDirectionRequest {
  sha256: string;
  direction: { id: string; version: 2; layer: number };
  first_layer: number;
  last_layer: number;
  kernel: {
    shape: 'flat' | 'gaussian' | 'triangle';
    peak: number;
    width: number;
    min_weight: number;
  };
  variant: 'plain' | 'projected' | 'norm_preserving';
  alpha?: number;
  include_embeddings?: boolean;
}

const submitHeaders = (key: string, allowDuplicate: boolean) => ({
  'Idempotency-Key': key,
  ...(allowDuplicate ? { 'Brewery-Allow-Duplicate': '1' } : {}),
});

async function requestWithStatus<T>(
  method: string,
  path: string,
  body?: unknown,
  signal?: AbortSignal,
  extra?: Record<string, string>,
): Promise<{ data: T; status: number; next: string | null }> {
  let response: Response;
  let text: string;
  const headers: Record<string, string> = { Accept: 'application/json' };
  // The controller requires JSON content type on POST as CSRF protection.
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  if (extra) Object.assign(headers, extra);
  try {
    response = await fetch(path, {
      method,
      signal,
      headers,
      credentials: 'same-origin',
      // A file goes to the controller byte for byte.
      body: body === undefined ? undefined : body instanceof Blob ? body : JSON.stringify(body),
    });
    text = await response.text();
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === 'AbortError') throw cause;
    if (cause instanceof DOMException && cause.name === 'TimeoutError')
      throw new ApiError('The controller did not answer in time.', 0);
    throw new ApiError('The controller is not reachable.', 0);
  }
  let data: unknown = undefined;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      // A proxy answers with an HTML page. Do not print its source.
      if (!response.ok)
        throw new ApiError(
          /^\s*</.test(text)
            ? `The gateway answered with HTTP ${response.status}. This is not a reply from the controller.`
            : text.slice(0, 500),
          response.status,
        );
      throw new ApiError('The controller sent a response that is not JSON.', response.status);
    }
  }
  if (!response.ok) {
    const error =
      data && typeof data === 'object' ? (data as { error?: unknown }).error : undefined;
    // Controller ApiError (including JSON extractor errors) is a JSON object
    // with `error` and, from this release, `code` and sometimes `field`. Do not
    // use a proxy's status code as provenance.
    const controllerError =
      typeof error === 'string' &&
      Object.keys(data as object).every((key) => ['error', 'code', 'field'].includes(key)) &&
      response.headers.get('content-type') === 'application/json' &&
      response.headers.get('brewery-error') === '1';
    if (
      response.status === 503 &&
      controllerError &&
      method !== 'GET' &&
      /release activation/i.test(error as string)
    ) {
      for (const notify of writeRefused) notify();
      throw new ApiError(DRAINING, response.status, true, true);
    }
    const message =
      typeof error === 'string' ? error : `Request failed with HTTP ${response.status}.`;
    const { code, field } = (data && typeof data === 'object' ? data : {}) as Record<
      string,
      unknown
    >;
    throw new ApiError(
      message,
      response.status,
      controllerError,
      false,
      typeof code === 'string' ? code : undefined,
      typeof field === 'string' ? field : undefined,
    );
  }
  if (data && typeof data === 'object') bodyChars.set(data, text.length);
  return {
    data: data as T,
    status: response.status,
    next: response.headers.get('brewery-next-cursor'),
  };
}

async function request<T>(
  method: string,
  path: string,
  body?: unknown,
  signal?: AbortSignal,
  extra?: Record<string, string>,
): Promise<T> {
  return (await requestWithStatus<T>(method, path, body, signal, extra)).data;
}

/** One page of a list, newest first. `next` is the cursor of the older page, or null on the last page. */
export interface Page {
  rows: unknown;
  next: string | null;
}
async function page(
  path: string,
  { cursor, limit }: { cursor?: string; limit?: number } = {},
  signal?: AbortSignal,
): Promise<Page> {
  const query = new URLSearchParams({
    ...(cursor ? { cursor } : {}),
    ...(limit ? { limit: String(limit) } : {}),
  }).toString();
  const { data, next } = await requestWithStatus<unknown>(
    'GET',
    query ? `${path}?${query}` : path,
    undefined,
    signal,
  );
  return { rows: data, next };
}

/** Filters of the job history. `state` is a job state, `active` or `ended`. `input_id` needs `kind`. */
export interface JobQuery {
  state?: string;
  kind?: string;
  host?: string;
  prefix?: string;
  input_id?: string;
}
export type HistoryPage = { next_cursor: string | null } & Record<string, unknown>;
const history = (path: string, query: object, signal?: AbortSignal) =>
  request<HistoryPage>(
    'GET',
    `${path}?${new URLSearchParams(Object.entries(query).flatMap(([k, v]) => (v === undefined || v === null || v === '' ? [] : [[k, String(v)]])))}`,
    undefined,
    signal,
  );

export const api = {
  state: (signal?: AbortSignal) => request<BrewState>('GET', '/api/state', undefined, signal),
  jobs: (query: JobQuery & { cursor?: string | null; limit?: number }, signal?: AbortSignal) =>
    history('/api/jobs', query, signal),
  // Only job detail includes the submission-time prompt_text.
  job: (id: string, signal?: AbortSignal) =>
    request<JobDetail>('GET', `/api/jobs/${encodeURIComponent(id)}`, undefined, signal),
  releaseActivation: (signal?: AbortSignal) =>
    request<unknown>('GET', '/api/releases/activation', undefined, signal),
  addModel: (model: NewModel) => request<Model>('POST', '/api/models', model),
  lineage: (id: string, candidates: string[], signal?: AbortSignal) => {
    const query = new URLSearchParams(
      candidates.map((candidate, i) => [`candidate_${i + 1}`, candidate]),
    );
    return request<import('./lineage').LineageReport>(
      'GET',
      `/api/models/${encodeURIComponent(id)}/lineage?${query}`,
      undefined,
      signal,
    );
  },
  removeModel: (id: string) => request<void>('DELETE', `/api/models/${encodeURIComponent(id)}`),
  addPrompt: (prompt: NewPrompt) => request<Prompt>('POST', '/api/prompts', prompt),
  updatePrompt: (id: string, prompt: NewPrompt) =>
    request<Prompt>('PUT', `/api/prompts/${encodeURIComponent(id)}`, prompt),
  deletePrompt: (id: string) => request<void>('DELETE', `/api/prompts/${encodeURIComponent(id)}`),
  queueJob: (job: NewJob, key: string, allowDuplicate = false) =>
    request<JobReceipt>('POST', '/api/jobs', job, undefined, submitHeaders(key, allowDuplicate)),
  suggestPaths: (host: string, prefix: string, signal?: AbortSignal) =>
    request<unknown>('POST', '/api/suggestions/paths', { host, prefix }, signal),
  // Durable conversion workflow (controller runs inspect → plan → convert → verify).
  conversionEligibility: (body: unknown, signal?: AbortSignal) =>
    request<EligibilityEntry>('POST', '/api/conversions/eligibility', body, signal),
  startConversion: (body: unknown, key: string, allowDuplicate = false) =>
    requestWithStatus<unknown>(
      'POST',
      '/api/conversions',
      body,
      undefined,
      submitHeaders(key, allowDuplicate),
    ),
  conversions: (signal?: AbortSignal) =>
    request<unknown>('GET', '/api/conversions', undefined, signal),
  conversionHistory: (query: { cursor?: string | null; limit?: number }, signal?: AbortSignal) =>
    history('/api/conversions/history', query, signal),
  conversion: (id: string, signal?: AbortSignal) =>
    request<unknown>('GET', `/api/conversions/${encodeURIComponent(id)}`, undefined, signal),
  cancelConversion: (id: string) =>
    request<unknown>('POST', `/api/conversions/${encodeURIComponent(id)}/cancel`, {}),
  settings: (signal?: AbortSignal) =>
    request<{ hosts: HostReadiness[] }>('GET', '/api/settings', undefined, signal),
  saveSettings: (host: string, body: unknown) =>
    request<HostReadiness>('PUT', `/api/settings/${encodeURIComponent(host)}`, body),
  adminState: (signal?: AbortSignal) =>
    request<unknown>('GET', '/api/admin/state', undefined, signal),
  prepareWeights: (body: import('./contract.gen').NewWeightPrepare) =>
    request<{ job_id: string }>('POST', '/api/admin/weight-prepare', body),
  planDirectory: (body: import('./model-directories').DirectoryChange) =>
    request<unknown>('POST', '/api/admin/model-directories/plan', body),
  confirmDirectory: (body: { worker: string; revision: number; confirmation: string }) =>
    request<unknown>('POST', '/api/admin/model-directories/confirm', body),
  adminAction: (action: unknown) => request<unknown>('POST', '/api/admin/actions', action),
  profileCatalog: (signal?: AbortSignal) =>
    request<unknown>('GET', '/api/profiles/catalog', undefined, signal),
  ggufCatalog: (signal?: AbortSignal) =>
    request<unknown>('GET', '/api/profiles/gguf-catalog', undefined, signal),
  profiles: (signal?: AbortSignal) => request<unknown>('GET', '/api/profiles', undefined, signal),
  saveProfile: (body: unknown) => request<unknown>('POST', '/api/profiles', body),
  cancelJob: (id: string) =>
    request<JobSummary>('POST', `/api/jobs/${encodeURIComponent(id)}/cancel`, {}),
  // Weight-space programming: trace slices, scratch revisions, diffs.
  trace: (
    id: string,
    query: Record<string, string | number>,
    view: '' | 'tensor' | 'logit-lens' | 'model-logits' | 'features' | 'routing-atlas' = '',
    signal?: AbortSignal,
  ) =>
    request<unknown>(
      'GET',
      `/api/jobs/${encodeURIComponent(id)}/trace${view ? `/${view}` : ''}?${new URLSearchParams(Object.entries(query).map(([k, v]) => [k, String(v)]))}`,
      undefined,
      signal,
    ),
  interventions: (signal?: AbortSignal) =>
    request<unknown>('GET', '/api/interventions', undefined, signal),
  scratch: (signal?: AbortSignal) => request<unknown>('GET', '/api/scratch', undefined, signal),
  listScratch: (signal?: AbortSignal) => request<unknown>('GET', '/api/scratch', undefined, signal),
  listDirections: (signal?: AbortSignal) =>
    request<{ directions: DirectionSummary[] }>('GET', '/api/directions', undefined, signal),
  runHeretic: (body: RunHereticRequest, key: string) =>
    request<JobSummary>('POST', '/api/scratch/heretic', body, undefined, {
      'Idempotency-Key': key,
    }),
  ablateDirection: (id: string, body: AblateDirectionRequest, key: string) =>
    request<unknown>(
      'POST',
      `/api/scratch/${encodeURIComponent(id)}/ablate_direction`,
      body,
      undefined,
      { 'Idempotency-Key': key },
    ),
  computeDirection: (
    body: Omit<wire.BehaviorDirectionJob, 'kind'>,
    key: string,
    allowDuplicate = false,
  ) =>
    request<JobReceipt>(
      'POST',
      '/api/jobs',
      { ...body, kind: 'behavior_direction' },
      undefined,
      submitHeaders(key, allowDuplicate),
    ),
  runContrastiveLora: (id: string, body: wire.ContrastiveLoraRequest, key: string) =>
    request<JobReceipt>(
      'POST',
      `/api/scratch/${encodeURIComponent(id)}/contrastive-lora`,
      body,
      undefined,
      { 'Idempotency-Key': key },
    ),
  rotationLists: (signal?: AbortSignal) =>
    request<{ rotation_lists: import('./contract.gen').RotationList[] }>(
      'GET',
      '/api/rotation-lists',
      undefined,
      signal,
    ),
  importRotationList: (file: File, name: string, source: string) =>
    request<import('./contract.gen').RotationList>(
      'POST',
      `/api/rotation-lists?${new URLSearchParams({ name, ...(source ? { source } : {}) })}`,
      file,
    ),
  removeRotationList: (id: string) =>
    request<void>('DELETE', `/api/rotation-lists/${encodeURIComponent(id)}`),
  rotateNeurons: (
    id: string,
    body: { sha256: string; rotation_list_id: string; rotation_list_sha256: string },
    key: string,
  ) =>
    request<unknown>(
      'POST',
      `/api/scratch/${encodeURIComponent(id)}/rotate_neurons`,
      body,
      undefined,
      { 'Idempotency-Key': key },
    ),
  scratchLoras: (id: string, signal?: AbortSignal) =>
    request<{ lora_exports: import('./contract.gen').LoraExport[] }>(
      'GET',
      `/api/scratch/${encodeURIComponent(id)}/lora`,
      undefined,
      signal,
    ),
  exportScratchLora: (
    id: string,
    body: import('./contract.gen').ScratchLoraExportRequest,
    key: string,
  ) =>
    request<import('./contract.gen').LoraExport | import('./contract.gen').Job>(
      'POST',
      `/api/scratch/${encodeURIComponent(id)}/lora`,
      body,
      undefined,
      { 'Idempotency-Key': key },
    ),
  exportRotationListLora: (
    id: string,
    body: import('./contract.gen').RotationListLoraExportRequest,
    key: string,
  ) =>
    request<import('./contract.gen').LoraExport | import('./contract.gen').Job>(
      'POST',
      `/api/rotation-lists/${encodeURIComponent(id)}/lora`,
      body,
      undefined,
      { 'Idempotency-Key': key },
    ),
  loraExports: (signal?: AbortSignal) =>
    request<{ lora_exports: import('./contract.gen').LoraExport[] }>(
      'GET',
      '/api/lora-exports',
      undefined,
      signal,
    ),
  registerLoraExport: (id: string, body: import('./contract.gen').RegisterLoraExportRequest) =>
    request<{
      lora_export: import('./contract.gen').LoraExport;
      models: import('./contract.gen').Model[];
    }>('POST', `/api/admin/lora-exports/${encodeURIComponent(id)}/register`, body),
  // Findings (X10): read only.
  findings: (signal?: AbortSignal, at?: { cursor?: string; limit?: number }) =>
    page('/api/findings', at, signal),
  finding: (id: string, signal?: AbortSignal) =>
    request<unknown>('GET', `/api/findings/${encodeURIComponent(id)}`, undefined, signal),
  crosscoder: (id: string, signal?: AbortSignal) =>
    request<unknown>('GET', `/api/crosscoders/${encodeURIComponent(id)}`, undefined, signal),
  /** Removes the report and its weight file. */
  removeCrosscoder: (id: string) =>
    request<void>('DELETE', `/api/crosscoders/${encodeURIComponent(id)}`),
  // The list has the latest version of each SAE.
  saes: (signal?: AbortSignal) => request<unknown>('GET', '/api/saes', undefined, signal),
  saeVersion: (id: string, version: number, signal?: AbortSignal) =>
    request<unknown>(
      'GET',
      `/api/saes/${encodeURIComponent(id)}/versions/${version}`,
      undefined,
      signal,
    ),
  /** Removes the weight file of one version. The record stays. */
  removeSaeWeights: (id: string, version: number) =>
    request<unknown>('DELETE', `/api/saes/${encodeURIComponent(id)}/versions/${version}`),
  diff: (
    kind: 'tensors' | 'traces' | 'behavior' | 'token-loss',
    query: string,
    signal?: AbortSignal,
  ) => request<unknown>('GET', `/api/diff/${kind}?${query}`, undefined, signal),
  // Spectral weight health (X2). The controller answers 202 with the job ID.
  weightSpectra: (body: import('./spectra').SpectraRequest, key: string) =>
    request<{ id: string }>('POST', '/api/weight-spectra', body, undefined, {
      'Idempotency-Key': key,
    }),
  scratchRevision: (id: string, signal?: AbortSignal) =>
    request<unknown>('GET', `/api/scratch/${encodeURIComponent(id)}`, undefined, signal),
  direction: (id: string, version: number, signal?: AbortSignal) =>
    request<unknown>(
      'GET',
      `/api/directions/${encodeURIComponent(id)}/versions/${version}`,
      undefined,
      signal,
    ),
  // Built-in agent (W15). The provider API key has its own write-only calls in AgentProviderSettings.
  agentProvider: (signal?: AbortSignal) =>
    request<unknown>('GET', '/api/settings/agent-provider', undefined, signal),
  saveAgentProvider: (body: unknown) =>
    request<unknown>('PUT', '/api/settings/agent-provider', body),
  agentSessions: (signal?: AbortSignal, cursor?: string) =>
    page('/api/agent/sessions', { cursor }, signal),
  agentSession: (id: string, signal?: AbortSignal) =>
    request<unknown>('GET', `/api/agent/sessions/${encodeURIComponent(id)}`, undefined, signal),
  startAgentSession: (body: { goal: string; model_id: string }, key: string) =>
    request<unknown>('POST', '/api/agent/sessions', body, undefined, { 'Idempotency-Key': key }),
  cancelAgentSession: (id: string) =>
    request<unknown>('POST', `/api/agent/sessions/${encodeURIComponent(id)}/cancel`, {}),
  // Operator only. The agent MCP interface has no route to this action.
  approveScratch: (
    id: string,
    body: { sha256: string; acknowledge_bundle?: string },
    key: string,
  ) =>
    request<unknown>(
      'POST',
      `/api/admin/scratch/${encodeURIComponent(id)}/approve`,
      body,
      undefined,
      { 'Idempotency-Key': key },
    ),
  /** Remove a revision that was not published and has no children. This is also the way to decline a publish request. */
  discardScratch: (id: string, key: string) =>
    request<unknown>('POST', `/api/scratch/${encodeURIComponent(id)}/discard`, {}, undefined, {
      'Idempotency-Key': key,
    }),
  // Operator only: remove the files of published lineage. The record stays.
  discardScratchFiles: (id: string, body: { sha256: string }, key: string) =>
    request<unknown>(
      'POST',
      `/api/admin/scratch/${encodeURIComponent(id)}/discard-files`,
      body,
      undefined,
      { 'Idempotency-Key': key },
    ),
  // 202 with a job, or 200 with the revision when the controller can finish the checks itself.
  checkScratch: (
    id: string,
    body: { sha256: string; thresholds?: import('./scratch').Thresholds },
    key: string,
  ) =>
    request<unknown>('POST', `/api/scratch/${encodeURIComponent(id)}/checks`, body, undefined, {
      'Idempotency-Key': key,
    }),
  // Judged answer checks. Answer text comes only from the label routes, on demand.
  evaluationSets: (signal?: AbortSignal) =>
    request<{ sets: import('./contract.gen').EvaluationSetSummary[] }>(
      'GET',
      '/api/evaluation-sets',
      undefined,
      signal,
    ),
  judgeAnswers: (id: string, body: wire.AnswerCheckRequest, key: string) =>
    request<unknown>(
      'POST',
      `/api/scratch/${encodeURIComponent(id)}/judge_answers`,
      body,
      undefined,
      { 'Idempotency-Key': key },
    ),
  scoreNeurons: (id: string, body: wire.NeuronScoreRequest, key: string) =>
    request<unknown>(
      'POST',
      `/api/scratch/${encodeURIComponent(id)}/score_neurons`,
      body,
      undefined,
      { 'Idempotency-Key': key },
    ),
  answerRuns: (id: string, signal?: AbortSignal) =>
    request<wire.AnswerRun[]>(
      'GET',
      `/api/scratch/${encodeURIComponent(id)}/answer-runs`,
      undefined,
      signal,
    ),
  /** Operator only: lets one prepared run send answers to the provider. */
  approveHostedJudge: (run: string, body: wire.AnswerHostedApproval) =>
    request<wire.AnswerRun>(
      'POST',
      `/api/answer-runs/${encodeURIComponent(run)}/approve-hosted`,
      body,
    ),
  // Rotation searches: campaigns of score, rotate, convert and judge rounds.
  searchRotations: (id: string, body: wire.RotationSearchStart, key: string) =>
    request<wire.RotationSearch>(
      'POST',
      `/api/scratch/${encodeURIComponent(id)}/search_rotations`,
      body,
      undefined,
      { 'Idempotency-Key': key },
    ),
  rotationSearches: (signal?: AbortSignal) =>
    request<wire.RotationSearch[]>('GET', '/api/rotation-searches', undefined, signal),
  continueRotationSearch: (id: string) =>
    request<wire.RotationSearch>(
      'POST',
      `/api/rotation-searches/${encodeURIComponent(id)}/continue`,
      {},
    ),
  stopRotationSearch: (id: string) =>
    request<wire.RotationSearch>(
      'POST',
      `/api/rotation-searches/${encodeURIComponent(id)}/stop`,
      {},
    ),
  cancelRotationSearch: (id: string) =>
    request<wire.RotationSearch>(
      'POST',
      `/api/rotation-searches/${encodeURIComponent(id)}/cancel`,
      {},
    ),
  testRotationSearchResult: (id: string, final_max_hours: number) =>
    request<wire.RotationSearch>(
      'POST',
      `/api/rotation-searches/${encodeURIComponent(id)}/final-test`,
      { final_max_hours },
    ),
  cancelAnswerRun: (run: string) =>
    request<wire.AnswerRun>('POST', `/api/answer-runs/${encodeURIComponent(run)}/cancel`, {}),
  // Automation flows: durable branching DAG pipelines.
  flows: (query: { cursor?: string | null; limit?: number } = {}, signal?: AbortSignal) => {
    const params = new URLSearchParams();
    if (query.cursor) params.set('cursor', query.cursor);
    if (query.limit) params.set('limit', String(query.limit));
    const qs = params.toString();
    return request<wire.FlowListResponse>(
      'GET',
      qs ? `/api/flows?${qs}` : '/api/flows',
      undefined,
      signal,
    );
  },
  flow: (id: string, signal?: AbortSignal) =>
    request<wire.FlowDetail>('GET', `/api/flows/${encodeURIComponent(id)}`, undefined, signal),
  createFlow: (body: wire.NewFlow, key: string) =>
    request<wire.Flow>('POST', '/api/flows', body, undefined, { 'Idempotency-Key': key }),
  approveFlowStep: (flowId: string, stepId: string, body: wire.ApproveFlowStepRequest = {}) =>
    request<wire.Flow>(
      'POST',
      `/api/flows/${encodeURIComponent(flowId)}/steps/${encodeURIComponent(stepId)}/approve`,
      body,
    ),
  cancelFlow: (id: string) =>
    request<wire.Flow>('POST', `/api/flows/${encodeURIComponent(id)}/cancel`, {}),
  // Encrypted Hugging Face publishing token vault (status only on GET; plaintext is never returned).
  hfTokens: (signal?: AbortSignal) =>
    request<wire.HfTokenStatusList>('GET', '/api/settings/hf-tokens', undefined, signal),
  hfTokenStatus: (signal?: AbortSignal) =>
    request<wire.HfTokenVaultStatus>('GET', '/api/settings/hf-token', undefined, signal),
  setHfToken: (token: string) =>
    request<wire.HfTokenVaultStatus>('PUT', '/api/settings/hf-token', { token }),
  deleteHfToken: () => request<wire.HfTokenVaultStatus>('DELETE', '/api/settings/hf-token'),
  nextAnswerLabel: (host: string, skip: string[], signal?: AbortSignal) =>
    request<wire.AnswerLabelPage>(
      'GET',
      `/api/answer-labels?${new URLSearchParams({ host, ...(skip.length ? { skip: skip.join(',') } : {}) })}`,
      undefined,
      signal,
    ),
  labelAnswer: (body: wire.AnswerLabel) =>
    request<wire.AnswerLabelPage>('POST', '/api/answer-labels', body),
  undoAnswerLabel: (host: string) =>
    request<wire.AnswerLabelPage>('POST', '/api/answer-labels/undo', { host }),
  calibrateJudge: (body: wire.JudgeCalibrationRequest) =>
    request<wire.JudgeCalibrationRecord>('POST', '/api/judge-calibrations', body),
  // Live weight editing and bounded self-editing runs (not release-qualified).
  liveContainers: (host?: string, signal?: AbortSignal) =>
    request<{ host_id: string; containers: import('./live-weights').LiveContainerInfo[] }>(
      'GET',
      host ? `/api/live/containers?${new URLSearchParams({ host })}` : '/api/live/containers',
      undefined,
      signal,
    ),
  liveSessions: (signal?: AbortSignal) =>
    request<{ sessions: wire.LiveSessionRecord[] }>('GET', '/api/live/sessions', undefined, signal),
  liveSession: (id: string, signal?: AbortSignal) =>
    request<wire.LiveSessionDetail>(
      'GET',
      `/api/live/sessions/${encodeURIComponent(id)}`,
      undefined,
      signal,
    ),
  createLiveSession: (body: wire.CreateLiveSessionRequest) =>
    request<wire.LiveSessionRecord>('POST', '/api/live/sessions', body),
  deleteLiveSession: (id: string) =>
    request<wire.LiveSessionRecord>('DELETE', `/api/live/sessions/${encodeURIComponent(id)}`),
  liveTensors: (
    id: string,
    query: { offset?: number; limit?: number; query?: string } = {},
    signal?: AbortSignal,
  ) => {
    const params = new URLSearchParams();
    if (query.offset !== undefined) params.set('offset', String(query.offset));
    if (query.limit !== undefined) params.set('limit', String(query.limit));
    if (query.query?.trim()) params.set('query', query.query.trim());
    const qs = params.toString();
    return request<import('./live-weights').LiveTensorPage>(
      'GET',
      `/api/live/sessions/${encodeURIComponent(id)}/tensors${qs ? `?${qs}` : ''}`,
      undefined,
      signal,
    );
  },
  liveRead: (
    id: string,
    body: { tensor: string; row?: number; col?: number; count?: number },
    signal?: AbortSignal,
  ) =>
    request<import('./live-weights').LiveTensorReadReply>(
      'POST',
      `/api/live/sessions/${encodeURIComponent(id)}/read`,
      body,
      signal,
    ),
  liveEdit: (id: string, body: import('./live-weights').LiveEditRequest) =>
    request<import('./live-weights').LiveEditReply>(
      'POST',
      `/api/live/sessions/${encodeURIComponent(id)}/edit`,
      body,
    ),
  liveUndo: (id: string, edit_id?: string) =>
    request<Record<string, unknown>>(
      'POST',
      `/api/live/sessions/${encodeURIComponent(id)}/undo`,
      edit_id ? { edit_id } : {},
    ),
  liveRestore: (id: string, tensor?: string) =>
    request<import('./live-weights').LiveRestoreReply>(
      'POST',
      `/api/live/sessions/${encodeURIComponent(id)}/restore`,
      tensor ? { tensor } : {},
    ),
  liveCheckRestore: (id: string) =>
    request<import('./live-weights').LiveCheckRestoreReply>(
      'POST',
      `/api/live/sessions/${encodeURIComponent(id)}/check-restore`,
      {},
    ),
  liveAsk: (id: string, body: import('./live-weights').LiveAskRequest) =>
    request<import('./live-weights').LiveAskReply>(
      'POST',
      `/api/live/sessions/${encodeURIComponent(id)}/ask`,
      body,
    ),
  liveValidate: (id: string, body: import('./live-weights').LiveValidateRequest) =>
    request<Record<string, unknown>>(
      'POST',
      `/api/live/sessions/${encodeURIComponent(id)}/validate`,
      body,
    ),
  liveExport: (id: string, body: wire.LiveExportRequest, bearerToken?: string) => {
    const token = bearerToken?.trim();
    return request<wire.LiveExportResponse>(
      'POST',
      `/api/live/sessions/${encodeURIComponent(id)}/export`,
      body,
      undefined,
      token ? { Authorization: `Bearer ${token}` } : undefined,
    );
  },
  liveExportLora: (id: string, body: wire.LiveLoraExportRequest, bearerToken?: string) => {
    const token = bearerToken?.trim();
    return request<wire.LiveLoraExportResponse>(
      'POST',
      `/api/live/sessions/${encodeURIComponent(id)}/export-lora`,
      body,
      undefined,
      token ? { Authorization: `Bearer ${token}` } : undefined,
    );
  },
  startLiveSelfEdit: (id: string, body: Record<string, unknown>) =>
    request<wire.LiveSelfEditRunRecord>(
      'POST',
      `/api/live/sessions/${encodeURIComponent(id)}/self-edit`,
      body,
    ),
  liveSelfEditRun: (runId: string, signal?: AbortSignal) =>
    request<wire.LiveSelfEditRunRecord>(
      'GET',
      `/api/live/self-edit/${encodeURIComponent(runId)}`,
      undefined,
      signal,
    ),
  cancelLiveSelfEditRun: (runId: string) =>
    request<wire.LiveSelfEditRunRecord>(
      'POST',
      `/api/live/self-edit/${encodeURIComponent(runId)}/cancel`,
      {},
    ),
};

export function errorText(error: unknown): string {
  if (error instanceof Error) return error.message;
  return String(error);
}

/** Only a controller rejection, or a refusal during a release update, tells us it did not accept the POST. */
export function rejectedSubmission(error: unknown): boolean {
  return (
    error instanceof ApiError &&
    (error.draining || (error.controllerError && error.status >= 400 && error.status < 500))
  );
}

export function submissionError(error: unknown): string {
  const text = errorText(error);
  if (rejectedSubmission(error)) return text;
  return `${text} Check Jobs, or retry with the same inputs without reloading to reuse the key. The controller also checks for active and recent matches.`;
}
