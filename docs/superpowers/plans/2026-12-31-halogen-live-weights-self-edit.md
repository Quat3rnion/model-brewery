# Halogen Live-Weights and Self-Editing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a clean-room Apache-2.0 live weight-editing and autonomous self-editing system inside Model Brewery targeting `halogen-flash-server` models (both native `.hgn` v2 checkpoints and Loom `parameter/*.safetensors` packages) in both attach-to-running and isolated modes.

**Architecture:** A persistent unprivileged host daemon (`crates/live-daemon`) on the GPU worker manages container discovery/isolated launch (under `resource-queue`), an exclusive GPU lock, a dead-man's-switch restore watchdog, a unified Halogen HTTP proxy, local sealed registered-evaluation execution, and non-destructive checkpoint export. It speaks JSON-lines over stdio to an embedded pure-stdlib Python probe (`tools/live_probe.py`) running inside the target container's PID namespace with `CAP_SYS_PTRACE` (via an ephemeral `--network=none --read-only` sidecar in attach mode or `docker exec` in isolated mode) to perform 4 KB-sliced `/proc/<pid>/mem` reads/writes, spill-guard verification, undo, and disk restore. Model Brewery's Rust controller (`crates/controller/src/live/`) connects over a local Unix socket or supervised SSH tunnel, persists sessions/edits/runs in SQLite, exposes OpenAPI `/api/live/*` routes and scoped `/mcp` tools, drives the running Halogen model in a coherence-guarded self-editing loop with code-only statistical grading, and surfaces the Stage 1 **Live** Svelte view (`web/src/views/LiveWeights.svelte`).

**Tech Stack:** Rust (edition 2024, Rust 1.99.1, tokio, axum, reqwest, rusqlite, serde, sha2, subtle), Python 3 stdlib (`tools/live_probe.py`), Svelte 5 + TypeScript + Vite + Playwright (`web/`), OpenAPI 3 (`api/openapi.json`).

**Spec:** `docs/superpowers/specs/2026-12-31-halogen-live-weights-self-edit-design.md`

## Global Constraints

- **License & clean-room:** Apache-2.0 clean-room implementation; zero AGPL-3.0 code or dependencies copied from `Aero-by-AI/live-weights`.
- **Qualification notice:** Label all live edits, self-editing runs, grader verdicts, and exported copies as `not release-qualified` in API output, UI, and reports.
- **Public repo hygiene:** Zero private hostnames, IP addresses, home paths, email addresses, or tokens in code, tests, docs, or fixtures.
- **Workspace & dependencies:** Reuse existing `Cargo.lock` dependencies (no new external Rust crates unless explicitly justified and lockfile-updated); keep Cargo workspace version `0.1.0` synchronized across controller, worker, engine, and live-daemon.
- **API contract:** Declare every route in `api/openapi.json` and regenerate `web/src/lib/contract.gen.ts` with `npm --prefix web run contract`.
- **Operational settings:** Every operational worker/daemon setting must be editable in `Settings` or listed read-only with its rationale (`AGENTS.md`).
- **Testing & coverage:** All tests in `./check` must pass without GPU, Docker, or host-private paths, while meeting or exceeding every floor in `coverage-policy.json` (and preserving `cargo fmt --all` and clippy cleanly).
- **UI conventions:** Follow `DESIGN.md` tokens (`web/src/app.css`), `Poller` + `feed.ts` SSE updates, `WorkflowGate`, `HostSelect`, `Submit`, `Confirm`, `Badge`, and WCAG A/AA accessibility.

## Review Focus

1. **Off-boundary 4 KB page crossing on `amdgpu`:** A write starting at `0x1FF0` of length `48` bytes crosses a 4,096-byte virtual page boundary; `tools/live_probe.py` must slice every read and write into non-crossing sub-ranges `[0x1FF0..0x2000)` and `[0x2000..0x2020)` with no write exceeding 4,096 bytes (pinned in Task 1).
2. **Silent neighbor-tensor VRAM spill:** Any unexpected change to an untouched tensor's boundary fingerprint after a write batch must immediately trigger `spill_detected`, restore all modified tensors from disk, and refuse further writes (pinned in Task 1).
3. **Stale KV prefix cache in attach mode:** Attaching to a container with `HALOGEN_PROMPT_CACHE != 0` or non-empty `HALOGEN_CACHE_DIR` must block `self_edit` and `validate`, and any graded reply reporting `timings.cache_n > 0` must be rejected rather than scored (pinned in Tasks 2 and 5).
4. **Controller crash or SSH disconnect while weights are mutated:** When lease heartbeats stop or the controller disconnects, `brewery-live-daemon`'s dead-man's-switch watchdog must automatically restore all modified bytes from disk (or tear down the isolated container) before releasing locks (pinned in Task 2).
5. **Mutated model breaks its own coherence or tool calling mid-self-edit:** When an edit causes the coherence probe to fail (HTTP 500, empty/repetitive text, non-finite/garbage output) or causes two consecutive unparseable tool-call turns, the self-edit harness must automatically call `undo`, record an `auto_rollback` event, and resume with the restored model (pinned in Task 6).

---

## File Structure

### Created Files
- `tools/live_probe.py` — Pure-stdlib Python `-I` in-container probe: HGN v2 and Loom SafeTensors header parsers, `/proc/<pid>/maps` 3-point fingerprint matcher, 4 KB-sliced `/proc/<pid>/mem` engine, codecs (`F32`/`F16`/`BF16`/`Q4_0`/`Q8_0`/`Q8G64`), edit ops + net-delta scaling, spill guard, undo stack, disk restore, JSON-lines stdio server, and loopback HTTP relay.
- `tools/test_live_probe.py` — Unit and synthetic-memory tests for `tools/live_probe.py` (no GPU/Docker/root required).
- `crates/live-daemon/Cargo.toml` — Workspace crate for `brewery-live-daemon`.
- `crates/live-daemon/src/{lib.rs,main.rs,protocol.rs,docker.rs,watchdog.rs,eval_local.rs,export.rs}` — Unix-socket daemon with bearer auth, workspace-version handshake, attach/isolated Docker orchestration + `resource-queue`, probe stdio manager, lease watchdog, Halogen HTTP proxy, local sealed registered-evaluation runner, and non-destructive HGN/Loom exporter.
- `deploy/live-daemon/{model-brewery-live-daemon.service,install.py}` — Operator systemd unit and installer matching `deploy/lan/`.
- `crates/controller/src/live/{mod.rs,client.rs,grader.rs,self_edit.rs,self_edit_prompt.md,routes.rs}` — Controller live service, local/SSH-tunnel daemon client, deterministic statistical grader, coherence-guarded self-editing agent harness, and Axum HTTP handlers.
- `crates/controller/src/store/live.rs` — SQLite persistence for `live_sessions`, `live_edits`, and `live_self_edit_runs`.
- `crates/controller/tests/http_live.rs` — End-to-end controller HTTP + MCP + self-edit + grader + auth tests using a mock live daemon.
- `web/src/lib/{live-weights.ts,live-weights.test.ts}` — Frontend types, parsers, battery validation, and unit tests.
- `web/src/views/LiveWeights.svelte` — Stage 1 **Live** view (session attach/launch, self-edit runner, edit timeline, scorecard, transcript, quick read/ask drawer, operator export).
- `web/tests/flows/live-weights.spec.mjs` — Playwright flow and accessibility tests (1280/390 dark/light).

### Modified Files
- `crates/worker/src/{worker_settings.rs,worker_settings_tests.rs,operational.rs}` — Live-daemon editable and read-only operational settings.
- `web/src/lib/worker-settings.ts` — UI metadata/units for the new editable live-daemon worker settings.
- `crates/controller/src/{main.rs,web.rs,store.rs,feed.rs}` — Wire `live` module, SQLite migration, SSE triggers, and Axum routes.
- `crates/controller/src/mcp/{tools.rs,coverage.md}` — Register scoped `/mcp` live tools (strictly omitting session create/delete, self-edit start/cancel, and export).
- `crates/controller/src/agent/system_prompt.md` — Document the new MCP live tools so `system_prompt_uses_catalog_tools_and_reserves_approval_for_operator` stays green.
- `api/openapi.json` & `web/src/lib/contract.gen.ts` — Full `/api/live/*` contract and regenerated TypeScript definitions.
- `web/src/{App.svelte,lib/api.ts,lib/route.svelte.ts}` — Add `#/live` route, API client methods, and top-level navigation entry.
- `web/tests/flows/mock/scenarios.mjs` — Mock live session/self-edit fixtures for Playwright tests.
- `deploy/package.py`, `coverage-policy.json`, `OPERATOR.md`, `DESIGN.md`, `CHANGELOG.md` — Packaging, coverage floor, and documentation.

---

### Task 1: Pure-Stdlib In-Container Live Probe (`tools/live_probe.py`)

**Files:**
- Create: `tools/live_probe.py`
- Test: `tools/test_live_probe.py`

**Interfaces:**
- Consumes: Python 3.12+ standard library only (`struct`, `math`, `json`, `hashlib`, `os`, `re`, `random`, `http.client`, `threading`, `pathlib`).
- Produces:
  - `slice_4k_ranges(addr: int, length: int) -> list[tuple[int, int]]`
  - `MemoryBackend` protocol + `ProcMemBackend(pid: int)` / in-memory test double (`MemoryFileBackend`)
  - `parse_hgn_v2(path: Path) -> list[TensorRecord]` and `parse_loom_package(pkg_dir: Path, approved_roots: list[Path]) -> list[TensorRecord]`
  - `LiveProbeSession`:
    - `discover_engine(proc_root: Path) -> EngineIdentity` (`pid`, `start_ticks`, `exe`, `cmdline`)
    - `map_tensors() -> MapSummary` (3-point unique match across writable VMAs, rejecting `r--*` mappings and ambiguous/all-zero tensors; populates `boundary_guards`)
    - `list_tensors(offset: int, limit: int, query: str | None) -> dict`
    - `read_tensor(name: str, row: int, col: int, count: int) -> dict`
    - `apply_edit(spec: dict) -> dict` (ops: `set_scalar`, `add_scalar`, `scale`, `add_constant`, `set_constant`, `add_vector`, `project_out`, `noise`; codecs: `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q8G64`; bulk re-quantize vs scalar fixed-scale default + `requantize_block`; derived vectors `top_svd`/`row_unit`; single-writer lock + post-write spill guard + undo push)
    - `apply_scaled_net_delta(scale: float, base_snapshot_id: str | None) -> dict` (computes $W_{\text{orig}} + s \cdot (W_{\text{cand}} - W_{\text{orig}})$ for `0.9x`/`1.1x` stability)
    - `undo(edit_id: str | None) -> dict`
    - `restore(tensor: str | None) -> dict` (`None` restores all)
    - `check_restore() -> dict` (`weights_clean`, `modified_tensors`, `unexpected_changes`)
    - `http_relay(method: str, path: str, headers: dict, body_b64: str, port: int, timeout_s: float) -> dict`
  - CLI JSON-lines stdio loop (`python3 -I tools/live_probe.py --stdio ...`)

- [ ] **Step 1: Write failing tests for 4 KB slicing, codecs, checkpoint parsers, VMA matching, spill detection, and undo/restore**

Create `tools/test_live_probe.py` with tests asserting:
- `test_slice_4k_ranges_never_crosses_page_boundary`: `slice_4k_ranges(0x1FF0, 48)` returns `[(0x1FF0, 16), (0x2000, 32)]`; `slice_4k_ranges(0x1000, 8192)` returns `[(0x1000, 4096), (0x2000, 4096)]`; every chunk has `(a // 4096) == ((a + n - 1) // 4096)` and `n <= 4096`.
- `test_hgn_v2_and_loom_parsers`: synthetic HGN v2 file (`HGN1`, version 2, `BF16`, `Q8G64`, `HT4` + `.suh`/`.svh` companions, valid `xor32`) marks `BF16`/`Q8G64` weights editable and `HT4`/companions read-only; synthetic Loom dir (`model.json` + `parameter/layer0.safetensors` with `BF16`, verified `Q4_0` `U8`, unknown `U8`, and an out-of-root symlink) parses valid tensors, marks unknown `U8` read-only, and rejects path traversal.
- `test_vma_matching_rejects_readonly_and_ambiguous`: writable fake VMA matches unique 3-point tensor; `r--s` mapping is refused; two identical all-zero tensors are refused as ambiguous; repacked tensor bytes fail match and are marked read-only.
- `test_codecs_bulk_requant_and_scalar_fixed_scale`: `F32`/`F16`/`BF16` round-trip; `Q4_0`/`Q8_0`/`Q8G64` bulk `scale(2.0)` and `project_out` re-quantize blocks cleanly and report `requested_norm`, `stored_norm`, `max_quant_error`; `set_scalar` on `Q8G64` keeps scale fixed and rejects out-of-range unless `requantize_block=True`.
- `test_spill_guard_triggers_emergency_restore`: a mock `MemoryBackend` that corrupts 8 bytes at the start of tensor B during a write to tensor A causes `apply_edit` to return `spill_detected`, restore both A and B to disk bytes, and reject subsequent edits.
- `test_scaled_net_delta_and_restore_cycle`: apply 2 edits, snapshot net delta, apply `0.9x` and `1.1x` net delta from original weights, verify values match $W_{\text{orig}} + s \cdot \Delta W$, then `restore(None)` and assert `check_restore()["weights_clean"] is True`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest tools/test_live_probe.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'live_probe'`).

- [ ] **Step 3: Implement `tools/live_probe.py`**

Implement the parsers, 3-point VMA matcher, 4 KB-sliced `MemoryBackend`, codecs (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q8G64`), edit operations (`set_scalar`, `add_scalar`, `scale`, `add_constant`, `set_constant`, `add_vector`, `project_out`, `noise`, `top_svd` power iteration, `row_unit`, `apply_scaled_net_delta`), spill-guard verification, undo/restore, loopback HTTP relay, and JSON-lines stdio dispatcher in `tools/live_probe.py`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest tools/test_live_probe.py -v`
Expected: PASS (all tests green, 0 skips).

- [ ] **Step 5: Commit**

```bash
git add tools/live_probe.py tools/test_live_probe.py
git commit -m "feat(live): add pure-stdlib 4KB-safe in-container live weight probe"
```

---

### Task 2: Host Daemon Crate (`crates/live-daemon`) and Systemd Unit

**Files:**
- Create: `crates/live-daemon/Cargo.toml`
- Create: `crates/live-daemon/src/lib.rs`
- Create: `crates/live-daemon/src/main.rs`
- Create: `crates/live-daemon/src/protocol.rs`
- Create: `crates/live-daemon/src/docker.rs`
- Create: `crates/live-daemon/src/watchdog.rs`
- Create: `crates/live-daemon/src/eval_local.rs`
- Create: `crates/live-daemon/src/export.rs`
- Create: `deploy/live-daemon/model-brewery-live-daemon.service`
- Create: `deploy/live-daemon/install.py`

**Interfaces:**
- Consumes: `tools/live_probe.py` (embedded via `include_str!("../../../tools/live_probe.py")`), `brewery_worker::scratch_eval::registered::{Classifier, Partition}` (for worker-local registered eval scoring), workspace dependencies (`tokio`, `axum`, `reqwest`, `serde`, `serde_json`, `sha2`, `subtle`, `uuid`, `anyhow`, `libc`, `base64`).
- Produces:
  - Binary `brewery-live-daemon` listening on mode-`0600` Unix domain socket with constant-time bearer token check (`subtle::ConstantTimeEq`) against mode-`0600` token file.
  - Wire contract (`brewery_live_daemon::protocol`):
    - `HandshakeResponse { protocol_version: u32, workspace_version: String, capabilities: DaemonCapabilities }`
    - `ContainerInfo { id, name, image, status, engine_kind, checkpoint_path, checkpoint_format, prompt_cache_mode, cache_dir_set, api_port }`
    - `AttachRequest`, `LaunchIsolatedRequest`, `SessionStatus`, `EditRequest`, `EditResponse`, `RestoreResponse`, `CheckRestoreResponse`, `AskRequest`, `AskResponse`, `RegisteredEvalRequest`, `RegisteredEvalSummary` (aggregate counts + binary vectors only, no prompt text), `ExportRequest`, `ExportResponse`.
  - HTTP-over-Unix-socket endpoints matching the daemon protocol: `/v1/handshake`, `/v1/containers`, `/v1/sessions` (`POST`/`GET`/`DELETE`), `/v1/sessions/{id}/heartbeat`, `/v1/sessions/{id}/{tensors,read,edit,scaled-delta,undo,restore,check-restore,ask,proxy-chat,registered-eval,export}`.
  - Trait `DockerRuntime` + `ProbeTransport` so all daemon logic (attach cache policy, isolated conflict refusal, `/slots` drain, `resource-queue` hold, watchdog auto-restore, local registered eval, HGN/Loom export) is unit-tested in-process with fake runtimes (zero Docker/GPU needed).

- [ ] **Step 1: Scaffold `crates/live-daemon/Cargo.toml` and write failing unit/integration tests in `crates/live-daemon/src/`**

Write tests covering:
- `handshake_and_auth`: rejects missing/wrong bearer token (`401`), accepts valid token, returns `env!("CARGO_PKG_VERSION")` and `protocol_version = 1`.
- `attach_cache_policy_blocks_self_edit_when_cache_enabled`: mock container with `HALOGEN_PROMPT_CACHE=2` attaches with `self_edit_allowed = false` and `cache_blocking_reason`; rejects `validate`/`self_edit` proxy calls and rejects graded `ask` replies where `timings.cache_n > 0`; container with `HALOGEN_PROMPT_CACHE=0` and empty `HALOGEN_CACHE_DIR` attaches with `self_edit_allowed = true`.
- `isolated_launch_contract_and_conflict_refusal`: verifies HGN v2 and Loom (`HALOGEN_LOOM_MODE=native`, `HALOGEN_KV_SLOTS=2`, `HALOGEN_PROMPT_CACHE=0`, `--network=none`, `--cap-drop=ALL`, `--cap-add=SYS_PTRACE`, pinned `BREWERY_HALOGEN_IMAGE_ID`) command construction; verifies strict refusal (never stops any container) when `resource-queue` or RAM headroom fails.
- `watchdog_auto_restores_on_lease_expiry`: apply a mock edit with `lease_ttl = 100ms`, stop heartbeats, assert watchdog invokes `restore(all)` (attach mode) or `rm_container` (isolated mode) and marks session closed/expired.
- `local_registered_eval_never_leaks_prompts`: loads a synthetic `BREWERY_REGISTERED_EVALUATION_CACHE` directory containing `tune` and `final_gate` rows, runs them against a mock Halogen proxy, verifies returned `RegisteredEvalSummary` contains only counts, rates, and `Vec<bool>` pass/fail items (zero prompt strings).
- `non_destructive_export_hgn_and_loom`: exports a patched HGN v2 file to a new path and verifies original bytes are untouched while the copy has updated `xor32` checksums; exports a patched Loom package to a new directory and verifies unmodified shards are hardlinked/copied and modified shard has patched bytes + `not release-qualified` provenance JSON.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p brewery-live-daemon --locked --offline`
Expected: FAIL (unimplemented modules/types).

- [ ] **Step 3: Implement `crates/live-daemon` modules and `deploy/live-daemon/` unit**

Implement `protocol.rs`, `docker.rs`, `watchdog.rs`, `eval_local.rs`, `export.rs`, `lib.rs`, `main.rs`, plus `deploy/live-daemon/model-brewery-live-daemon.service` and `deploy/live-daemon/install.py` (following `deploy/lan/install.py` style, no host-specific paths or IPs).

- [ ] **Step 4: Run tests and clippy to verify they pass**

Run: `cargo test -p brewery-live-daemon --locked --offline && cargo clippy -p brewery-live-daemon --all-targets --locked --offline -- -D warnings`
Expected: PASS with 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add crates/live-daemon deploy/live-daemon Cargo.lock
git commit -m "feat(live-daemon): add host daemon with watchdog, Docker lifecycle, and exporter"
```

---

### Task 3: Operational Worker Settings for Live Daemon (`crates/worker` & `web`)

**Files:**
- Modify: `crates/worker/src/worker_settings.rs`
- Modify: `crates/worker/src/worker_settings_tests.rs`
- Modify: `crates/worker/src/operational.rs`
- Modify: `web/src/lib/worker-settings.ts`

**Interfaces:**
- Consumes: existing `worker_settings::Overrides`, `NON_EDITABLE`, and `web/src/lib/worker-settings.ts` `SETTINGS`.
- Produces:
  - Editable worker settings: `live_lease_ttl_secs` (`15..=600`, default `60`), `live_max_edit_bytes` (`4096..=268_435_456`, default `67_108_864`), `live_random_controls_default` (`3..=20`, default `10`), `live_drain_timeout_secs` (`1..=120`, default `15`), `live_isolated_enabled` (`bool`, default `false`).
  - Read-only `NON_EDITABLE` entries with explicit rationale: `BREWERY_LIVE_DAEMON_SOCKET`, `BREWERY_LIVE_DAEMON_TOKEN_PATH`, `BREWERY_LIVE_PROBE_IMAGE_ID`, `BREWERY_LIVE_ALLOWED_CONTAINER_PREFIX` (alongside existing `BREWERY_HALOGEN_IMAGE_ID`).

- [ ] **Step 1: Write failing tests in `crates/worker/src/worker_settings_tests.rs`**

Add tests asserting valid bounds for the 5 editable `live_*` settings, rejection of out-of-range values (e.g., `live_lease_ttl_secs = 5`, `live_random_controls_default = 2`), and presence of the 4 read-only `BREWERY_LIVE_*` keys in `NON_EDITABLE`.

- [ ] **Step 2: Run worker settings tests to verify they fail**

Run: `cargo test -p brewery-worker worker_settings --locked --offline`
Expected: FAIL.

- [ ] **Step 3: Implement the new settings in `crates/worker` and `web/src/lib/worker-settings.ts`**

Add the fields, bounds checks, effective-value mapping in `operational.rs`, `NON_EDITABLE` reasons, and UI descriptors in `web/src/lib/worker-settings.ts` using human units (seconds, MiB, count, switch).

- [ ] **Step 4: Run Rust and web settings tests**

Run: `cargo test -p brewery-worker --locked --offline && npm --prefix web test -- worker-settings`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/worker/src/worker_settings.rs crates/worker/src/worker_settings_tests.rs crates/worker/src/operational.rs web/src/lib/worker-settings.ts
git commit -m "feat(settings): expose live-daemon operational settings and read-only pins"
```

---

### Task 4: Controller Live Client, SSH Tunnel Supervisor, SQLite Store, and SSE Feed

**Files:**
- Create: `crates/controller/src/live/mod.rs`
- Create: `crates/controller/src/live/client.rs`
- Create: `crates/controller/src/store/live.rs`
- Modify: `crates/controller/src/store.rs`
- Modify: `crates/controller/src/feed.rs`
- Modify: `crates/controller/Cargo.toml` (add `brewery-live-daemon = { path = "../live-daemon" }`)

**Interfaces:**
- Consumes: `brewery_live_daemon::protocol::*`, existing `store::Store` and `feed::install`.
- Produces:
  - `live::client::DaemonClient`: connects via direct Unix socket (local host) or controller-supervised `ssh -NT -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=yes -L <local_sock>:<remote_sock> <alias>` (remote worker), performs `/v1/handshake` verifying exact `env!("CARGO_PKG_VERSION")` parity, sends bearer token, and exposes async typed methods for all daemon endpoints + background heartbeat task (`15 s` interval).
  - `Store` methods in `store/live.rs`: `add_live_session`, `update_live_session`, `live_session`, `live_sessions`, `add_live_edit`, `live_edits`, `add_live_self_edit_run`, `update_live_self_edit_run`, `live_self_edit_run`, `live_self_edit_runs`. Startup recovery marks any `running`/`attaching`/`editing` live sessions or runs as `failed` ("The controller stopped before the live session completed.").
  - SSE `state_feed` triggers: `live.session.created`, `live.session.updated`, `live.run.created`, `live.run.updated`.

- [ ] **Step 1: Write failing unit tests for daemon handshake/version-mismatch, SQLite CRUD/startup recovery, and SSE triggers**

Add tests in `crates/controller/src/live/client.rs` and `crates/controller/src/store/live.rs` testing:
- Direct Unix-socket client connects to an in-process test `brewery-live-daemon` router, succeeds on matching version, and refuses mismatched `workspace_version` with an upgrade diagnostic.
- SQLite `live_sessions`, `live_edits`, and `live_self_edit_runs` round-trip, ordered edit timeline, startup recovery of interrupted `running` rows, and `state_feed` trigger emission.

- [ ] **Step 2: Run controller unit tests to verify they fail**

Run: `cargo test -p brewery-controller live --locked --offline`
Expected: FAIL.

- [ ] **Step 3: Implement `client.rs`, `store/live.rs`, and `feed.rs` triggers**

Wire `brewery-live-daemon` dependency in `crates/controller/Cargo.toml`, add `pub(crate) mod live` in `store.rs`, install tables and triggers in `store.rs` and `feed.rs`, and implement `DaemonClient` (Unix socket HTTP transport + SSH tunnel supervisor + lease heartbeat task).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p brewery-controller live --locked --offline`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/controller/Cargo.toml Cargo.lock crates/controller/src/live/mod.rs crates/controller/src/live/client.rs crates/controller/src/store/live.rs crates/controller/src/store.rs crates/controller/src/feed.rs
git commit -m "feat(controller): add live-daemon client, SSH tunnel, SQLite store, and SSE feed"
```

---

### Task 5: Deterministic Statistical Grader and Matched Random-Control Engine

**Files:**
- Create: `crates/controller/src/live/grader.rs`

**Interfaces:**
- Consumes: `live::client::DaemonClient`, `brewery_live_daemon::protocol::*`.
- Produces:
  - `BatterySpec` (either `Custom { target_cases, neighbor_cases, held_out_cases }` with deterministic `Matcher` variants `ContainsAny`, `ContainsAll`, `ForbidAny`, `Regex`, `Exact`, OR `Registered { set_name, goal_direction, max_negative_regression }`)
  - `ValidationConfig { random_controls: usize, alpha_ctrl: f64, require_mcnemar: bool, mcnemar_alpha: f64, stability_min_ratio: f64, max_neighbor_regressions: usize, seed: u64 }`
  - `pub fn exact_mcnemar_two_sided(b: usize, c: usize) -> f64`
  - `pub fn holm_bonferroni(p_values: &[f64]) -> Vec<f64>`
  - `pub fn permutation_p_value(candidate_gain: i64, control_gains: &[i64]) -> f64`
  - `pub async fn evaluate_candidate(...) -> Result<ValidationScorecard>` (captures or reuses clean baseline, evaluates candidate on target/neighbor/sealed held-out rejecting any reply with `timings.cache_n > 0`, runs `0.9x` and `1.1x` net-delta perturbation stability, restores weights, runs `K` matched seeded random controls matching target tensors/layers/L2 norm, computes permutation + McNemar/Holm verdict, restores all weights cleanly, returns `ValidationScorecard` marked `not_release_qualified: true`).

- [ ] **Step 1: Write failing tests for statistical math, cache-hit rejection, perturbation stability, random controls, and sealed held-out grading**

In `crates/controller/src/live/grader.rs` `#[cfg(test)]`:
- `mcnemar_and_holm_exact_values`: assert `exact_mcnemar_two_sided(6, 0) == 0.03125`, `exact_mcnemar_two_sided(5, 0) == 0.0625`, `exact_mcnemar_two_sided(3, 3) == 1.0`; assert `holm_bonferroni(&[0.01, 0.04, 0.03])` produces `[0.03, 0.06, 0.06]` (adjusted monotonic).
- `permutation_gate_works_for_small_batteries`: 3-case custom battery with `candidate_gain = 3`, 10 random controls all scoring `0..=1` yields `p_ctrl = 1.0 / 11.0 <= 0.10` and passes when `require_mcnemar = false`; fails when 1 random control ties `candidate_gain = 3` (`p_ctrl = 2.0 / 11.0 > 0.10`).
- `rejects_stale_kv_cache_reply`: mock daemon returns `timings.cache_n = 12`; `evaluate_candidate` fails cleanly with a cache-contamination error and restores weights.
- `perturbation_stability_and_mandatory_restore`: candidate passes at `1.0x` and `0.9x` but collapses at `1.1x` -> verdict `rejected` with `stability_passed = false` and `restore(all)` verified called.

- [ ] **Step 2: Run grader tests to verify they fail**

Run: `cargo test -p brewery-controller live::grader --locked --offline`
Expected: FAIL.

- [ ] **Step 3: Implement `crates/controller/src/live/grader.rs`**

Implement deterministic matchers, exact binomial two-sided McNemar, Holm-Bonferroni step-down adjustment, permutation p-value, `0.9x`/`1.1x` net-delta stability driver, matched seeded random-control loop, registered-set worker delegation, and mandatory cleanup restore.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p brewery-controller live::grader --locked --offline`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/controller/src/live/grader.rs
git commit -m "feat(live): add deterministic statistical grader and matched random-control engine"
```

---

### Task 6: Self-Editing Agent Harness and Post-Edit Coherence Watchdog

**Files:**
- Create: `crates/controller/src/live/self_edit.rs`
- Create: `crates/controller/src/live/self_edit_prompt.md`

**Interfaces:**
- Consumes: `live::client::DaemonClient`, `live::grader::*`, `store::StoreLock`, Brewery direction store (`directions.rs` for `direction_id` + `layer` vector resolution).
- Produces:
  - `SelfEditStartRequest { goal: String, battery: BatterySpec, validation: ValidationConfig, max_steps: u64, max_edits: u64, max_session_tokens: u64, max_edit_bytes_per_op: u64, timeout_seconds: u64 }`
  - `SelfEditRun` & `SelfEditSummary` persisted in `store/live.rs`, with cancellation via `watch::Sender<()>`.
  - Session-scoped tool declarations ONLY (`live_status`, `live_tensors`, `live_read`, `live_edit`, `live_undo`, `live_restore`, `live_check_restore`, `live_ask`, `live_validate`) — strictly excluding full Brewery MCP catalog, `export`, `attach`, `launch`, `delete`, and any held-out prompt text.
  - `run_coherence_probe(...)`: 2 greedy probes (`temperature=0`, `max_tokens=32`, checking HTTP 200, `cache_n == 0`, non-empty finite text, no degenerate repetition loop, basic JSON/instruction sanity). Auto-executes `undo` + records `auto_rollback` timeline entry on failure or on 2 consecutive malformed tool-call turns.

- [ ] **Step 1: Write failing tests for self-edit loop, hypothesis enforcement, direction resolution, coherence auto-rollback, and mandatory exit restore**

In `crates/controller/src/live/self_edit.rs` `#[cfg(test)]`:
- `self_edit_rejects_edit_without_hypothesis_or_forecast`: tool call missing `hypothesis` or `forecast` is rejected before touching the daemon.
- `self_edit_tool_list_is_strictly_scoped`: asserts declared tools equal the exact 9 session-scoped live tools and never include `export`, `register_model`, or `approve`.
- `coherence_watchdog_auto_rolls_back_corrupt_edit`: mock Halogen returns degenerate repeated output on the post-edit coherence probe after a `live_edit`; harness automatically calls `undo`, logs an `auto_rollback` edit event, feeds the rollback explanation back to the restored model, and completes cleanly with `restore(all)` verified.
- `self_edit_handles_reasoning_content_and_passes_winning_candidate`: mock Halogen emits `reasoning_content` + `tool_calls` (inspect -> edit with saved `direction_id` -> `live_validate` -> finish); harness persists transcript, winning net-delta snapshot, scorecard verdict (`passed`), and restores memory to disk before ending.
- `self_edit_refuses_cached_attached_container_and_unsupported_tools`: refuses upfront if session reports `self_edit_allowed = false` (prefix cache on) or `/health` reports no tool-calling support.

- [ ] **Step 2: Run self-edit tests to verify they fail**

Run: `cargo test -p brewery-controller live::self_edit --locked --offline`
Expected: FAIL.

- [ ] **Step 3: Implement `crates/controller/src/live/self_edit.rs` and `self_edit_prompt.md`**

Implement the self-editing turn loop (talking to Halogen `/v1/chat/completions` through `DaemonClient::proxy_chat`), tool dispatcher with `direction_id` resolution, coherence probe + 2-strike tool-parse rollback, budget enforcement, cancellation, and unconditional `restore(all)` on drop/exit.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p brewery-controller live::self_edit --locked --offline`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/controller/src/live/self_edit.rs crates/controller/src/live/self_edit_prompt.md
git commit -m "feat(live): add coherence-guarded self-editing agent harness"
```

---

### Task 7: Controller HTTP Routes, OpenAPI Contract, MCP Tools, and Export Auth

**Files:**
- Create: `crates/controller/src/live/routes.rs`
- Modify: `crates/controller/src/live/mod.rs`
- Modify: `crates/controller/src/main.rs`
- Modify: `crates/controller/src/web.rs`
- Modify: `api/openapi.json`
- Regenerate: `web/src/lib/contract.gen.ts`
- Modify: `crates/controller/src/mcp/tools.rs`
- Modify: `crates/controller/src/mcp/coverage.md`
- Modify: `crates/controller/src/agent/system_prompt.md`
- Test: `crates/controller/tests/http_live.rs`

**Interfaces:**
- Consumes: `live::{client, grader, self_edit}`, `registered_evaluation::Operator::from_env("BREWERY_LIVE_EXPORT_OPERATOR_FILE")`, `mcp::Server`.
- Produces:
  - HTTP routes under `/api/live/*`:
    - `GET /api/live/containers` *(operator-only)*
    - `POST /api/live/sessions`, `GET /api/live/sessions`, `GET /api/live/sessions/{id}`, `DELETE /api/live/sessions/{id}` *(create/delete operator-only)*
    - `GET /api/live/sessions/{id}/tensors`
    - `POST /api/live/sessions/{id}/{read,edit,undo,restore,check-restore,ask,validate}`
    - `POST /api/live/sessions/{id}/export` *(operator-only + optional `BREWERY_LIVE_EXPORT_OPERATOR_FILE` bearer auth)*
    - `POST /api/live/sessions/{id}/self-edit`, `GET /api/live/self-edit/{run_id}`, `POST /api/live/self-edit/{run_id}/cancel` *(operator-only)*
  - External `/mcp` tools: `live_status`, `live_tensors`, `live_read`, `live_edit`, `live_undo`, `live_restore`, `live_check_restore`, `live_ask`, `live_validate` (documented in `mcp/coverage.md` and `agent/system_prompt.md`; create/delete/self-edit/export explicitly excluded).

- [ ] **Step 1: Write failing integration tests in `crates/controller/tests/http_live.rs`**

Test end-to-end against a test Axum controller wired to an in-process mock `brewery-live-daemon`:
- Attach session -> list tensors -> read -> edit -> ask -> check-restore -> undo -> restore -> delete session.
- Start self-edit run -> poll to completion -> verify scorecard and mandatory restore -> export winning diff (verifying `401`/`403` when `BREWERY_LIVE_EXPORT_OPERATOR_FILE` is set and bearer token is missing/wrong, `200` when valid).
- Verify `/mcp` lists the 9 scoped `live_*` tools and does NOT list `export`, `attach`/`launch`, `delete`, or `self_edit`.
- Verify `system_prompt_uses_catalog_tools_and_reserves_approval_for_operator` passes.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p brewery-controller --test http_live --locked --offline`
Expected: FAIL.

- [ ] **Step 3: Implement `routes.rs`, wire `main.rs`/`web.rs`, update `api/openapi.json`, MCP, `system_prompt.md`, and regenerate web types**

Add all routes and handlers, update `api/openapi.json`, register the 9 scoped MCP tools in `crates/controller/src/mcp/tools.rs` and `coverage.md`, document them in `crates/controller/src/agent/system_prompt.md`, and run `npm --prefix web run contract`.

- [ ] **Step 4: Run controller tests and OpenAPI/contract checks**

Run: `cargo test -p brewery-controller --locked --offline && npm --prefix web run contract -- --check`
Expected: PASS (including `http_live`, `system_prompt_uses_catalog_tools_and_reserves_approval_for_operator`, and OpenAPI schema checks).

- [ ] **Step 5: Commit**

```bash
git add crates/controller api/openapi.json web/src/lib/contract.gen.ts
git commit -m "feat(controller): add /api/live HTTP routes, OpenAPI contract, and scoped MCP tools"
```

---

### Task 8: Stage 1 Web UI — Live Self-Edit View and Playwright Flow Tests

**Files:**
- Create: `web/src/lib/live-weights.ts`
- Create: `web/src/lib/live-weights.test.ts`
- Create: `web/src/views/LiveWeights.svelte`
- Modify: `web/src/lib/api.ts`
- Modify: `web/src/lib/route.svelte.ts`
- Modify: `web/src/App.svelte`
- Modify: `web/tests/flows/mock/scenarios.mjs`
- Create: `web/tests/flows/live-weights.spec.mjs`

**Interfaces:**
- Consumes: generated types in `web/src/lib/contract.gen.ts`, `Poller`, `feed.ts`, `WorkflowGate`, `HostSelect`, `Submit`, `Confirm`, `Badge`, `app.css` tokens (`DESIGN.md`).
- Produces:
  - `#/live` view (`LiveWeights.svelte`) with:
    1. **Session Panel:** Attach to running Halogen container OR Launch isolated Halogen container (`.hgn` or Loom package), status badge (engine binary, format, cache mode, mapped/editable counts, modified count, lease TTL), **Check restore**, **Restore all** (`Confirm.svelte`), **Detach / Stop** (`Confirm.svelte`).
    2. **Self-Edit Runner:** Goal input, segmented switcher between Custom Battery (`target_cases`, `neighbor_cases`, optional sealed `held_out_cases`) and Registered Evaluation Set (`goal_direction`, `max_negative_regression`), budgets (`max_steps`, `max_edits`, `random_controls`), start/cancel (`Confirm.svelte`), clear blocker when attached container has `HALOGEN_PROMPT_CACHE != 0`.
    3. **Live Run View:** Ordered Edit Timeline (hypothesis, forecast, target, quant delta, spill check, coherence check, `auto_rollback` badges), Grader & Random-Control Scorecard (baseline vs. candidate vs. random controls, `0.9x`/`1.1x` net-delta stability, permutation + McNemar/Holm p-values, held-out verdict), Agent Transcript, and Operator Export (`Confirm.svelte`, writing to a new path).
    4. **Quick Tensor Read & Ask Disclosure:** Filter mapped tensors, inspect slice/stats, run greedy before/after prompt test.
    5. Prominent `not release-qualified` notice on sessions, verdicts, and exports.

- [ ] **Step 1: Write failing Vitest unit tests (`web/src/lib/live-weights.test.ts`) and Playwright flow tests (`web/tests/flows/live-weights.spec.mjs`)**

- Unit tests: battery form validation, blocker generation when attached container has prefix caching enabled, formatting of quant error / p-values / rollback badges.
- Playwright flow tests (1280 and 390 px, dark and light themes + WCAG A/AA axe scan):
  - Open `#/live`, attach to mock running Halogen container, verify cache-on banner blocks self-edit submission.
  - Launch isolated Loom session, start a self-edit run, watch timeline (including an `auto_rollback` entry), inspect passed scorecard, and confirm non-destructive export via `Confirm.svelte` (verifying `POST /api/live/sessions/{id}/export` payload).
  - Verify `Restore all` and `Detach / Stop` require inline `Confirm.svelte`.

- [ ] **Step 2: Run web tests to verify they fail**

Run: `npm --prefix web test -- live-weights && npm --prefix web run test:flows -- live-weights.spec.mjs`
Expected: FAIL.

- [ ] **Step 3: Implement `web/src/lib/live-weights.ts`, `api.ts` methods, routing, `LiveWeights.svelte`, and mock scenarios**

Implement the helpers, route registration (`live` in `VIEWS` and `VIEW_LOADERS`), `LiveWeights.svelte` adhering strictly to `DESIGN.md`, and synthetic mock scenarios in `web/tests/flows/mock/scenarios.mjs`.

- [ ] **Step 4: Run web typecheck, unit tests, and Playwright flow + a11y tests**

Run: `npm --prefix web run check && npm --prefix web test && npm --prefix web run test:flows -- live-weights.spec.mjs`
Expected: PASS (0 TypeScript errors, 0 axe violations across all projects).

- [ ] **Step 5: Commit**

```bash
git add web/src web/tests
git commit -m "feat(web): add Live Self-Edit view and Playwright flow tests"
```

---

### Task 9: Packaging, Docs, Full `./check`, and GPU Hardware Smoke Verification

**Files:**
- Modify: `deploy/package.py`
- Modify: `coverage-policy.json` (add `rust/live-daemon` floor based on measured coverage; never lower any existing floor)
- Modify: `OPERATOR.md`
- Modify: `DESIGN.md`
- Modify: `CHANGELOG.md`

**Interfaces:**
- Consumes: all prior tasks (`tools/live_probe.py`, `crates/live-daemon`, `crates/worker`, `crates/controller`, `web/`).
- Produces: release package containing `bin/brewery-live-daemon` + `deploy/live-daemon/`, complete operator & design documentation, passing `./check`, and live GPU verification notes.

- [ ] **Step 1: Update `deploy/package.py`, `OPERATOR.md`, `DESIGN.md`, `CHANGELOG.md`, and `coverage-policy.json`**

Add `brewery-live-daemon` binary and `deploy/live-daemon/` unit assets to `deploy/package.py`; document setup, privilege model, attach vs. isolated modes, prefix-cache rule, and troubleshooting in `OPERATOR.md`; add `#/live` to `DESIGN.md`; add `Unreleased` entry to `CHANGELOG.md` (explicitly stating `not release-qualified` and zero private paths/IPs).

- [ ] **Step 2: Format and run full repository check**

Run: `cargo fmt --all && ./check`
Expected: PASS across clippy, Rust tests, coverage floors, web checks/tests/Playwright flows, Python tests, gitleaks, cargo-deny, and package test.

- [ ] **Step 3: Commit packaging and documentation**

```bash
git add deploy/package.py coverage-policy.json OPERATOR.md DESIGN.md CHANGELOG.md
git commit -m "docs(live): package live-daemon and document Halogen live self-editing"
```

- [ ] **Step 4: Live GPU smoke verification and local workbench delivery**

Under an exclusive `resource-queue` GPU hold on the GPU host (stopping and restoring any production Halogen container cleanly in `trap cleanup EXIT` per host runbook):
1. Verify `brewery-live-daemon` + `tools/live_probe.py` against a real isolated **Loom package** (`flash_serve-loom`, `HALOGEN_PROMPT_CACHE=0`): confirm `/proc/<pid>/maps` tensor discovery count, 4 KB-sliced read/write + spill guard pass, `undo`, `restore(all)`, `check_restore` (`weights_clean == true`), and one end-to-end self-edit + random-control validation cycle.
2. Verify against a real isolated **native `.hgn` v2** checkpoint (`flash_serve`, `HALOGEN_PROMPT_CACHE=0`): confirm HGN v2 tensor discovery, `Q8G64`/`BF16` edit + spill check + restore parity.
3. Fix any real-hardware VMA or container-mount edge cases discovered, re-run `./check`, and deploy verified changes to the local Model Brewery workbench per `AGENTS.md` (preserving active jobs, models, and worker settings, and verifying `#/live` live on the running service).
