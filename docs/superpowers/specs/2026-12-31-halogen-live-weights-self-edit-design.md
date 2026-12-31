# Halogen Live-Weights and Self-Editing Design

**Date:** 2026-12-31  
**Status:** Approved  
**Qualification notice:** Live-weight edits, self-editing runs, grader verdicts, and exported copies are **not release-qualified**. Do not present them as release-qualified in code, UI, API output, or reports.

## 1. Intent and Why

Model Brewery currently edits weights offline by producing private scratch revisions on disk (`tools/weight_edit.py`, `Edits`, `Weights`), which requires converting or reloading a checkpoint to test each idea. Inspired by the workflow of `Aero-by-AI/live-weights`, we want to attach Model Brewery directly to **already-loaded models running in `halogen-flash-server`** — covering **both native `.hgn` v2 checkpoints (`flash_serve`, `flash_serve-dense27`, `flash_serve-qwen4a3`) and Loom packages (`flash_serve-loom` with `model.json` and `parameter/*.safetensors`)** — so weights can be read, patched, tested, and restored in GPU/process memory with zero reload.

The primary goal driving Stage 1 is **letting the running model edit itself**:
- The running Halogen model acts as the agent (via its OpenAI-compatible `/v1/chat/completions` API).
- It inspects its own mapped tensors, states a hypothesis and forecast, applies bounded reversible in-memory edits, runs deterministic before/after checks and matched random controls, and lets plain code — never the model — grade the outcome.
- If an edit breaks coherence or tool calling, the harness automatically rolls it back. When a session ends, cancels, or drops, all weights are restored verbatim from disk.
- Original checkpoint files on disk are never modified; keeping a winning edit requires an explicit operator-only export to a new copy.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals (Stage 1)
1. **Dual attachment modes (owner decision):**
   - **Attach mode:** attach to an already-running Halogen Docker container on a configured GPU worker.
   - **Isolated mode:** launch a dedicated, network-isolated Halogen container under `resource-queue` (following `crates/halogen-proof` patterns) and tear it down cleanly on exit.
2. **Dual Halogen checkpoint formats (owner decision):**
   - Native **HGN v2** (`.hgn` header and tensor table, matching `tools/weight_hgn.py`).
   - **Loom packages** (`model.json` directory with `parameter/*.safetensors` shards).
3. **Safe, verified `/proc/<pid>/mem` engine:**
   - Deterministic byte-fingerprint tensor discovery (start, middle, end) against `/proc/<pid>/maps`; repacked or opaque tensors are marked read-only and never guessed.
   - Strict **4 KB page-boundary slicing** and single-writer serialization across the GPU to prevent the Linux `amdgpu` SDMA cross-block spill bug (`amdgpu_ttm_access_memory_sdma`).
   - Post-write neighbor-boundary fingerprint check across all mapped tensors; any unexpected neighbor mutation triggers immediate restore and aborts the session.
   - Supported Stage 1 codecs: `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, and native HGN `Q8G64`, reporting exact requested vs. stored values.
   - In-memory undo stack, full restore from disk, restore verification (`check_restore`), and a local **dead-man's-switch watchdog** on the GPU host that restores all weights if the controller disconnects or crashes.
4. **Autonomous self-editing loop with code-only grading:**
   - Drives the running Halogen model via Model Brewery's controller (`crates/controller`) using a dedicated self-editing harness.
   - Requires an explicit `hypothesis` and `forecast` on every write, enforces step/token/edit/byte/wall-clock budgets, and runs an automatic post-edit coherence/tool-call probe with auto-undo on failure.
   - Deterministic grader runs paired before/after task batteries (inline target/neighbor/sealed-held-out cases or Brewery's registered evaluation sets with `tune` / `final_gate` separation), perturbation stability checks (`0.9x` and `1.1x` net delta), and matched random-control perturbations (same layers/tensors/norm, deterministic seeded random directions, exact permutation + paired McNemar/Holm stats).
   - Operator-only export writes a winning diff to a new checkpoint copy (recomputing HGN v2 `xor32` per-tensor checksums or writing edited SafeTensors shards into a new Loom package directory).
5. **First-class Brewery integration:**
   - OpenAPI contract (`api/openapi.json`) + generated TypeScript types (`npm --prefix web run contract`), MCP tools (`crates/controller/src/mcp`), operational worker settings visibility in `Settings`, and a focused **Live** Svelte view (`web/src/views/LiveWeights.svelte`) following `DESIGN.md`.
   - Full unit/integration/Playwright test coverage running without GPU, Docker, or private host paths (`./check`).

### Non-Goals (Stage 1)
- Interactive cell-by-cell visual heatmap live weight editor UI (deferred to **Stage 2**, reusing the exact same daemon and `/api/live/*` API).
- Engine-patched mid-pass breakpoints (`gufo-debugger` style), `gdb`/`layer-spy` activation capture, or partial layer residency (`halogen-flash-server` is a prebuilt binary container).
- In-memory editing of repacked GGUFs inside Halogen, `weights.loom` startup-repacked tensors, or rotated trellis weights (`HT3`, `HT4`, `I4R` — marked read-only in Stage 1).
- Automatically stopping or restarting existing production Halogen containers when launching isolated mode (owner decision).
- Editing on-disk checkpoint files in place.

### Anti-Goals
- **Silent VRAM corruption:** any unaligned `/proc/<pid>/mem` write crossing a 4 KB boundary or concurrent unserialized GPU memory access on `amdgpu`.
- **Stale KV cache poisoning:** grading an edited model against cached pre-edit KV states.
- **Dirty live state after failure:** leaving mutated weights in a running container after crash, cancel, network drop, or broken model output.
- **Self-grading or unapproved persistence:** letting the model judge its own pass/fail verdict or export/overwrite disk files.
- **Host-wide root escalation:** requiring host `sudo` or a host-root controller when Docker PID-namespace scoping works under the worker's existing `docker` group.
- **Public repo hygiene leaks:** committing hostnames, IP addresses, home paths, emails, or tokens, or copying AGPL-3.0 code into this Apache-2.0 repository.

## 3. Approaches Considered

### Approach 1: Per-RPC Worker Helper + Controller Orchestration
Invoke a privileged `brewery-live-weights` command through Model Brewery's existing stateless SSH worker RPC for each read, write, and restore, while the controller manages state and the self-editing loop.
- **Tradeoffs:** Fits the existing SSH RPC model with no extra daemon, but adds process/SSH overhead and `/proc` re-mapping on every edit and random-control trial, and provides no host-local watchdog to guarantee restore if the controller drops mid-edit.

### Approach 2: Persistent Live-Weights Host Daemon + Full Visual & Self-Edit UI at Once
Run a persistent host-side daemon (`brewery-live-daemon`) on the GPU worker that owns container attachment/launch, `/proc/<pid>/mem` patching, undo stack, and a dead-man's-switch restore watchdog; integrate both the full interactive visual live editor and the self-editing harness in one milestone.
- **Tradeoffs:** Fast (sub-millisecond edits/restores) and safe (local watchdog guarantees restore on disconnect), but couples the self-editing milestone to rebuilding a large visual live editor UI before validating the live Halogen loop end to end.

### Approach 3: Persistent Host Daemon + Stage 1 Self-Edit Core, Stage 2 Visual Live Editor *(Selected by owner)*
Use Approach 2's host daemon and controller architecture, delivered in two stages:
- **Stage 1:** Full host daemon + probe sidecar, Halogen `.hgn` and Loom support (attach + isolated modes), safe 4 KB-sliced memory engine, API/MCP/settings, self-editing harness with coherence watchdog and deterministic random-control grader, and a focused **Live** Svelte view (session control, self-edit runner, edit timeline, scorecard, transcript, quick read/ask drawer, operator export).
- **Stage 2:** Layer the manual cell/row/block visual heatmap live editor onto the same daemon and `/api/live/*` API, reusing `HeatGrid.svelte` and `Weights.svelte` patterns.
- **Why selected:** Gives sub-millisecond edit/restore turnaround for multi-step self-edit sweeps and random controls, guarantees restore via a host-local watchdog even if the controller crashes, avoids host-root privilege escalation via Docker PID-namespace sidecars, and delivers working self-editing first.

## 4. Constraints and Licensing

- **Clean-room Apache-2.0:** `Aero-by-AI/live-weights` is licensed under AGPL-3.0; Model Brewery is Apache-2.0. All code in this feature is written clean-room from first principles (reusing only Model Brewery's own existing code such as `tools/weight_hgn.py`, `tools/weight_q8g64.py`, `tools/weight_ggml_codes.py`, `crates/halogen-proof`, and `crates/controller/src/agent`).
- **Release coupling:** Controller, dispatcher, worker, engine, and live daemon are versioned and released together (`Cargo.toml` workspace version).
- **API contract:** Every route is declared in `api/openapi.json` and web types are regenerated via `npm --prefix web run contract`.
- **Operational settings:** Every worker/daemon setting is either editable in the web `Settings` view or listed there read-only with its reason (`AGENTS.md`).
- **Public repository hygiene:** No private hostnames, IP addresses, home directories, emails, or secrets in code, tests, docs, or fixtures.

## 5. System Architecture

```
Web UI (LiveWeights.svelte) / External MCP Client
                     |
                     v
   Model Brewery Controller (crates/controller)
   - /api/live/* routes + SSE feed + MCP tools (session/export operator-only)
   - SQLite tables: live_sessions, live_edits, live_self_edit_runs
   - Self-Edit Harness (model-as-agent via daemon Halogen HTTP proxy)
   - Coherence Watchdog + Statistical Grader (permutation + McNemar/Holm)
                     |
        Local Unix socket OR controller-supervised SSH Unix-socket tunnel
        (bearer token + workspace-version handshake)
                     |
                     v
   brewery-live-daemon (operator-managed user service in `docker` group)
   - Container discovery (attach) & isolated launch (via `resource-queue`)
   - Exclusive GPU lock + Dead-man's-switch lease watchdog
   - Halogen HTTP proxy (ALL /v1/chat/completions, /health, /slots, /v1/models)
   - Local runner for worker-side registered evaluation sets (final_gate sealed)
   - Non-destructive checkpoint exporter (new copy only)
                     |
        stdio JSON-lines pipe
                     |
                     v
   brewery-live-probe (inside target PID namespace with CAP_SYS_PTRACE)
   - Attach mode: ephemeral sidecar `--pid=container:<target> --cap-add=SYS_PTRACE --network=none`
   - Isolated mode: `docker exec -i` into Brewery-launched `--network=none` container
   - In-container loopback HTTP relay (for isolated `--network=none` mode)
   - Checkpoint header parser (HGN v2 + Loom model.json / parameter/*.safetensors)
   - `/proc/<engine_pid>/maps` fingerprint matcher + 4 KB-sliced `/proc/<engine_pid>/mem` R/W
   - Single-writer lock, neighbor-boundary spill guard, undo stack, disk restore
```

### 5.1 Transport, Deployment, and Release Coupling *(design call)*

- **`brewery-live-daemon` lifecycle:** Installed and run on the GPU host as an operator-managed user systemd service (unit template shipped in `deploy/live-daemon/`, matching `deploy/lan/`), running under the regular worker account (member of the `docker` group; no host `root` or `sudo`).
- **Socket and credential ownership:** `brewery-live-daemon` listens only on a private mode-`0600` Unix domain socket on the worker host (e.g., `~/.local/state/model-brewery/live-daemon.sock`) and creates/reads a mode-`0600` bearer token file beside it on that host.
- **Controller transport:**
  - For a local live-enabled host, the controller connects directly to the local Unix socket using the local token file.
  - For a remote SSH worker (configured via existing SSH alias in `~/.ssh/config` / `infra_hosts`, strict host-key checking), the controller spawns and supervises a dedicated `ssh -NT -o ExitOnForwardFailure=yes -L <controller-private-sock>:<remote-unix-sock> <ssh-alias>` forward, authenticates using the operator-configured per-host token reference, and performs a **protocol + Cargo workspace version handshake** on connect. A version mismatch is refused with a clear upgrade diagnostic to satisfy the release-coupling rule.

### 5.2 Privilege, Attachment, Cache, and Conflict Policies

Linux hosts commonly enforce `kernel.yama.ptrace_scope = 1`, and existing Halogen containers typically run without `CAP_SYS_PTRACE`.

1. **Attach mode (already-running Halogen container):**
   - `brewery-live-daemon` inspects the target container via `docker inspect` to read its image, engine process, env vars (`HALOGEN_PROMPT_CACHE`, `HALOGEN_CACHE_DIR`, `HALOGEN_API_PORT`), published/bridge endpoint, and host checkpoint bind mount(s).
   - It launches a tightly scoped sidecar container from a pinned local image (`--rm --init --network=none --read-only --pids-limit=64 --pid=container:<target> --cap-drop=ALL --cap-add=SYS_PTRACE --security-opt=seccomp=unconfined`) with the target's checkpoint host path mounted **read-only**, running `brewery-live-probe` over stdio.
   - `CAP_SYS_PTRACE` is confined strictly to the target container's PID namespace; the sidecar has no network access and no writable mounts.
   - **Prefix cache policy (owner decision — Option A):** Halogen has no runtime cache-flush or per-request cache-bypass API. Attach mode inspects `HALOGEN_PROMPT_CACHE` and `HALOGEN_CACHE_DIR`:
     - Attaching for inspection, tensor reads, and single-shot prompts is allowed even when prefix caching is on, and every graded reply checks `timings.cache_n == 0` (rejecting any reply where `cache_n > 0`).
     - **Self-edit runs and validation are blocked** on attached containers unless `HALOGEN_PROMPT_CACHE=0` and `HALOGEN_CACHE_DIR` is empty/unset (guiding the operator to launch isolated mode or restart the container with caching disabled).
   - **GPU & traffic safety *(design call)*:** While a write or validation window is open in attach mode, `brewery-live-daemon` acquires the host's `resource-queue` exclusive `gpu` lock (preventing concurrent GPU jobs from hitting the `amdgpu` shared SDMA buffer), verifies `(pid, start_ticks)` before every write, and checks Halogen's `GET /slots` (`is_processing`) to confirm no external request is currently executing (waiting up to `live_drain_timeout_secs`, refusing the write if busy).
2. **Isolated mode (Brewery-managed Halogen container):**
   - **Conflict policy (owner decision — Option A):** `brewery-live-daemon` acquires an exclusive GPU reservation through the configured `resource-queue` binary and performs the same free-RAM headroom check as `crates/halogen-proof`. If the GPU is busy or memory headroom is insufficient (e.g., because another Halogen container is already running), isolated mode **strictly refuses** — it never stops or restarts another container.
   - **Network & HTTP routing *(design call)*:** Isolated containers always launch with `--network=none` (zero outbound network risk, matching `crates/halogen-proof`), pinned `BREWERY_HALOGEN_IMAGE_ID` (`sha256:...`), `--pull=never`, `--init`, `--ipc=private`, `--restart=no`, `--oom-score-adj=500`, `--pids-limit=512`, `--device=/dev/kfd --device=/dev/dri --group-add=video`, `--cap-drop=ALL --cap-add=SYS_PTRACE`, `--security-opt=seccomp=unconfined`, read-only checkpoint mount, and `HALOGEN_PROMPT_CACHE=0`, `HALOGEN_CACHE_DIR=`, `HALOGEN_DOWNLOAD=`, `HF_HUB_OFFLINE=1`.
   - **Format-specific isolated launch contract *(design call)*:**
     - **HGN v2:** mounts checkpoint file at `/brewery-checkpoint.hgn:ro` (plus optional lookup/vision/tokenizer binds, matching `crates/halogen-proof/src/runtime.rs`), `HALOGEN_CHECKPOINT=/brewery-checkpoint.hgn`, `HALOGEN_KV_SLOTS=1`, `HALOGEN_CTX=4096`, `HALOGEN_API_PORT=28731`, `HALOGEN_BIND=127.0.0.1`.
     - **Loom package:** mounts package directory at `/model:ro`, sets `HALOGEN_CHECKPOINT=/model`, `HALOGEN_LOOM_PRESET=<preset|chat>`, `HALOGEN_LOOM_MODE=native`, `HALOGEN_KV_SLOTS=2` (required by Halogen's `native` Loom mode), `HALOGEN_API_PORT=28731`, `HALOGEN_BIND=127.0.0.1`.
   - **Unified Halogen HTTP proxy *(design call)*:** ALL Halogen HTTP calls — including the self-edit agent's `/v1/chat/completions`, `live_ask`, `/health`, `/slots`, and `/v1/models` — route through `brewery-live-daemon`'s local HTTP proxy. In attach mode, the daemon calls the container's published loopback/container address; in isolated `--network=none` mode, `brewery-live-probe` (running via `docker exec -i` inside the container) relays HTTP requests directly to `127.0.0.1:28731` inside the container network namespace.
   - On detach, cancel, timeout, or daemon exit, `brewery-live-daemon` force-removes the isolated container (`docker rm -f`), clears any temporary directories, and releases the `resource-queue` hold.
3. **Engine discovery inside the container PID namespace:**
   - Recognizes `/usr/local/bin/flash_serve`, `flash_serve-dense27`, `flash_serve-qwen4a3`, and `flash_serve-loom`, records `(pid, start_ticks, exe, cmdline)`, and re-checks `(pid, start_ticks)` before every write so a restarted engine never receives stale-address writes.

### 5.3 Checkpoint Parsing and Tensor Discovery

- **Native HGN v2 (`.hgn`):**
  - Parses the `HGN1` v2 header and entry table (matching `tools/weight_hgn.py`).
  - Editable dtypes in Stage 1: `F32`, `F16`, `BF16`, `Q8G64` (weight tensors only; rotation companions `.suh`/`.svh`/`.su` and non-weight metadata stay read-only).
  - Read-only in Stage 1: `HT4`, `HT3`, `I4R`, `Q4CP`, `Q6G64`, `FP8G128`, `I64` (reported in inventory with clear reason).
- **Loom packages (`model.json` directory):**
  - Reads `model.json` and enumerates `parameter/*.safetensors` shards (resolving symlinks only within approved worker source roots, rejecting path traversal).
  - Parses SafeTensors headers (dtype, shape, byte offsets).
  - Editable dtypes in Stage 1: `F32`, `F16`, `BF16` directly; `U8` tensors only when their name/shape matches a verified `Q4_0` (`block_size=18`, `elements=32`) or `Q8_0` (`block_size=34`, `elements=32`) packed layout (validated against exact byte length). Unrecognized `U8` blobs (e.g., custom trellis packs) and tensors transformed in place by `weights.loom` `@prepare_weight` fail byte-fingerprint matching and are listed as read-only with reason `"repacked or unmapped in memory"`.
- **Byte-fingerprint matching against `/proc/<pid>/maps`:**
  - Scans readable+writable VMAs (GPU BOs mapped via `/dev/dri/*` or `/dev/kfd`, plus anonymous writable mappings). Shared read-only file mappings (`r--s` / `r--p`) are excluded from writing so backing files are never mutated through page cache.
  - For each tensor of size `L`, reads 3 reference slices from disk (start `0`, middle `L/2`, end `L - slice_len`, 64 bytes each; full bytes if `L <= 192`).
  - Accepts a memory address `A` only when all three slices match disk bytes verbatim, the full span `[A, A + L)` lies within mapped writable VMA(s), and the match is unique (all-zero or duplicate-fingerprint tensors are refused as ambiguous).
  - Records a **boundary guard table** of `(start_64B, end_64B)` hashes for EVERY mapped tensor.

### 5.4 `amdgpu`-Safe Memory Access, Codecs, Undo, and Watchdog

- **4 KB page-boundary slicing:** Every `/proc/<pid>/mem` read and write is split strictly at 4,096-byte virtual address boundaries (`chunk_end = min(end, (addr & ~0xFFF) + 0x1000)`). No single write syscall exceeds 4,096 bytes.
- **Single-writer GPU serialization:** All `/proc/<pid>/mem` accesses inside `brewery-live-probe` hold an exclusive mutex, and `brewery-live-daemon` allows at most one active live-edit session per GPU host.
- **Post-write integrity check (spill guard):** After every edit batch, `brewery-live-probe` reads the first 64 B and last 64 B of every *other* mapped tensor (4 KB-aligned reads) and verifies them against the baseline boundary guard table. Any unexpected mismatch immediately triggers full restore from disk, marks the session `failed (spill_detected)`, and refuses further writes.
- **Quantized codec write semantics *(design call)*:**
  - **Bulk operations** (`scale`, `add_constant`, `set_constant`, `add_vector`, `project_out`, `noise`) on `Q4_0`, `Q8_0`, and `Q8G64` **re-quantize affected blocks** (dequantize block -> apply float op -> recompute scale/bias and quantized codes), accounting full modified block bytes in the undo stack and session byte cap.
  - **Scalar operations** (`set_scalar`, `add_scalar`) default to **fixed-scale single-code edits** (matching `tools/weight_q8g64.py` and `tools/weight_ggml_codes.py`, leaving sibling weights in the block untouched and rejecting out-of-range values), with an explicit `requantize_block: true` opt-in when out-of-range scalar values are requested.
  - Every edit enforces per-op and cumulative byte caps, checks finiteness (rejecting `NaN`/`Inf`), and reports `requested_norm`, `stored_norm`, and `max_quant_error`.
- **Direction / vector inputs for `project_out` and `add_vector` *(design call)*:**
  - Supports three vector sources so a self-editing model never has to emit thousands of raw floats in its context window:
    1. **Saved Brewery direction reference:** `{ "direction_id": "<id>", "layer": <n> }` — resolved by the controller from Brewery's direction store, dimension-validated against the target tensor, and streamed over the daemon socket to the probe.
    2. **Probe-local derived direction:** `{ "derived": "top_svd" }` (leading singular vector of the target tensor/slice via power iteration) or `{ "derived": "row_unit", "row": <r> }` (normalized row vector of the target tensor).
    3. **Inline float array:** `{ "values": [...] }` capped at 16,384 finite floats (for direct API/script use or small tensors).
- **Undo, Restore, and Dead-Man's-Switch Watchdog:**
  - Each edit pushes `(edit_id, [(addr, before_bytes)])` onto the probe's in-memory undo stack.
  - `undo` reverts the top edit using exact saved bytes; `restore(tensor | all)` copies exact original bytes from the read-only disk checkpoint via 4 KB-sliced writes and verifies byte equality; `check_restore` returns `{ weights_clean, modified_tensors, unexpected_changes }`.
  - Every session carries a lease (`live_lease_ttl_secs`, default 60 s, renewed by controller heartbeat every 15 s). If the lease expires, the controller connection drops, or `brewery-live-daemon` receives `SIGTERM`/`SIGINT`, it immediately runs `restore(all)` (attach mode) or kills the isolated container (isolated mode) before releasing locks.

### 5.5 Self-Editing Agent Harness and Deterministic Grader

Located in `crates/controller/src/live/`:

1. **Model-as-Agent Loop:**
   - Reuses Model Brewery's OpenAI-compatible tool-calling loop (`crates/controller/src/agent/hosted.rs`), pointed at `brewery-live-daemon`'s Halogen HTTP proxy (`/v1/chat/completions`, which both `.hgn` `serve_api.py` and `flash_serve-loom` in `native` mode support natively with `tools`, `tool_calls`, and `reasoning_content`).
   - Records `reasoning_content` in session transcripts without interfering with `tool_calls` parsing. If `/health` or `/v1/models` indicates the loaded package does not support tool calling, the run is refused upfront with a clear blocker.
   - **Strict tool isolation *(design call)*:** During a self-edit run, the running Halogen model receives **only session-scoped live tools** (`live_status`, `live_tensors`, `live_read`, `live_edit`, `live_undo`, `live_restore`, `live_check_restore`, `live_ask`, `live_validate`), never the full Brewery MCP catalog and never `export`, `attach`, `launch`, or `delete`.
   - Uses a clean-room **Self-Edit System Prompt** (inspect baseline and tensor inventory first; require `hypothesis` + `forecast` before every write; prefer minimal localized edits; validate through code grader with random controls; report failure honestly; never claim release qualification).
   - Enforces hard budgets per run: `max_steps` (default 24), `max_edits` (default 12), `max_session_tokens`, `max_edit_bytes_per_op`, `timeout_seconds`.
2. **Post-Edit Coherence Watchdog:**
   - Immediately after any `live_edit` in a self-edit run (before returning control to the mutated model), the controller runs a fast 2-prompt greedy coherence probe (`temperature=0`, `max_tokens=32`, verifying HTTP 200, `timings.cache_n == 0`, finite non-empty output, absence of degenerate token loops, and basic instruction/JSON response sanity).
   - If the probe fails — or if the mutated model's next agent turn fails HTTP/timeout/tool-call parsing twice in a row — the harness **automatically invokes `undo`**, verifies neighbor integrity, logs an `auto_rollback` timeline event, and returns the rollback error to the restored model.
3. **Deterministic Grader and Statistical Gate *(design call)*:**
   - **Task battery inputs:**
     - **Custom battery:** `target_cases`, `neighbor_cases` (preservation), and optional `held_out_cases` (sealed in controller storage; never exposed to the model's context). Each case scores deterministically at `temperature=0` with fixed seed (`contains_any`, `contains_all`, `forbid_any`, `regex`, or exact match) and requires `timings.cache_n == 0`.
     - **Registered evaluation sets (`registered_evaluation.rs`):** Because materialized `tune` and sealed `final_gate` prompt rows live only in `BREWERY_REGISTERED_EVALUATION_CACHE` on the worker, **`brewery-live-daemon` executes registered-set prompts locally on the worker** against the Halogen proxy and returns only aggregate marker counts/rates and per-item binary pass/fail vectors to the controller (keeping `final_gate` prompts strictly off the controller and out of agent context). The run specifies `goal_direction: "decrease_positive" | "increase_positive"` and `max_negative_regression` (default `0.0`).
   - **Validation protocol (`live_validate`):**
     1. Baseline measurement (captured once while weights are clean, cached with prompt/seed hash).
     2. Candidate evaluation on `target_cases`, `neighbor_cases`, and sealed `held_out_cases` (or `tune` + `final_gate` for registered sets).
     3. **Perturbation stability (`0.9x` / `1.1x`):** defined over the **net delta** $\Delta W = W_{\text{cand}} - W_{\text{orig}}$ (applied from original disk weights as $W_{\text{orig}} + s \cdot \Delta W$ and re-quantized into the tensor's native format), so multi-edit candidates have an unambiguous scaling. Default pass rule: at both `0.9x` and `1.1x`, target net gain remains at least `ceil(0.8 * candidate_gain)` and neighbor regressions stay within tolerance.
     4. **Matched random controls:** restores weights, then runs $K$ (default `10`, configurable `3..=20`) seeded random-direction/random-row edits matched to the candidate's exact target tensors, layer count, and L2 norm, grading each identically.
     5. **Statistical verdict (pure Rust code):**
        - **Primary random-control gate (works for any battery size):** empirical permutation p-value $p_{\text{ctrl}} = \frac{1 + \#\{k : S_k \ge S_{\text{cand}}\}}{K + 1} \le \alpha_{\text{ctrl}}$ (default $\alpha_{\text{ctrl}} = 0.10$ with $K = 10$, passing when the candidate strictly beats all 10 controls: $p = 1/11 \approx 0.091$), alongside target improvement $> 0$, neighbor regression within tolerance, perturbation stability pass, and held-out pass.
        - **Paired exact McNemar + Holm-Bonferroni gate:** computed and reported on every run across candidate validations within the run; enforced when `require_mcnemar: true` (default `true` for registered evaluation sets with large $N$, default `false` / reporting-only for small custom batteries where fewer than 6 discordant pairs cannot mathematically reach $p < 0.05$).
     6. **Snapshot & Mandatory Restore:** saves the candidate net-delta specification and full scorecard as an immutable run artifact, then restores all weights in memory back to disk before closing the run.

### 5.6 Operator-Only Non-Destructive Export & Authorization *(design call)*

- `POST /api/live/sessions/{id}/export` (and exporting a saved winning edit from a completed self-edit run) is **operator-only**: excluded from `/mcp` and the self-edit agent, gated by `Confirm.svelte` in the web UI, and supports an optional `BREWERY_LIVE_EXPORT_OPERATOR_FILE` bearer token (reusing `registered_evaluation::Operator::from_env`, matching `BREWERY_HF_OPERATOR_FILE` in `SECURITY.md`).
- Always writes to a **new** path inside an approved worker output directory (never overwrites original checkpoint files):
  - **HGN v2 export:** copies the source `.hgn`, patches edited tensor byte ranges, recomputes per-tensor `xor32` checksums (`tools/weight_hgn.py::repair`), and verifies the written file.
  - **Loom package export:** creates a new package directory, hardlinks or copies unmodified files and unmodified `parameter/*.safetensors` shards, writes patched copies of only the modified `.safetensors` shards, and records a Brewery provenance receipt (`not release-qualified`).
- Optionally registers the exported checkpoint as a new Library entry.

### 5.7 Controller API, MCP, Settings, and Web UI

- **API routes (added to `api/openapi.json`):**
  - `GET /api/live/containers` *(operator-only)*
  - `POST /api/live/sessions`, `GET /api/live/sessions`, `GET /api/live/sessions/{id}`, `DELETE /api/live/sessions/{id}` *(create/delete operator-only)*
  - `GET /api/live/sessions/{id}/tensors`
  - `POST /api/live/sessions/{id}/read`
  - `POST /api/live/sessions/{id}/edit`
  - `POST /api/live/sessions/{id}/undo`
  - `POST /api/live/sessions/{id}/restore`
  - `POST /api/live/sessions/{id}/check-restore`
  - `POST /api/live/sessions/{id}/ask`
  - `POST /api/live/sessions/{id}/validate`
  - `POST /api/live/sessions/{id}/export` *(operator-only)*
  - `POST /api/live/sessions/{id}/self-edit`, `GET /api/live/self-edit/{run_id}`, `POST /api/live/self-edit/{run_id}/cancel` *(operator-only)*
- **MCP tools (`crates/controller/src/mcp/tools.rs` + `agent/system_prompt.md`) *(design call)*:**
  - External `/mcp` exposes read/inspect/ask/edit/undo/restore/check_restore/validate on an already-operator-opened live session (`live_status`, `live_tensors`, `live_read`, `live_edit`, `live_undo`, `live_restore`, `live_check_restore`, `live_ask`, `live_validate`).
  - Session creation (`attach`/`launch`), session teardown (`DELETE`), starting/cancelling `self-edit` runs, and `export` remain strictly operator-only (excluded from `/mcp`, keeping `Approval and deployment are operator-only.` and passing the catalog-parity test in `hosted.rs`).
- **Operational settings (`crates/worker/src/worker_settings.rs` + `web/src/lib/worker-settings.ts`):**
  - Editable per host: `live_lease_ttl_secs`, `live_max_edit_bytes`, `live_random_controls_default`, `live_drain_timeout_secs`, `live_isolated_enabled`.
  - Listed read-only with rationale: `live_daemon_socket` / `live_daemon_token_path` (host-provisioned transport and credential), `BREWERY_HALOGEN_IMAGE_ID` (pinned Halogen container image SHA-256), `live_probe_image_id` (pinned sidecar probe image SHA-256), `live_allowed_container_prefix` (host operator policy).
- **Web UI (`web/src/views/LiveWeights.svelte`, route `#/live`):**
  - Follows `DESIGN.md` tokens (`app.css`), `WorkflowGate`, `HostSelect`, `Submit`, `Confirm`, `Badge`, `Poller` + `feed.ts` SSE updates, keyboard/screen-reader accessibility, and explicit `not release-qualified` labels.
  - Stage 1 sections:
    1. **Session Panel:** Attach to running container OR Launch isolated container; live status (engine binary, format, cache mode, mapped/editable counts, modified count, lease state); **Check restore**, **Restore all**, **Detach / Stop**.
    2. **Self-Edit Runner:** Goal input, custom battery builder or registered eval set selector (`goal_direction`, `max_negative_regression`), budgets (steps, edits, random controls), start/cancel.
    3. **Live Run View:** Edit Timeline (hypothesis, forecast, target, quant error, spill check, coherence check, auto-rollback badges), Grader & Random-Control Scorecard (baseline vs. candidate vs. random controls, `0.9x`/`1.1x` net-delta stability, held-out verdict), Agent Transcript, and Operator Export (`Confirm.svelte`).
    4. **Quick Tensor Read & Ask Disclosure:** Filter mapped tensors, inspect slice/stats, run greedy before/after prompt comparison.

## 6. What Is Left to the Builder

- Exact Rust crate organization (e.g., new `crates/live-daemon` binary crate vs. subcommand in `crates/worker`, and module split inside `crates/controller/src/live/`).
- Exact framing and schema of the stdio JSON-lines protocol between `brewery-live-daemon` and `brewery-live-probe`, and whether `brewery-live-probe` is implemented as a static Rust binary or Python `-I` script (provided it passes `./check` and requires no unpinned runtime deps).
- Exact SQLite schema migration version number, table indexes, and SSE `feed.ts` subject naming (`live`).
- Synthetic test harnesses (in-process mock memory target + fake `/proc/<pid>/maps`/`mem` + mock OpenAI-compatible Halogen server + Playwright mock scenarios) so `./check` verifies 4 KB slicing, spill detection, codecs, coherence auto-rollback, permutation/McNemar/Holm grading, watchdog restore, and UI accessibility without requiring GPU, Docker, or host paths.
- Live hardware smoke verification on the GPU host under `resource-queue` against both an `.hgn` checkpoint (`flash_serve`) and a Loom package (`flash_serve-loom`) once the daemon and probe are implemented, adjusting any container mount or VMA-matching edge cases discovered on real hardware.
