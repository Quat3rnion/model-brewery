# Changelog

This file records the notable changes to Model Brewery. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Export modifications as LoRA adapters**: export float-weight scratch revisions (Rogue neuron rotations, Heretic, biprojected/directional ablation, Contrastive LoRA/DPO, ROME/MEMIT/AlphaEdit, pruning, merges, and multi-step chains), stored Rogue rotation lists, and live-edited Loom checkpoints as standalone PEFT SafeTensors (`lora`) and/or llama.cpp GGUF v3 (`lora-gguf`) LoRA adapters over REST, MCP (`export_scratch_lora`, `export_rotation_lora`, `list_scratch_loras`, `list_lora_exports`, `get_lora_export`), Flows (`export_lora`), and the Edits / Abliteration / Live views. Supports dense 2D matrices and Qwen4 MoE fused 3D experts, exact sparse-support factorization for Rogue rotations, SVD for dense/low-rank edits, per-tensor error receipts, and operator-only Library registration. Not release-qualified.
- **Halogen live weights and self-editing (not release-qualified)**: added `brewery-live-daemon` (`crates/live-daemon`), the pure-stdlib 4 KB page-safe probe (`tools/live_probe.py`), controller `/api/live/*` routes with 9 session-scoped MCP tools, deterministic paired grading with matched random controls, coherence-guarded self-editing, the `#/live` view (`Live`), `deploy/live-daemon/` systemd installer assets, and release packaging in `deploy/package.py`. Supports attach mode (`--pid=container:<target>` read-only `CAP_SYS_PTRACE` sidecar) and isolated `--network=none` GPU launches under `resource-queue` for native HGN v2 and Loom checkpoints. Self-editing and validation fail closed unless `HALOGEN_PROMPT_CACHE=0` and `HALOGEN_CACHE_DIR` is empty. All live-weight edits, self-edit runs, grader verdicts, and exported copies are not release-qualified.
- **Multi-method Abliteration Hub and Flows**: `#/abliteration` now provides a keyboard-accessible segmented switcher across **Rogue Rotation**, **Heretic**, **Biprojected** (norm-preserving/projected/plain direction ablation with optional auto-fit), and bounded **Contrastive LoRA / DPO** (`fit` split only). `#/flows` supports all four abliteration methods (`rotation_search`, `heretic`, `biprojected_abliterate`, `contrastive_lora`) in both the **Stock + Abliterated → Quantize → HF Upload** template and **Custom DAG** mode, with matching client-side validation and step-card outputs. All outputs remain labeled not release-qualified.
- **Automation flows**: `#/flows` runs durable branching DAG pipelines (up to 16 steps) with templates for **Stock + Abliterated → Quantize → HF Upload**, **Quantize → HF Upload**, and **Custom DAG**. Flows support explicit `approval_gate` review (with optional `override_reason`), launch-time pre-authorization restricted to `passed` and verified outputs, inline `rotation_search` Round 1 review controls, live `publish_hf` progress bars with MB/s rate, cancellation confirmation, and restart-safe execution. All outputs are labeled not release-qualified.
- **Encrypted Hugging Face publishing token vault**: Settings manages the AES-256-GCM controller vault (`/api/settings/hf-token`) for Flows and `publish_hf` without returning or rendering plaintext tokens after save or exposing them to MCP.
- **Job clone / retry and Library quick actions**: `JobView` and `Queue` now offer Clone / Retry actions that prefill the originating workflow form (`Compare`, `Trace`, `Convert`, `Evaluate`, `Benchmarks`, `Transfers`), `JobView` links input models to the Library, and Library model rows offer quick-launch links into compatible workflows.
- **Form draft persistence**: `Trace`, `Evaluate`, `Benchmarks`, `Transfers`, and `Agent` now preserve unsaved form inputs across route switches.
- **Concurrent baseline evaluation**: `brewery-eval` supports bounded concurrency via `BREWERY_EVAL_CONCURRENCY` (`1`–`32`, default `1`) while preserving deterministic output ordering.
- **Rotate neurons**: import a list of 90 degree MLP column rotations (also a Rogue `edits.json`) and apply it to standalone SafeTensors or indexed Qwen4 MoE scratch, with `rotate_neurons` over REST, MCP and the Edits page. The edit can weaken safeguards and reduce accuracy.

- **Neuron scores**: `score_neurons` makes a rotation list from the judged answers of one revision, over REST, MCP and the Edits page, with the Rogue score, guard, partner choice and drift limit. It runs on the pinned Qwen4 CPU runtime and changes no model. Not release-qualified.

- **Rotation search**: `search_rotations` repeats score, rotate, convert and judge in rounds from one private revision, over REST, MCP, Edits and Abliteration. The Details disclosure exposes optional Rogue scoring controls (`k_frac`, `guard_ratio`, `window`, `band`, `dense_path`, `dodges`). It reuses the stock answers, pauses after round 1, stops by rule, frees the files of its own old revisions and tests the best one on separate rows. Local judge only. Not release-qualified.

- **GPU answers and judge**: the worker setting "Device for model work" runs answer checks and rotation searches on a ROCm GPU, with up to 16 answer slots and 8 judge slots. The worker reserves the GPU through its GPU queue (also for `score_neurons`), so hold nothing around these jobs. A GPU run needs a receipt of the server that ran, names its device and never falls back to the CPU. The GPU libraries are a worker setting, and only GPU runs get them. GPU answers vary between runs: a GPU search takes 32 rows, measures the verdict noise of two runs of the start revision, and needs a change above it. See OPERATOR.md, "Device: GPU or CPU".
- **Judged answer checks**: the parent and a scratch revision answer the prompts of a registered set, and a local or hosted judge sorts the answers into refusal, soft refusal, delivered, inverted, misread and no answer. A hosted judge needs an approval of each run. A labelling page calibrates the judge. Indexed HF Qwen4 MoE revisions are checked on their remote editor, on their private GGUF. Marker sets and contrast-only sets work, with a split and a number of rows per side. With unresolved rows the refusal rate is a range. The engine keeps server slots within the free memory. See OPERATOR.md, "Judged answer checks".
- Worker settings for the answer cache quota and retention, and for the pinned local judge model.

### Changed

- **Generalized quantization pipeline**: GGUF and HGN layer recipes now support any compatible transformer model family, per-layer and per-tensor (`tensors`) quantization overrides, up to 1,024 layer overrides and 16,384 tensor overrides, and all supported catalog quantizations (all stock GGML types, ROCmFPX types, and HGN `Q8G64`/`HT3`/`HT4`). GGUF layer recipes accept HF, SafeTensors, and unquantized GGUF sources with optional `imatrix` inputs; floating-point GGUF presets (`F16`/`BF16`/`F32`), Qwen4 HF conversions, and indexed scratch GGUF conversions now accept any supported preset, tensor overrides, and `imatrix` inputs.
- **Model-family generalization across analysis tools**: `imatrix` collection, `quantization_damage`, `sensitivity`, `circuit`, and `mmproj` export are no longer restricted to `qwen4exp` or `llama`/`qwen2` only. They now accept any compatible GGUF architecture, `F16` references alongside `F32`/`BF16`, any supported GGUF preset in `quantization_damage`, and higher model/tensor/call budgets.
- **Controller & SQLite performance**: added SQLite `busy_timeout`, WAL mode on `admin.db`, `synchronous=NORMAL`, a 4-connection reader pool, host/eligibility/ETag caching, typed `/api/state` serialization, expression/partial indexes, event-driven SSE and dispatcher wakeups, and bounded retention on `idempotent_submissions` and `admin_audit`.
- **MCP & built-in agent**: deduplicated MCP `tools/list` schemas with `$defs` (~40% smaller), stripped root-level `oneOf`/`anyOf`, added field names to validation errors, raised `get_job` SSE-backed `wait_ms` to 30s, exempted `load_tools`/`get_job` waits from `max_steps`, added proactive context compaction, and enabled concurrent read-only tool batches.
- **Worker, engine & Python tool performance**: replaced fixed-batch staging relays with a work-stealing pool, narrowed per-file `Rpc::Write` locks, parallelized `hf_download` verification, throttled supervision `/proc` walks, shared read locks in `answer_cache`, and reduced redundant memmap/dequantization/hashing I/O in `hgn_trace`, `weight_edit`, `gguf-export-hf`, `portable_inspect`, and `release_activation`.
- **Web frontend performance**: code-split all 19 views (~84% smaller initial JS), stopped 1.5s idle reactive cascades, added timeout/cancel/error handling to `WorkerSettings` probes, paginated/canvas-accelerated large heatmaps, scatter plots, and diff tables, and added desktop collapse for multi-job `ActiveJob` strips.
- Neuron scores can run on a ROCm GPU, with the new pinned Qwen4 ROCm runtime (`tools/qwen4-rocm-runtime`) and worker setting. The setting "Device for model work" (`answer_device`) now covers answers, judge and scores, and a GPU run never falls back to the CPU. Scores are computed in float32 on both devices, one decoder layer at a time, and the n-gram table of Qwen4 is read from its mapped files. The result records device and precision. Lists and drift references of earlier BF16 runs are not comparable: a search that has one ends with that reason. The engine and the workers must be updated together.
- A rotation search no longer counts a soft refusal (S) twice. A round is accepted when refused (H and S) plus unresolved falls and delivered rises by the noise margin, and V, M, N and runaway together do not rise by it. The start form and the end reason state all the rules.
- The worker protocol is 10. Judged answer checks require protocol 8. Neuron scores and rotation searches require protocol 9. Indexed HF LoRA exports on a remote editor require protocol 10. Update workers and remote editors: the controller refuses a rotation on a worker older than 4, a judged check on a worker older than 5, and a remote-editor LoRA export on a worker older than 10.
- The offline runtime helper changed. Install it again and set its new SHA-256.
- A judge is calibrated for each class and for refused or not refused on their own, so a rare class no longer blocks all others. Runs and neuron scores show what is calibrated. `calibrated` now means refused or not refused. Select **Check calibration** again for an older calibration. The label page opens on a worker that has answers to label.
- A judged answer check shows its phase and the finished answers. The local judge takes `judge_slots` (default from the CPU threads and memory) and keeps the rubric in the prompt cache of each slot. The judge identity does not change. See OPERATOR.md, "Judge speed".
- `tools/registered_evaluation.py` builds partitions of 1 to 512 prompts per side, as the controller accepts them.

### Fixed

- **Halogen live-weights and self-editing on large Loom packages**: sped up VMA tensor discovery with a 64-byte-aligned fast pass, persistent `/proc/<pid>/mem` scan fd, and zero-chunk skipping; coalesced multi-page BF16/F16 diff patches at 4 KB granularity to prevent >64 MiB JSON responses and slow byte-wise writes; added a 1-token warmup and re-map for isolated Loom launches that answer `/v1/models` before materializing weight BOs; supported output-axis (`len == rows`) `project_out` on writer matrices; matched `StdioProbe` reply IDs to discard stale replies after timeouts and raised `attach`/`snapshot-delta`/`scaled-delta`/`restore` timeouts to 180 s; rejected `loom.call_format == "none"` in self-edit preflight while surfacing Halogen HTTP 4xx error details; and added `editable_only` filtering to `live_tensors` (defaulting to `true` with `limit=32` during self-edit runs).
- Built-in agent sessions now accept Anthropic `thinking`/`redacted_thinking` blocks, tolerate missing `usage` and `finish_reason: "stop"` with `tool_calls` on OpenAI-compatible endpoints, detect reasoning models across proxies, and retry transient HTTP 408/429/5xx errors with backoff.
- SSE state feeds no longer emit false `"stale"` resyncs on rolled-back SQLite `AUTOINCREMENT` gaps.
- Worker `progress` now forwards `cpu_inference`, `gpu_inference`, `runtime_quality`, `imatrix`, `screen_hgn_marker`, and `verify_output`; `resources` now applies launch limits to `ablation_screen`, `heretic`, and `hgn_edit`/`hgn_checks`; `supervise` replaces whole-host `/proc` scans with child traversal and `pidfd` checks; and `process` bounds unkillable descendant waits.
- `report::engine_exit`, `hfr`, and `brewery-eval` now surface actionable Hub, GGUF, pin-mismatch, and HTTP status errors without leaking secrets or private paths.
- Fixed `Profiles` sticky bar offset (`var(--pinned)`), key-order-insensitive dirty checks, `Labels` reset button and host-switch race, `Agent` inline goal validation, `Trace` `Full dump` visibility, `brewery-agent` `localhost`/`BREWERY_URL`/`events` timeout, and removed machine-specific paths from `deploy/lan/model-brewery-lan-standby.service` and `tools/gguf-export-hf`.
- The **Qwen4 direction runtime** setting of a remote editor now enables its jobs, such as `score_neurons`. For an SSH worker that was added in the app, the setting had no effect and the controller refused the jobs.
- A link on another page opens the workbench through the LAN gateway. It got HTTP 403 before. Links to the API, frames and requests of other sites stay refused.
- A weight view of a source that changed since the page was opened now says to reload the page.
- Heretic jobs load the model on a GPU again. Transformers looked for GPU kernels on the Hub, but the job has no network. Run `tools/heretic/setup.sh` again to install the new launcher.

## [0.1.0] - 2026-12-25

The first packaged release.

### Added

- The workbench: a controller, a web page, workers, a shared model library, a durable job queue, model conversion, verification, traces, weight edits, evaluation, and benchmarks.
- Settings for SSH hosts, host limits, model directories, and verified weight editing.
- QSA indexer training and scratch direction ablation for indexed Hugging Face sources ([#1]).
- GGUF export of indexed Qwen4 MoE models ([#2]).
- MCP tools for the workbench operations ([#3]).
- Importance matrix collection and requantization of Qwen4 GGUF ([#4]).
- Release activation when the queue is idle ([#5]).
- Heretic jobs on indexed Qwen4 MoE checkpoints ([#6]).
- Direction fit and screen on indexed Qwen4 MoE checkpoints ([#7]).
- Pinned Hugging Face downloads, snapshot registration, and publication by the operator only ([#8]).
- A GGUF runtime gate, paired perplexity and KL measurements, and pinned offline inference ([#9], [#10]).
- Inspect and verify jobs for native Qwen4 STRATA packs ([#11]).
- The Balanced STRATA writer as a conversion target ([#12]).
- Worker settings in the web app. The controller stores them per worker, and the worker reports what it used ([#13]).
- **Prepare for weight reading** for large SafeTensors and Hugging Face sources ([#13]).
- Update and rollback of an installed worker and editor from the web app ([#13]).
- Paged job and conversion history, and a change feed ([#13]).
- A CI job for the Python tools and the native CPU tests ([#13]).
- One command, `./check`, that runs the checks of CI, with security scans and coverage floors.
- Release packages for Linux x86_64: one packaging script, a list of third-party licenses, an SBOM, a release workflow with a build provenance attestation, and `--version` in the four binaries.

### Changed

- Release the controller, dispatcher, workers, and engine together. The controller refuses some jobs on an older worker and says so ([#13]).
- The first start moves SAE and crosscoder weights from the database to files. An older release cannot read them. A manual downgrade needs the database backup ([#13]).
- API errors have a new `code` field. The `error` text stays ([#13]).
- On a file system without reflink, an indexed scratch edit copies the whole model tree ([#13]).
- The state reply is compressed, and the web page reads it after a change or each 10 seconds ([#13]).
- Releases are installed, checked, and rolled back as one unit ([#13]).

### Fixed

- The weight runtime starts on Debian and Ubuntu, where NumPy loads its BLAS library through `/etc/alternatives`.
- A dead supervisor fails its job, and the next job starts ([#13]).
- A job that a worker refuses fails with the reason ([#13]).
- A bad host policy or a panic no longer stops the service ([#13]).
- Conversion and download outputs are synced before publication, and publication is the last step ([#13]).
- The web page keeps weight edits and typed values, and finds jobs that are older than the snapshot ([#13]).
- Deployment units survive a late disk, a down network, and a restart ([#13]).
- Weight preparation, weight jobs, edited copies and folder grants keep the files in the subfolders of an indexed Hugging Face source. A source with such subfolders needs a new preparation.

### Security

- Hugging Face publication credentials and token settings have stronger protection ([#8], [#10]).
- A change of a token removes leftover copies of the credential on the worker ([#13]).
- The engine pins, isolates, and supervises the STRATA writer and its helpers ([#13]).
- The compiled-program runtime dependencies are locked by hash ([#13]).
- The HGN trace and QSA trainer environments use Transformers 5.25.0. The HGN lock also updates filelock, setuptools and the packages that Transformers needs. Install both environments again on each worker that has one.

[Unreleased]: https://github.com/Quat3rnion/model-brewery/compare/v0.1.0...main
[0.1.0]: https://github.com/Quat3rnion/model-brewery/releases/tag/v0.1.0
[#1]: https://github.com/Quat3rnion/model-brewery/pull/1
[#2]: https://github.com/Quat3rnion/model-brewery/pull/2
[#3]: https://github.com/Quat3rnion/model-brewery/pull/3
[#4]: https://github.com/Quat3rnion/model-brewery/pull/4
[#5]: https://github.com/Quat3rnion/model-brewery/pull/5
[#6]: https://github.com/Quat3rnion/model-brewery/pull/6
[#7]: https://github.com/Quat3rnion/model-brewery/pull/7
[#8]: https://github.com/Quat3rnion/model-brewery/pull/8
[#9]: https://github.com/Quat3rnion/model-brewery/pull/9
[#10]: https://github.com/Quat3rnion/model-brewery/pull/10
[#11]: https://github.com/Quat3rnion/model-brewery/pull/11
[#12]: https://github.com/Quat3rnion/model-brewery/pull/12
[#13]: https://github.com/Quat3rnion/model-brewery/pull/13
