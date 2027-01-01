# Design

This guide records the current Model Brewery web interface. It is not a redesign. Use the existing routes, shared components, and CSS tokens when you change the interface.

## Surface and routes

`web/src/App.svelte` owns the shared header, section links, connection status, and active-job strip. The visible sections are Library, Jobs, Transfers, Compare, Trace, Edits, Abliteration, Agent, Live, Findings, Convert, Flows, Evaluate, Benchmarks, Calibration, and Settings.

Keep nested routes under their parent section. Profiles uses Convert in the header. Weight edits uses Library. Job details use Jobs. Infrastructure settings stay under Settings. `App.svelte` marks the parent link with `aria-current="page"`.

For jobs that the workbench can submit, open the job's view and enter the
inputs again. A failed `hf_download` on a named remote worker can use the
same `host` only through the controller API (`POST /api/jobs`). The Library
form uses the controller's download service.

Show the connection state with text, not only a dot. The header reports Connecting, Connected, or Retrying with the time of the last update. While the page retries, a pinned bar states how old the page is. A polite live region in `App.svelte` states when a job ends. Keep running-job progress and cancellation available in the shared shell. On small screens, let the operator hide the job details without hiding the counts. With more than two running jobs, the details start hidden there.

## Visual tokens

`web/src/app.css` is the source of truth for colors, spacing, type, radii, and common controls. `web/src/main.ts` loads IBM Plex Sans Variable and the shared stylesheet. Use the monospace stack for paths, hashes, and IDs. Use `.num` for tabular numeric values.

| Role | Existing tokens | Values or use |
| --- | --- | --- |
| Spacing | `--s-1` to `--s-6` | 4, 8, 12, 16, 24, and 32 px |
| Radii | `--r-sm`, `--r-md`, `--r-tile`, `--r-card`, `--r-pill` | 4, 6, 8, 10, and 999 px |
| Type sizes | `--fs-xs`, `--fs-sm`, `--fs-md`, `--fs-title`, `--fs-lg` | 0.75, 0.8125, 0.875, 0.9375, and 1.125 rem |
| Surfaces | `--bg`, `--surface`, `--surface-2` | Page, panel, and nested surface |
| Lines | `--line`, `--line-soft`, `--line-strong` | Dividers and control borders |
| Text | `--text`, `--text-2`, `--muted` | Main, secondary, and muted text |
| Semantic colors | `--accent`, `--focus`, `--ok`, `--warn`, `--bad`, `--info` | Actions, focus, and status |

The palette defines dark as the base theme. The app follows the system preference unless the operator selects Dark theme or Light theme. `web/src/lib/theme.ts` and `web/src/lib/theme.svelte.ts` define the preference behavior.

Use `.panel`, `.stack`, `.row`, `.field`, `.input`, and `.btn` before adding local styles. Use `.primary` for the main action. Use `.danger` for destructive actions. Use `.note` for state or guidance.

Use `--line-strong` for control borders and `--focus` for focus indicators. In dark mode, `--line-strong` measures 3.62:1 against `--bg`, 3.42:1 against `--surface`, and 3.18:1 against `--surface-2`. In light mode, it measures 3.23:1, 3.53:1, and 3.03:1 against those surfaces, in that order. Run `node web/tests/control-border.browser.mjs` after palette changes to check the 3:1 minimum. The test needs Playwright and Chromium. Set `PLAYWRIGHT_MODULE` and `CHROMIUM_BIN` for external installs. This is not a full contrast audit.

## Controls and operator actions

Use `web/src/components/Submit.svelte` for gated job actions. It disables the button while busy or blocked. It shows the blocking reasons beside the action. Do not disable a main button without a visible reason.

Keep a review step before destructive actions. Use `web/src/components/Confirm.svelte` for each inline confirmation. It focuses the safe choice and returns focus. It does not put the dangerous choice under the pointer, and a double click does not confirm. Put one line on the consequence in its body. `web/src/components/CancelButton.svelte` uses it to confirm cancellation. `web/src/views/Library.svelte` confirms removal of an entry and states that the source files stay on the host. Entries on Backend downloads cannot be registered again by hand.

Show unsaved changes and their available actions. `web/src/views/Settings.svelte` provides Save and Discard changes. `web/src/views/Profiles.svelte` saves a new immutable revision. `web/src/views/Weights.svelte` puts visual and typed GGUF edits in one manual proposal. It shows the proposed values and requires confirmation before it applies a separate revision.

### Worker settings

`web/src/components/worker/WorkerSettings.svelte` shows the settings of one host in this order: status and update, weight reading and editing, model directories, resources, job limits, tools, admission. `web/src/lib/worker-settings.ts` has the names, the units and the draft rules. Add a setting there, not in the view.

- Show the requested value beside the value that the worker verified. If the last check does not cover the saved revision, say "At the last check", not "Worker uses".
- An empty field means the worker's default. "Use the worker's default" empties it.
- Use units of a person: GiB, MiB, hours, minutes. Do not show bytes or seconds alone.
- A draft holds only the changed fields. It lives in `web/src/lib/worker-drafts.svelte.ts`, so it stays after a revision conflict, a change of host and a change of page. A save puts it on top of the latest saved values.
- A save with a new path checks the path first. If the worker cannot use it, the save changes nothing, and the message is at the field.
- The controller can answer before a check or an update ends. Follow the lane status and the `draft` check. `update.reason` has the cause of a failed update: show it at the Update button.
- A folder list replaces the list of the worker. Name the registered models that it leaves out, before and after the save, and offer the folder that brings them back. The controller reports `outside_models` for the saved list only, so `outsideModels` applies the same rule to a draft.
- Show a tool that is not configured with an empty path and "Not configured".
- Show the lane selector only when a host has more than one lane. Put the fields that are not editable in one collapsed list with their reasons.

Link to a section with `settingsLink(host, section, model)`. A link with `section=weight-reading` and a model selects the model and focuses the action. Put `web/src/components/worker/WeightFix.svelte` beside each error of a weight job. `WeightPreparation.svelte` is the one control that prepares a model; Weights and Settings use it. Say what the record proves: the bytes that this worker read at that time.

### Other settings

Keep optional settings in disclosures. `web/src/components/Advanced.svelte` and the Convert view use `details.disclosure` for advanced or diagnostic controls.

Jobs lists running jobs, then waiting jobs in start order with their position, then ended jobs with the newest first. A waiting job shows text, not a progress bar. The group, kind, host and text filters are in the address. The controller applies the group, kind and host to older jobs, and finds a job by the start of its ID. Other text covers only the rows on the page. `App.svelte` restores the scroll position and the focused link on Back and Forward.

Keep job status truthful. Jobs stay on the controller when an operator leaves the page. Show queued, running, failed, cancelled, and finished states with their text labels. Keep errors beside the action or field that needs attention.

## Results and evidence

Keep requested values separate from reported values. `web/src/components/ComponentEvidence.svelte` shows the requested component and the component reported by the job. It does not infer missing evidence.

Keep workflow stages and result types distinct. `web/src/components/ConversionRun.svelte` lists Inspect, Plan, Convert, and Verify with links to their jobs. `web/src/components/results/JobResult.svelte` keeps file verification separate from hardware proof.

Preserve provenance in reports. Keep the host, target, model, job ID, hashes, protocol, and reported metrics near the result when the view provides them. Label endpoint benchmark results, GSM8K scores (including the full pinned split), scratch revisions, and scratch diffs as not release-qualified.

Findings is read-only. Keep each detail route under `#/findings`. An old version links to its newest version and to its replays. Show
the experiment timeline, artifact links, verdict, and provenance for that
version. Show the original and replay numbers side by side. Label differences
in text; a difference does not determine the verdict.

**Flows** (`#/flows`, optional `?id=<flow_id>`) manages durable branching DAG pipelines. It reuses `Poller` + `feed.ts` (`flow` subject for the list and full event feed for the active flow detail so live `publish_hf` `job.updated` progress streams immediately). The builder offers **Stock + Abliterated → Quantize → HF Upload** (supporting **Rogue Rotation**, **Heretic**, **Norm-Preserving Biprojected**, and **Contrastive LoRA / DPO** via the Abliteration method selector), **Quantize → HF Upload**, and **Custom DAG** templates, plus the optional **Pre-authorize Hugging Face upload if all upstream checks pass** checkbox. Pre-authorization skips the upload gate only when upstream quality status is `passed`, verification succeeded, and (for rotation-search branches) at least one round is accepted; otherwise the flow pauses at `approval_gate` for manual review with optional `override_reason`. Live `publish_hf` steps render a `progressbar` with phase label, percent, file count, transferred bytes, and MB/s rate via `formatUploadProgress`. Cancellation uses `Confirm.svelte`, and all outputs are labeled `not release-qualified`.

**Settings** keeps the per-worker token settings (`HfTokenSettings.svelte`, `/api/settings/hf-tokens`) separate from the encrypted controller publishing token vault (`HfTokenVaultSettings.svelte`, `/api/settings/hf-token`). The encrypted controller vault token is synced on demand to eligible publishing workers when a worker token is not already configured. The vault panel shows only `Configured` / `Not configured`, the masked hint, and the update time; it never renders or stores the plaintext token in reactive state.

**Abliteration** (`#/abliteration`) provides a keyboard-accessible segmented method switcher (`role="tablist"`) for **Rogue Rotation**, **Heretic**, **Biprojected** (existing v2 direction or auto-fit from an evaluation set, with `norm_preserving`, `projected`, or `plain` variants and layer-band kernels), and **Contrastive LoRA / DPO** (bounded `fit`-split training merged into a private BF16 SafeTensors child), alongside a read-only run history of direction, native search, Heretic, and Contrastive LoRA jobs. Select a run with `#/abliteration?job=<id>`. A direction plot marks the
selected layer. The screen plot uses circles for fitted trials and squares for
matched random controls. Tables give the numeric plot values and paired child
results. Keep Heretic optimization scores separate from the held-out scores
in **Edits**. Put configs and the reproduce journal in disclosures.

Only the operator approves a scratch publish request. `web/src/components/trace/ApproveScratch.svelte` shows the exact SHA-256, the edit, the check results and the parent and child values in a confirmation dialog before it sends the approval. A failed check needs an acknowledgement in the dialog. Do not present a requested option or a single score as proof.

Use the neutral **Measured** badge for a check that has a report and no operator limit. Use **Passed** and **Failed** only for a check that an operator limit decides. `web/src/components/trace/RunChecks.svelte` sets the limits.

Offer only the steps that a scratch format has. `formatSteps` in `web/src/lib/scratch.ts` is the one list. Indexed Hugging Face and HGN revisions stay private, and a note says so. To decline a publish request, the operator discards the revision.

The approval dialog keeps its evidence in a scroll area and its decision in view. On a phone it fills the screen. It stays open and says so when another client changes the revision.

**Agent** shows what the record of the session says: its own provider and limits, the revisions that it made and the jobs that it queued. Mark tool calls that change state and results that failed. Say that queued jobs continue after a cancel.

**Live** (`#/live`) manages single-session live Halogen weight editing and coherence-guarded self-edit runs. Label every session, edit, self-edit run, grader verdict, random-control scorecard, and exported copy as **not release-qualified**. Use `Confirm.svelte` before destructive or operator-only actions (**Confirm restore**, **Confirm detach or stop**, **Confirm cancel run**, and **Confirm export**). Keep the **Edit timeline** (tensor/op, hypothesis, forecast, coherence probe result, and status) and the **Grader & random-control scorecard** visible for the active run, alongside the **Agent transcript** and **Operator export** controls. Place **Quick tensor read and ask** (mapped tensor list, slice reader, and greedy `temperature = 0` prompt test) inside a `details.disclosure` panel. Keep session creation, deletion, autonomous self-edit launch/cancel, and export operator-only in the web app and API; MCP exposes only the 9 session-scoped inspection, edit, restore, and validation tools.

Prompts have numbers from 1 in each view. The controller counts from 0.

Name the revisions, traces or job beside each comparison. Drop a reply when the selection changed after the request.

In the weight editor, check a bulk change against the free places in the proposal before it starts. Change all of the cells or none, and state both numbers. Put draft changes in `DraftHistory.record` (`web/src/lib/weight-history.svelte.ts`) so that Undo can take them back. Keep long tables in a scroll box, with Create proposal and Apply outside it. Draw a selection ring over data colors in two tones.

## Accessibility and responsive layout

Keep a skip link and focus the main landmark when an operator activates it. After a route change, `web/src/App.svelte` moves focus to the view heading. Keep one page `h1` in each view.

Keep a clock or a poll time out of live regions. Announce only a change that the operator needs, such as a new revision or the end of a session.

In a list with a detail panel, use `DetailFocus` from `web/src/lib/detail.svelte.ts`. In one column, a selection moves focus to the panel heading. A button that starts a read uses `aria-disabled` while it works, so that it keeps focus.

Use semantic links, buttons, forms, labels, and fieldsets. Connect hints to controls with `aria-describedby`. Use `aria-invalid` for invalid fields. Keep the global `:focus-visible` outline and reduced-motion rule in `web/src/app.css`.

### Shared workflow controls

- Wrap the form in `<WorkflowGate workflow="compare">…</WorkflowGate>`. Keep the page heading and job history outside the gate. The gate uses `eligibility.global[workflow]` unless you pass an `EligibilityEntry` as `decision`. An ineligible decision replaces the form with the controller reasons and their fix links. A missing decision leaves the form visible.
- Use `<HostSelect workflow="compare" kind="compare" bind:value={host} />`. `kind` is the capability to check when eligibility is absent. Pass `gguf={{ kind: 'hf', rocmfpx: true }}` with `workflow="gguf_output"` to check a specific GGUF source and encoder. Ineligible hosts remain visible with their reasons, but cannot be selected. Manual registration uses `hideIneligible` to omit those hosts. When the form can use a default host or keep a previous choice, check its current decision with `hostWorkflowEligibility(snapshot, hostId, workflow, gguf?)`.
- For each problem, make a `Blocker` with `text` and optional `field`, `host` and `fixAnchor`. Keep the complete list for validation. Set `touched[field] = true` when the operator leaves a field and set `attempted = true` on submit. Pass `visibleBlockers(all, touched, attempted)` to `<Blockers blockers={visible} />`. Use `fieldError(visible, field)` for the first inline error. `ModelSelect` and `HostSelect` accept `error` and `onblur`; for native controls, set `aria-invalid` and point `aria-describedby` to the `id` of `<FieldError {id} {error} />` when an error is visible.
- Call `const guard = unsavedChanges(() => dirty)` during setup. Use `if (!guard.confirm()) return` before a host switch or editor close. The guard also prompts before hash navigation or browser unload while the draft is dirty. Read `route.hash` for accepted deep links.
- Use the `.segmented` class from `web/src/app.css` for a radio group that looks like one control. Put `on` on the chosen label. A disabled option needs a visible reason.
- Use `keepFocus(action, next)` from `web/src/lib/focus.ts` for an action that disables or removes its own button. Use `openAt(heading)` for an editor that opens below its button.
- Show the progress and result of a settings action in the section with its button, not at the top of the page.
- Use `web/src/components/InventoryReadAll.svelte` for a tensor list with more than one remaining page. One click starts one job after the other, and Stop ends the sequence. Use `web/src/components/LayerRange.svelte` to change many layers. It refuses a blank or unknown layer and says what the change does.
- Use `focusAfterRemoval(() => { open = false; }, () => openButton)` when an action removes the focused control. Give the helper a function that finds the next control after the update. It does not move focus if the action leaves focus on another control. If a poll or a parent can remove the control, attach `{@attach focusWhenRemoved(next)}` to it. Without a better target, use `pageHeading`.

Convert uses the four-stage host decisions from `/api/state`. A complete managed HGN request also gets a debounced check at `POST /api/conversions/eligibility`. That check does not queue work. GGUF can run only on the host that holds the selected source. Convert and Profiles keep the selected format in the hash query.

Pair status color with words and shapes. `web/src/components/Badge.svelte` gives each status a text label and a shape. Do not use color as the only state signal.

All section links are always visible. Do not hide them in a sideways scroll. From 1561 px, the header is one row. From 1121 to 1560 px, the sections have their own row, which stays in view when the first row scrolls away. At 1120 px and below, the links wrap and the header is not sticky. `--pinned` in `app.css` is the height of the pinned part; use it for each sticky element at the top. At 760 px, shared two- and three-column grids become one column. At 640 px, `stackable` tables use a block layout. Cells with `data-label` show their labels. Put wide tables in `.table-wrap`.

The lineage tree in Edits keeps a chain on one level. Only a revision with two or more children starts a new level.

Keep wide data views inside local scroll areas. `web/src/components/weights/HeatGrid.svelte` and `web/src/components/trace/MatrixHeat.svelte` use a scroll wrapper and keyboard grid semantics. `MatrixHeat.svelte` also gives the values as a table. Above 4,096 cells it draws a canvas and shows the table in pages. Use `.break` for long paths, hashes, and IDs so they do not widen the page.

In Jobs, the tensor sensitivity result uses a layer-by-tensor table as its heatmap. Keep the Fisher values as text in the cells, identify missing measurements with text, and show the element-weighted layer mean in a separate column. Shade measured cells relative to the largest value in that job. Keep the table in its own scroll area.

## Polling and state

- `web/src/lib/feed.ts` follows `GET /api/events`. The state, conversion and scratch loops ask it in each period, and send a request only after a change of their subject. The cursor does not cover all parts of a reply, such as file checks, so they also read each 10 seconds. Without the feed, they read in each period. A hidden tab closes its stream.
- The snapshot has only the last ended jobs. `brewery.jobs` has each job that the page knows: use it to find a job by ID, after `brewery.want([id])` in an effect. Use `JobHistory` for a list or a picker, with the kinds and the input that it needs, and put `OlderJobs` at its end. Do not write "None" or "Not run" while the history has an error or a read in progress.
- State the true totals. When a filter covers only the rows that the page has read, say so, and put a plus sign after its count.
- `web/src/lib/poller.ts` is the only polling loop. It sends one request at a time, stops a request that hangs, backs off after errors, and reads again when the tab becomes visible. Do not write another timer loop.
- `web/src/lib/store.svelte.ts` keeps the objects that did not change between polls. Do not change the objects in `brewery.state` or `brewery.details`.
- Do not read a job, host or revision object in an effect: a poll can replace it. Use `keyed(() => id, …)` from `web/src/lib/keyed.svelte.ts` with IDs and states. A component prop such as `id={job.id}` also reads the object, so derive the value in the component first.
- Use `JobReader` for the full record of one job. Its `finished` value is null until the record has the state that the job list shows. Show `LoadError` with Retry when a read fails.
- Show a GGUF entry with `entryLabel(model, jobs)`, so that its preset is visible. Show a large record with `RawJson.svelte`: it puts the text in the page only while the disclosure is open.

## Workbench flow tests

From `web/`, run `npm ci`, `npx playwright install chromium`, and `npm run test:flows`. On Linux, use `npx playwright install --with-deps chromium` if the browser needs system packages. Use `npm run test:flows -- --project=390-dark` to run one project. The suite checks both themes at 1280 and 390 px.

Run `npm run test:browser` from `web/` to run the standalone browser checks. CI runs these checks after the flow tests with the same Playwright Chromium.

Import `test` and `expect` from `web/tests/flows/fixtures.mjs`. Each test gets a new local mock controller. The browser cannot reach the live controller. Use `controller.seed({ jobs: oldJobs(5000) })` to add older jobs, and `controller.change((data) => …)` to change a record and report it on the change feed. Call `controller.load('active-jobs')` to select a scenario, then `await controller.open(page, 'queue')` to open the Jobs view. The default is `live-shaped`, which uses only synthetic data. See `web/tests/flows/mock/scenarios.mjs` for the other scenarios. `fleet` has 12 hosts with each state of a worker lane.

Use `controller.requests('POST', '/api/jobs')` to check the number of requests and their JSON bodies. Use `controller.respond('GET', '/api/state', { status: 503, json: { error: 'Unavailable' } })` to change one response. `load()` clears response overrides but keeps the request log. The mock does not run native tools or jobs.

The accessibility tests scan default and supplementary views for WCAG A and AA violations without an allowlist. The Profiles keyboard test checks that the sticky Save bar does not cover the focused layer at 1280 × 900.
