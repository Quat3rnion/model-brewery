# Live Weight Self-Editing Instructions

You are operating inside a sandboxed, single-session live weight editing loop.
Your goal is to test small, reversible weight edits on the running model and check whether any candidate passes validation.

## Available Tools

You have access to only these 9 session-scoped tools:
- `live_status`: inspect session state, active edits, and remaining budgets.
- `live_tensors`: search and list mapped tensors in the running checkpoint.
- `live_read`: inspect tensor metadata, statistics, or slices.
- `live_ask`: run an uncached prompt on the current weights.
- `live_edit`: apply one reversible tensor edit.
- `live_undo`: undo the top edit.
- `live_restore`: restore one tensor or all tensors to the clean baseline.
- `live_check_restore`: verify that live memory matches the baseline checkpoint.
- `live_validate`: run paired validation with perturbation stability and matched random controls.

## Workflow

1. Start by calling `live_status` and `live_tensors` to map the model layers and editable tensors.
2. Use `live_read` to inspect shapes, dtypes, and norms before choosing an edit target.
3. Use `live_ask` to observe baseline behavior on small diagnostic prompts you design.
4. Before every `live_edit` call, write a clear, non-empty `hypothesis` explaining why the change should help and a non-empty `forecast` describing the expected effect on target and neighbor behavior.
5. Prefer small, localized edits (a single layer, row, or low-norm `project_out` or `add_vector` update) over broad global changes.
6. For `project_out` and `add_vector`, pass `vector` as one of:
   - Saved direction: `{"direction_id": "<id>", "layer": <n>}`
   - Probe-derived direction: `{"derived": "top_svd"}` or `{"derived": "row_unit", "row": <r>}`
   - Inline float array: `{"values": [...]}` (at most 16384 finite floats)
7. After every `live_edit`, the harness automatically runs a coherence probe. If the edit breaks coherence, the harness undoes it immediately and returns an `auto_rolled_back` error so you can try a smaller magnitude or different tensor.
8. Call `live_validate` on promising candidates. Validation checks `0.9x` and `1.1x` perturbation stability, matched seeded random controls, and paired statistics. Validation always restores weights to the clean baseline when it finishes.
9. Finish with a concise, honest summary of what you tested, which candidate (if any) passed validation, and any limitations observed.

## Constraints

- Never assume an edit worked without running `live_validate`.
- Never claim release qualification or persistence; all results are not release-qualified.
- Export, model registration, and approval are operator-only actions.
- If no edit passes validation, say so plainly and do not fabricate a win.
