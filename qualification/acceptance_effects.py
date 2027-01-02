"""Check what an edit did to the stored weights, not only that bytes changed.

The expected result comes from the parent file and the request. Nothing here
calls the worker code under test. BF16 SafeTensors only; NumPy is required.
"""

import json
import struct

from acceptance_common import bf16, require

MAX_FILE = 4 << 30  # The worker's DARE sample index stride per input.


def tensors(path):
    """Map each name to (header entry, raw bytes)."""
    with open(path, "rb") as stream:
        (length,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(length))
        header.pop("__metadata__", None)
        result = {}
        for name, entry in header.items():
            start, end = entry["data_offsets"]
            stream.seek(8 + length + start)
            result[name] = entry, stream.read(end - start)
    return result


def only_changed(parent, child, expected):
    before, after = tensors(parent), tensors(child)
    require(before.keys() == after.keys(), "the edit changed the tensor names")
    changed = {name for name in before if before[name][1] != after[name][1]}
    require(
        changed == set(expected),
        f"changed tensors differ: expected {sorted(expected)}, got {sorted(changed)}",
    )
    return before, after


def check_pruning(parent, child, plan):
    """The mask has the requested size, covers the weakest entries and only zeroes."""
    import numpy as np

    mode, points = plan["mode"], plan["basis_points"]
    if mode == "unstructured":
        expected = plan["tensors"]
    else:
        part = "self_attn.o_proj" if mode == "attention_heads" else "mlp.down_proj"
        expected = [f"model.layers.{plan['layer']}.{part}.weight"]
    before, after = only_changed(parent, child, expected)
    zeroed = {}
    for name in expected:
        entry = before[name][0]
        require(entry["dtype"] == "BF16", f"{name}: expected BF16")
        rows, cols = entry["shape"]
        old = np.frombuffer(before[name][1], "<u2").reshape(rows, cols)
        new = np.frombuffer(after[name][1], "<u2").reshape(rows, cols)
        require(not new[old != new].any(), f"{name}: an element changed to a value other than zero")
        # For BF16 the magnitude order equals the integer order of the low bits.
        magnitude, zero = old & 0x7FFF, (new & 0x7FFF) == 0
        if mode == "unstructured":
            count = max(rows * cols * points // 10000, int((magnitude == 0).sum()))
            require(int(zero.sum()) == count, f"{name}: expected {count} zero weights, got {int(zero.sum())}")
            require(
                magnitude[zero].max() <= magnitude[~zero].min(),
                f"{name}: the mask did not remove the smallest weights",
            )
        else:
            groups = plan["heads"] if mode == "attention_heads" else cols
            width = cols // groups
            columns = zero.all(axis=0).reshape(groups, width)
            removed = columns.all(axis=1)
            count = groups * points // 10000
            require(
                int(removed.sum()) == count, f"{name}: expected {count} zero groups, got {int(removed.sum())}"
            )
            require(
                (np.repeat(removed, width)[None, :] | (old == new)).all(),
                f"{name}: a weight outside the mask changed",
            )
            # Wanda ranks by a saliency that needs the trace; only its size is checked.
            if mode != "wanda_mlp":
                values = (old.astype(np.uint32) << 16).view(np.float32)
                scores = np.abs(values.astype(np.float64)).sum(axis=0).reshape(groups, width).sum(axis=1)
                require(
                    scores[removed].max() <= scores[~removed].min(),
                    f"{name}: the mask did not remove the weakest groups",
                )
        zeroed[name] = int(zero.sum())
    return zeroed


def uniform(seed, index):
    mask = (1 << 64) - 1
    z = (seed + (index + 1) * 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return ((z ^ (z >> 31)) >> 11) / (1 << 53)


def merge_values(base, inputs, weights, algorithm, offset=0, width=2):
    """Client-side F32 merge of one tensor, in the order the reference defines."""
    import numpy as np

    method = algorithm["method"]
    base = np.asarray(base, np.float32)
    total = np.zeros_like(base)
    weighted = []
    for j, (values, weight) in enumerate(zip(inputs, weights, strict=True)):
        delta = np.asarray(values, np.float32) - base
        if method == "ties":
            count = delta.size
            density = algorithm["density"]
            keep = 0 if density == 0 else max(1, min(count, int(density * count)))
            trimmed = np.zeros_like(delta)
            chosen = np.argsort(-np.abs(delta), kind="stable")[:keep]
            trimmed[chosen] = delta[chosen]
            delta = trimmed
        elif method.startswith("dare") and algorithm["drop_rate"]:
            rate = float(np.float32(algorithm["drop_rate"]))
            scale = np.float32(1) / (np.float32(1) - np.float32(rate))
            kept = [
                uniform(algorithm["seed"], MAX_FILE * j + offset + i * width) >= rate
                for i in range(delta.size)
            ]
            delta = np.where(kept, delta * scale, np.float32(0))
        weighted.append(delta * np.float32(weight))
        total = total + weighted[-1]
    if method not in ("ties", "dare_ties"):
        return base + total
    chosen, divisor = np.zeros_like(base), np.zeros_like(base)
    for part, weight in zip(weighted, weights):
        agrees = ((total >= 0) & (part > 0)) | ((total < 0) & (part < 0))
        chosen = chosen + np.where(agrees, part, np.float32(0))
        divisor = divisor + np.where(agrees, np.float32(weight), np.float32(0))
    if method == "ties":
        chosen = np.where(divisor != 0, chosen / np.where(divisor != 0, divisor, 1), chosen)
    return base + chosen


def check_merge(parent, child, tensor, edits, weights, algorithm):
    """Each input is the parent plus one `add` edit: edits holds (origin, values)."""
    import numpy as np

    before, after = only_changed(parent, child, [tensor])
    entry = before[tensor][0]
    require(entry["dtype"] == "BF16", f"{tensor}: expected BF16")
    old = np.frombuffer(before[tensor][1], "<u2")
    floats = lambda bits: (bits.astype(np.uint32) << 16).view(np.float32)
    base = floats(old)
    inputs = []
    for origin, values in edits:
        bits = old.copy()
        for i, value in enumerate(values, origin):
            bits[i] = bf16(float(base[i]) + value)
        inputs.append(floats(bits))
    merged = merge_values(base, inputs, weights, algorithm, entry["data_offsets"][0])
    expected = np.array(
        [old[i] if value == base[i] else bf16(float(value)) for i, value in enumerate(merged)], "<u2"
    )
    wrong = int((expected != np.frombuffer(after[tensor][1], "<u2")).sum())
    require(not wrong, f"{tensor}: {wrong} elements differ from the client-side merge")
    return int((expected != old).sum())


def require_efficacy(method, scores):
    """An edit must make its target more likely than before."""
    target = scores["counterfact_target_probability"]
    require(
        target["after"] > target["before"],
        f"{method}: target probability did not rise: {target['before']} -> {target['after']}",
    )
