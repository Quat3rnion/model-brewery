#!/usr/bin/env python3
"""Compare Brewery CPU prefill against guarded Halogen ppl FP32 rows."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/hgn_trace"))
from trace import Forward, read_config, setup_threads


# The inputs of the approved baseline in hgn_trace_parity.md.
INPUTS = {
    "model": "71246c6ab3fc1de2cf06326f18e275fe9c2a18366d646ed3357d194c884fc687",
    "sidecar": "3450acada94e19aabad88bd49b45eb70304820949c2240fc178067b20ae5dffe",
    "config": "889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b",
    "ids": "5f5b18566fac9607e9ad5d73a029a4833588555b426e886dbbab6f83e785b16f",
    "rows": "e534fb47cd5a693e0a04d64857ae116ded3510a27dd30ea115cbd274ccf8e0ce",
}


def input_digests(paths):
    found = {}
    for key, expected in INPUTS.items():
        with paths[key].open("rb") as stream:
            found[key] = hashlib.file_digest(stream, "sha256").hexdigest()
        if found[key] != expected:
            raise ValueError(f"{key}: SHA-256 differs from the documented baseline: {paths[key]}")
    return found


def parity_passes(top1, mean_kl, halogen_margins):
    return top1 >= 62 and mean_kl <= 0.01 and all(margin < 1.0 for margin in halogen_margins)


@torch.inference_mode()
def check(args):
    digests = input_digests(vars(args))
    config = read_config(args.config)
    ids = np.fromfile(args.ids, dtype="<i4")
    if ids.shape != (257,):
        raise ValueError("expected the 257-token reference input (256 prefill tokens)")
    tokens = ids[:-1].tolist()
    gpu = torch.from_numpy(np.fromfile(args.rows, dtype="<f4").reshape(64, config.vocab_size)).double()
    setup_threads(args.threads)
    start = time.monotonic()
    forward = Forward(args.model, args.sidecar, config)
    for _, hidden in forward.layers(tokens):
        pass
    cpu = torch.cat([x for _, x in forward.head(forward.mixer(hidden[192:256]))], dim=-1).double()
    p, q = gpu.log_softmax(-1), cpu.log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1)
    halogen_top = gpu.argmax(-1)
    cpu_top = cpu.argmax(-1)
    misses = []
    for i in (halogen_top != cpu_top).nonzero().flatten().tolist():
        ref, got = halogen_top[i].item(), cpu_top[i].item()
        misses.append(
            {
                "position": 192 + i,
                "halogen_top": ref,
                "cpu_top": got,
                "halogen_margin": (gpu[i, ref] - gpu[i, got]).item(),
                "cpu_margin": (cpu[i, got] - cpu[i, ref]).item(),
            }
        )
    top1 = 64 - len(misses)
    mean_kl = kl.mean().item()
    passed = parity_passes(top1, mean_kl, [miss["halogen_margin"] for miss in misses])
    report = {
        "positions": [192, 256],
        "top1": top1,
        "mean_kl": mean_kl,
        "misses": misses,
        "max_kl": kl.max().item(),
        "seconds": time.monotonic() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "passed": passed,
        "input_sha256": digests,
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "sidecar", "config", "ids", "rows"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=32)
    sys.exit(not check(parser.parse_args()))
