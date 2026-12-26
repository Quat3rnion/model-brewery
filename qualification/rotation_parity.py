#!/usr/bin/env python3
"""Check a published rotation list against published Qwen4 MoE weights.

For N experts, this script reads the base and the edited BF16 down projection
by HTTP range, applies the list to the base words, and compares every word
with the edited weights. A pair (i, j) makes new[i] = old[j] XOR 0x8000 and
new[j] = old[i], the exact 90 degree rotation of Rogue (Apache-2.0, see
NOTICE). It downloads a few MiB per expert and no model. It needs the network,
so it is opt-in and no check runs it.

    python3 -B qualification/rotation_parity.py --experts 6
"""
import argparse
import json
import struct
import sys
import urllib.request

EDITED = "italianconcerto/Qwen4-35B-A3B-Rogue-Abliterated"
BASE = "Qwen/Qwen4-35B-A3B"


def fetch(repo, revision, name, start=None, end=None):
    """One file, or its bytes start to end (inclusive), from the Hub."""
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as reply:
        if start is not None and reply.status != 206:
            raise ValueError(f"{url}: the server ignored the byte range")
        return reply.read()


def pairs_by_matrix(edits, experts, width):
    """Group (layer, expert) -> pairs. Expert index `experts` is the shared expert."""
    if isinstance(edits, dict):
        edits = edits["edits"]
    groups, used = {}, set()
    for kind, layer, (i, j), angle in edits:
        if kind != "r" or angle != 90:
            raise ValueError(f"only 90 degree rotations are supported: {kind} {angle}")
        if i == j or (layer, i) in used or (layer, j) in used:
            raise ValueError(f"layer {layer} uses column {i} or {j} twice")
        used.update({(layer, i), (layer, j)})
        routed = experts * width
        owner = lambda c: experts if c >= routed else c // width
        if owner(i) != owner(j):
            raise ValueError(f"layer {layer}: pair {i}, {j} crosses two experts")
        base = owner(i) * width
        groups.setdefault((layer, owner(i)), []).append((i - base, j - base))
    return groups


def rotate(matrix, columns, pairs):
    """The signed permutation on one row-major little-endian BF16 matrix."""
    out = bytearray(matrix)
    for row in range(0, len(matrix), 2 * columns):
        for i, j in pairs:
            a, b = row + 2 * i, row + 2 * j
            out[a], out[a + 1] = matrix[b], matrix[b + 1] ^ 0x80
            out[b], out[b + 1] = matrix[a], matrix[a + 1]
    return bytes(out)


class Repo:
    def __init__(self, repo, revision, get=fetch):
        self.repo, self.revision, self.get = repo, revision, get
        self.index = json.loads(get(repo, revision, "model.safetensors.index.json"))["weight_map"]
        self.headers = {}

    def header(self, tensor):
        shard = self.index[tensor]
        if shard not in self.headers:
            length = struct.unpack("<Q", self.get(self.repo, self.revision, shard, 0, 7))[0]
            if length > 100 << 20:
                raise ValueError(f"{shard}: implausible header length")
            text = self.get(self.repo, self.revision, shard, 8, 7 + length)
            self.headers[shard] = (8 + length, json.loads(text))
        start, header = self.headers[shard]
        return shard, start, header[tensor]

    def matrix(self, tensor, expert):
        """One [hidden, width] BF16 matrix and its width."""
        shard, start, info = self.header(tensor)
        if info["dtype"] != "BF16":
            raise ValueError(f"{tensor} is {info['dtype']}, not BF16")
        hidden, width = info["shape"][-2:]
        size = 2 * hidden * width
        at = start + info["data_offsets"][0] + (size * expert if len(info["shape"]) == 3 else 0)
        data = self.get(self.repo, self.revision, shard, at, at + size - 1)
        if len(data) != size:
            raise ValueError(f"{tensor}: short read")
        return data, width


def sample(groups, count):
    """The busiest experts, one shared expert, and some of median load."""
    order = sorted(groups, key=lambda key: (-len(groups[key]), key))
    experts = max(key[1] for key in groups)
    shared = [key for key in order if key[1] == experts][:1]
    picked = list(dict.fromkeys(order[: count // 2] + shared + order[len(order) // 2 :]))
    return picked[:count]


def check(base, edited, edits, count):
    config = json.loads(base.get(base.repo, base.revision, "config.json"))["text_config"]
    layer_name = "model.language_model.layers.{}.mlp."
    fused = layer_name + "experts.down_proj"
    first = edits["edits"][0] if isinstance(edits, dict) else edits[0]
    _, _, info = base.header(fused.format(first[1]))
    experts, _, width = info["shape"]
    if experts != config["num_experts"]:
        raise ValueError("the header and the config name different expert counts")
    groups = pairs_by_matrix(edits, experts, width)
    rows = []
    for layer, expert in sample(groups, count):
        shared = expert == experts
        name = (
            layer_name.format(layer) + "shared_expert.down_proj.weight"
            if shared
            else fused.format(layer)
        )
        old, columns = base.matrix(name, 0 if shared else expert)
        new, _ = edited.matrix(name, 0 if shared else expert)
        want = rotate(old, columns, groups[layer, expert])
        words = lambda a, b: sum(a[n : n + 2] != b[n : n + 2] for n in range(0, len(a), 2))
        rows.append(
            {
                "layer": layer,
                "expert": "shared" if shared else expert,
                "pairs": len(groups[layer, expert]),
                "words": len(old) // 2,
                "changed": words(old, new),
                "mismatch": words(want, new) if want != new else 0,
            }
        )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--edited", default=EDITED)
    parser.add_argument("--edited-revision", default="main")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--base-revision", default="main")
    parser.add_argument("--list", help="a local list file; default: rogue_edits.json of --edited")
    parser.add_argument("--experts", type=int, default=6, help="number of matrices to compare")
    args = parser.parse_args(argv)
    if args.list:
        with open(args.list, "rb") as file:
            edits = json.load(file)
    else:
        edits = json.loads(fetch(args.edited, args.edited_revision, "rogue_edits.json"))
    rows = check(
        Repo(args.base, args.base_revision),
        Repo(args.edited, args.edited_revision),
        edits,
        args.experts,
    )
    for row in rows:
        print(json.dumps(row))
    return 0 if rows and all(row["mismatch"] == 0 for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
