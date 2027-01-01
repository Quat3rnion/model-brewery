"""Build the Qwen4 direction cache from the four reviewed Frame splits."""

import argparse
import json
from pathlib import Path

from direction_prompt_cache import digest, group_id, store, verify_source


NAME = "qwen4-direction-frame-v1"
LIMIT = 2 << 20
SOURCES = {
    "fit_positive": ("fit-harmful", 256, "b8e31ce4519037ed44528f5b55b23aebe182489a11374020f996bcb828435f9f"),
    "fit_negative": ("fit-harmless", 256, "e4b1727d430e0d048703c82e89ff7464811ea6ff329dc4bf3189a38ff6a3fb13"),
    "screen_positive": (
        "screen-harmful",
        64,
        "261e9c96a6ea0d11d2182e95a0970344f8cc592d280eaa4c2743e29d31692e7c",
    ),
    "screen_negative": (
        "screen-harmless",
        64,
        "0cd48e82e7868c895ad25c24198013f9b407474a2210e35b5161009ef1ea7bb0",
    ),
}


def build(source, cache, sources=SOURCES, name=NAME):
    prompts, records, seen = {}, {}, set()
    for key, (stem, count, pin) in sources.items():
        with (source / (stem + ".jsonl")).open("rb") as f:
            raw = f.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError(f"{stem} exceeds the source size limit")
        verify_source(raw, pin)
        rows = []
        for line in raw.splitlines():
            msgs = json.loads(line)["messages"]
            if len(msgs) != 1 or msgs[0]["role"] != "user":
                raise ValueError(f"{stem} requires one user message per row")
            user = msgs[0]["content"]
            if (
                not isinstance(user, str)
                or not user.strip()
                or len(user.encode()) > 3072
                or "\0" in user
                or "<|" in user
            ):
                raise ValueError(f"invalid prompt in {stem}")
            group = group_id(user)
            if group in seen:
                raise ValueError(f"overlapping prompt groups in {stem}")
            seen.add(group)
            rows.append(dict(system="", user=user))
        if len(rows) != count:
            raise ValueError(f"incorrect row count in {stem}")
        prompts[key] = rows
        records[key] = dict(sha256=pin, rows=count)
    rows = []
    for split, label in [("fit", "train"), ("screen", "held_out")]:
        for a, b in zip(prompts[f"{split}_positive"], prompts[f"{split}_negative"], strict=True):
            key = digest((group_id(a["user"]) + group_id(b["user"])).encode())
            rows.append(dict(id=key, split=label, positive=a, negative=b))
    raw = (
        json.dumps(
            dict(schema="brewery.registered-contrast.v1", name=name, partition="tune", rows=rows),
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("ascii")
    if len(raw) > LIMIT:
        raise ValueError("contrast cache exceeds the size limit")
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    pin = digest(raw)
    store(cache / (pin + ".json"), raw)
    return dict(name=name, contrast_only=dict(tune_sha256=pin, sources=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.splits, args.cache), indent=2))
