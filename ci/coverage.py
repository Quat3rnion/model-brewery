#!/usr/bin/env python3
"""Compare the coverage reports with the floors of coverage-policy.json.

The Rust report is the output of `cargo llvm-cov report --json --summary-only`;
each crate is one area. The web report is the coverage-summary.json of Vitest.
A missing report, an area without lines or branches, an area without a floor
and a value below its floor all fail.
"""

import argparse
import json
from pathlib import Path
import sys
import tomllib


def workspace_crates(root):
    """Return rust/<crate-dir> names for Cargo workspace members under root."""
    manifest = root / "Cargo.toml"
    if not manifest.is_file():
        return set()
    data = tomllib.loads(manifest.read_text())
    members = data.get("workspace", {}).get("members", [])
    crates = set()
    for pattern in members:
        for path in sorted(root.glob(pattern)):
            if (path / "Cargo.toml").is_file():
                parts = path.relative_to(root).parts
                crates.add(f"rust/{parts[1] if parts[0] == 'crates' else parts[0]}")
    return crates


def rust_areas(report, root):
    areas = {}
    for entry in report["data"][0]["files"]:
        parts = Path(entry["filename"]).relative_to(root).parts
        name = f"rust/{parts[1] if parts[0] == 'crates' else parts[0]}"
        total = areas.setdefault(name, {"lines": [0, 0]})["lines"]
        total[0] += entry["summary"]["lines"]["covered"]
        total[1] += entry["summary"]["lines"]["count"]
    return areas


def web_areas(report):
    return {
        "web": {
            metric: [report["total"][metric]["covered"], report["total"][metric]["total"]]
            for metric in ("lines", "branches")
        }
    }


def check(floors, areas, expected_crates=None):
    """Return the output lines and the failures."""
    lines, failures = [], []
    if expected_crates:
        for name in sorted(expected_crates - set(areas)):
            failures.append(f"{name}: workspace crate missing from coverage report")
    for name in sorted(set(areas) - set(floors)):
        failures.append(f"{name}: no floor in the policy")
    for name, limits in sorted(floors.items()):
        for metric, floor in limits.items():
            covered, total = areas.get(name, {}).get(metric, (0, 0))
            if not total:
                failures.append(f"{name}: the report has no {metric}")
                continue
            percent = 100 * covered / total
            text = f"{name} {metric}: {percent:.2f}% ({covered}/{total}), floor {floor}%"
            lines.append(text)
            if percent < floor:
                failures.append(f"below the floor: {text}")
    return lines, failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--rust", type=Path, required=True, help="cargo llvm-cov JSON")
    parser.add_argument("--web", type=Path, required=True, help="coverage-summary.json")
    args = parser.parse_args(argv)
    try:
        policy = json.loads(args.policy.read_text())
        root = args.policy.resolve().parent
        areas = rust_areas(json.loads(args.rust.read_text()), root)
        areas.update(web_areas(json.loads(args.web.read_text())))
        lines, failures = check(policy["floors"], areas, workspace_crates(root))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        print(f"coverage check failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    goal = ", ".join(f"{value}% {metric}" for metric, value in policy["goal"].items())
    print(*lines, f"goal: {goal}", sep="\n")
    for failure in failures:
        print(failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
