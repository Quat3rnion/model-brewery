#!/usr/bin/env python3
"""Verify resolved npm package licenses in web/package-lock.json.

Accepts SPDX license IDs listed in deny.toml ([licenses].allow) plus the
web-specific allowances in ci/npm-licenses.json. Licenses under dev_allow are
accepted only for packages marked `"dev": true` in the lockfile.
"""

import argparse
import json
from pathlib import Path
import re
import sys
import tomllib

TOKEN_RE = re.compile(r"\(|\)|\bAND\b|\bOR\b|[A-Za-z0-9.+-]+")


def tokenize(expression):
    tokens = TOKEN_RE.findall(expression)
    if not tokens:
        raise ValueError(f"empty SPDX expression: {expression!r}")
    rebuilt = "".join(tokens)
    stripped = re.sub(r"\s+", "", expression)
    if rebuilt != stripped:
        raise ValueError(f"unsupported SPDX syntax: {expression!r}")
    return tokens


def spdx_allowed(expression, allowed):
    """Evaluate a simple SPDX expression (IDs, parentheses, AND, OR)."""
    tokens = tokenize(expression)
    pos = 0

    def parse_or():
        nonlocal pos
        left = parse_and()
        while pos < len(tokens) and tokens[pos] == "OR":
            pos += 1
            right = parse_and()
            left = left or right
        return left

    def parse_and():
        nonlocal pos
        left = parse_atom()
        while pos < len(tokens) and tokens[pos] == "AND":
            pos += 1
            right = parse_atom()
            left = left and right
        return left

    def parse_atom():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"unexpected end of SPDX expression: {expression!r}")
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            val = parse_or()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError(f"unclosed '(' in SPDX expression: {expression!r}")
            pos += 1
            return val
        if tok in (")", "AND", "OR"):
            raise ValueError(f"unexpected token {tok!r} in SPDX expression: {expression!r}")
        pos += 1
        return tok in allowed

    result = parse_or()
    if pos != len(tokens):
        raise ValueError(f"trailing tokens in SPDX expression: {expression!r}")
    return result


def check(lockfile_data, allow, dev_allow):
    packages = lockfile_data.get("packages")
    if not isinstance(packages, dict):
        raise ValueError("lockfile has no packages table")
    failures = []
    checked = 0
    for path, meta in sorted(packages.items()):
        if not path:
            continue
        checked += 1
        if not isinstance(meta, dict):
            failures.append(f"{path}: invalid package entry")
            continue
        raw_license = meta.get("license")
        if not isinstance(raw_license, str) or not raw_license.strip():
            failures.append(f"{path} ({meta.get('version', '?')}): missing license")
            continue
        is_dev = bool(meta.get("dev"))
        permitted = allow | dev_allow if is_dev else allow
        try:
            ok = spdx_allowed(raw_license.strip(), permitted)
        except ValueError as error:
            failures.append(f"{path} ({meta.get('version', '?')}): {error}")
            continue
        if not ok:
            scope = "dev" if is_dev else "production"
            failures.append(
                f"{path} ({meta.get('version', '?')}, {scope}): disallowed license {raw_license!r}"
            )
    return checked, failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lockfile", type=Path, default=Path("web/package-lock.json"))
    parser.add_argument("--deny", type=Path, default=Path("deny.toml"))
    parser.add_argument("--policy", type=Path, default=Path("ci/npm-licenses.json"))
    args = parser.parse_args(argv)
    try:
        deny = tomllib.loads(args.deny.read_text())
        policy = json.loads(args.policy.read_text())
        allow = set(deny["licenses"]["allow"]) | set(policy.get("allow", []))
        dev_allow = set(policy.get("dev_allow", {}).keys())
        lock = json.loads(args.lockfile.read_text())
        checked, failures = check(lock, allow, dev_allow)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"npm license check failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    if failures:
        for failure in failures:
            print(failure, file=sys.stderr)
        return 1
    print(f"npm licenses ok: checked {checked} npm packages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
