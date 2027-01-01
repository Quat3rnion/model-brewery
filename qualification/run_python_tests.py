#!/usr/bin/env python3
"""Run every Python test file in ci/, qualification/, tools/ and deploy/lan/.

Each file runs in its own process. A file that needs a third-party package, a
program or a host artifact is listed in NEEDS. It is reported as SKIP with the
missing item when the host does not have it. A file that is not listed must run
and pass with the standard library only.

In CI (the CI environment variable is set), a skipped file that
ci/python-skips.txt does not name fails the run.
"""

import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = ("ci", "qualification", "tools", "tools/heretic", "deploy/lan")

# Python module names, "program:NAME", "env:NAME", or "manual:REASON". A file
# that needs "pytest" runs under pytest, because its tests are pytest functions.
TOKENIZED_GGUF = ("numpy", "gguf")  # gguf-py from the pinned llama.cpp commit
NEEDS = {
    "deploy/lan/test_gateway.py": ("program:caddy", "program:openssl"),
    "qualification/test_acceptance_gates.py": ("numpy",),
    "qualification/test_agention_gyro_ref.py": ("pytest",),
    "qualification/test_ggml_in_hgn.py": TOKENIZED_GGUF,
    "qualification/test_hgn_in_gguf.py": ("env:BREWERY_HGN_IN_GGUF_BIN",),
    "qualification/test_hgn_trace_parity.py": ("torch",),
    "qualification/test_hy4_gate.py": (
        "manual:a script, not a unittest; run it with built controller, worker and codec binaries",
    ),
    "qualification/test_inspect_arrays.py": ("numpy",),
    "qualification/test_inspect_native.py": ("numpy",),
    "qualification/test_portable_inspect.py": ("numpy",),
    "qualification/test_qwen4_hgn.py": ("numpy",),
    "qualification/test_qwen4_hgn_mtp.py": ("numpy",),
    "qualification/test_weight_edit.py": TOKENIZED_GGUF,
    "qualification/test_weight_impact.py": TOKENIZED_GGUF,
    "qualification/test_weight_safetensors.py": TOKENIZED_GGUF,
    "qualification/test_weight_tune.py": TOKENIZED_GGUF,
    "tools/heretic/test_run.py": ("torch", "optuna", "tomli_w"),
    "tools/qsa_train_test.py": ("torch",),
    "tools/test_compiled_program.py": ("haiku",),
    "tools/test_hgn_trace.py": ("torch", "tokenizers"),
    "tools/test_interp_benchmark.py": ("numpy", "haiku"),
    "tools/test_train_crosscoder.py": ("torch",),
    "tools/test_train_sae.py": ("torch",),
}


def missing(need):
    kind, _, name = need.partition(":")
    if kind == "manual":
        return name
    if kind == "program":
        # CADDY=/path overrides the lookup, as test_gateway.py does.
        found = shutil.which(os.environ.get(name.upper(), name))
        return None if found else f"program {name}"
    if kind == "env":
        return None if os.environ.get(name) else f"environment {name}"
    return None if importlib.util.find_spec(need) else f"Python package {need}"


def unexpected_skips(skipped, environ):
    """The skipped files that CI does not expect. Empty outside CI."""
    if not environ.get("CI"):
        return []
    lines = (ROOT / "ci/python-skips.txt").read_text().splitlines()
    expected = {line.strip() for line in lines if line.strip() and not line.startswith("#")}
    return sorted(set(skipped) - expected)


def test_files():
    found = set()
    for directory in DIRECTORIES:
        found.update((ROOT / directory).glob("test*.py"))
        found.update((ROOT / directory).glob("*_test.py"))
    return sorted(str(path.relative_to(ROOT)) for path in found)


def main():
    files = test_files()
    unknown = sorted(set(NEEDS) - set(files))
    if unknown:
        sys.exit(f"NEEDS names files that do not exist: {unknown}")
    failed, skipped, total = [], [], 0
    for name in files:
        lacking = [reason for need in NEEDS.get(name, ()) if (reason := missing(need))]
        if lacking:
            skipped.append(name)
            print(f"SKIP {name}: needs {', '.join(lacking)}", flush=True)
            continue
        path = ROOT / name
        pytest = "pytest" in NEEDS.get(name, ())
        command = (
            ["pytest", "-q", "-rs", "-p", "no:cacheprovider", path.name]
            if pytest
            else ["unittest", "-v", path.stem]
        )
        done = subprocess.run(
            [sys.executable, "-B", "-m", *command],
            cwd=path.parent,
            env={
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": os.pathsep.join((str(path.parent), str(ROOT))),
            },
            capture_output=True,
            text=True,
            timeout=900,
        )
        if pytest:
            count = sum(int(n) for n in re.findall(r"(\d+) (?:passed|failed|skipped)", done.stdout))
            reasons = re.findall(r"^SKIPPED \[\d+\] \S+ (.*)$", done.stdout, re.MULTILINE)
        else:
            ran = re.search(r"^Ran (\d+) tests?", done.stderr, re.MULTILINE)
            count = int(ran[1]) if ran else 0
            reasons = re.findall(r" skipped (['\"].*)$", done.stderr, re.MULTILINE)
        total += count
        # A file that collects nothing proves nothing.
        ok = done.returncode == 0 and count > 0
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {count} tests", flush=True)
        for reason in sorted(set(reasons)):
            print(f"     skipped inside: {reason}")
        if not ok:
            failed.append(name)
            print(done.stdout[-4000:], done.stderr[-12000:], sep="\n")
    print(
        f"\n{total} tests in {len(files) - len(skipped)} files; "
        f"{len(skipped)} files skipped; {len(failed)} files failed"
    )
    unexpected = unexpected_skips(skipped, os.environ)
    for name in unexpected:
        print(f"unexpected skip in CI: {name} (see ci/python-skips.txt)")
    sys.exit(1 if failed or unexpected else 0)


if __name__ == "__main__":
    main()
