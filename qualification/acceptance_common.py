"""Gate helpers shared by the qualification scripts.

A gate must still run under `python -O`, must not leave the report of an earlier
run beside a new failure, and must not trust a manifest it did not pin.
"""

import hashlib
import os
import struct
import subprocess

# SHA-256 of each pinned runtime manifest. A script that trusts a manifest
# stored beside the files it lists proves nothing about those files.
MANIFESTS = {
    "lanternfish-0ea30b3.libs.sha256":
        "037781db1877dd21d9d09d9efd81780c1b611c4c2465bb5803a0bc423413e5c6",
    "lanternfish-1bcb466":
        "abd498da542c6375d1713a39178e60ba487108a743eaa6f718aab959cde5b3d0",
    "lanternfish-d842085":
        "b675f630d4993d37b80002266814adccf5a70fb14e0443854ff47a5c4b9581e3",
    "lanternfish-x3-fa0e8c5":
        "a6b0816755e6030d22fdce0a140911a3e0d64b407bac6043289a5f090ae85eb6",
    "lanternfish-x4c-e0fd1b7":
        "9d82395374092c9794389c6833e0d8389230e87fc4e4c4c8c4de150082cef8dd",
}
BINARIES = ("brewery", "brewery-dispatch", "brewery-engine", "brewery-worker")


def require(condition, message="check failed"):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def new_evidence(path):
    """Create an evidence directory. An old report must never look like this run's."""
    require(not path.exists(), f"use a new evidence directory: {path} exists")
    path.mkdir(mode=0o700, parents=True)


def check_manifest(manifest, pin=None):
    """Check the manifest against its pin, then every file it lists."""
    name = manifest.parent.name if manifest.name == "SHA256SUMS" else manifest.name
    require(sha(manifest) == (pin or MANIFESTS[name]), f"runtime manifest pin mismatch: {manifest}")
    subprocess.run(["sha256sum", "--check", "--quiet", manifest.name],
                   cwd=manifest.parent, check=True)


def binary_hashes(bins):
    """Identify the binaries under test. A git commit does not do that."""
    return {name: sha(bins / name) for name in BINARIES}


def clean_env(home, **settings):
    """A test stack must not inherit the caller's live BREWERY_* settings."""
    env = {name: os.environ[name] for name in ("PATH", "TMPDIR") if name in os.environ}
    return env | {"HOME": str(home)} | {name: str(value) for name, value in settings.items()}


def stop(process, timeout=10):
    """Terminate, then kill, so cleanup never hides the real failure."""
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def bf16(value):
    """Round one double to BF16 bits, ties to even, as the worker does."""
    if value == 0:
        return (struct.unpack("<Q", struct.pack("<d", value))[0] >> 48) & 0x8000
    absolute = abs(value)
    exponent = max(int(struct.unpack("<Q", struct.pack("<d", absolute))[0] >> 52) - 1023, -126)
    bits = ((exponent + 126) << 7) + round(absolute * 2.0 ** (7 - exponent))
    require(bits < 0x7F80, "value exceeds finite BF16 range")
    return bits | (0x8000 if value < 0 else 0)
