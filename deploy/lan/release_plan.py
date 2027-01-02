"""Decide which paths a release controls, and check that nothing else selects code.

Used by release_activation.py. Nothing here talks to systemd or a controller.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import tarfile
import tempfile


# Every variable that selects code or files of one release, and its place in a release.
BINDINGS = {
    "BREWERY_WEB_DIST": "web/dist",
    "BREWERY_DISPATCH": "bin/brewery-dispatch",
    "BREWERY_HF_DISPATCH": "bin/brewery-dispatch",
    "BREWERY_HF_WORKER": "bin/brewery-worker",
    "BREWERY_HF_ENGINE": "bin/brewery-engine",
    "BREWERY_HF_HFR": "bin/hfr",
    "BREWERY_HF_WEIGHT_EDIT": "bin/brewery-weight-edit",
    "BREWERY_HF_WEIGHT_TUNE": "bin/brewery-weight-tune",
    "BREWERY_LOCAL_EDIT_DISPATCH": "bin/brewery-dispatch",
    "BREWERY_LOCAL_EDIT_WORKER": "bin/brewery-worker",
    "BREWERY_LOCAL_EDIT_ENGINE": "bin/brewery-engine",
    "BREWERY_LOCAL_EDIT_HELPER": "bin/brewery-weight-edit",
    "BREWERY_LOCAL_EDIT_TUNER": "bin/brewery-weight-tune",
    "BREWERY_SSH_PROVISION": "bin/brewery-provision",
    "BREWERY_PROVISION_BUNDLE": "bundle",
    "BREWERY_REMOTE_EDITOR_PROVISION": "bin/brewery-editor-provision",
    "BREWERY_REMOTE_EDITOR_PACKAGE": "editor.tar",
    "BREWERY_COMPILED_PROGRAM_PYTHON": "runtime/compiler/.venv/bin/python",
    "BREWERY_COMPILED_PROGRAM_SCRIPT": "tools/compiled_program.py",
}
# Variables that pin the content of another binding.
DIGESTS = {
    "BREWERY_PROVISION_MANIFEST_SHA256": ("BREWERY_PROVISION_BUNDLE", "manifest.json"),
    "BREWERY_REMOTE_EDITOR_PACKAGE_SHA256": ("BREWERY_REMOTE_EDITOR_PACKAGE", None),
}
CONFIG = "BREWERY_DISPATCH_CONFIG"
CHECKED_TREES = ("bin", "web/dist", "tools", "bundle")
SYSTEM = ("/usr", "/bin", "/etc", "/opt", "/dev")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def release_identity(release):
    """Check a release directory. Return its revision and {name: digest}."""
    revision = (release / "REVISION").read_text().strip()
    require(re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision), "REVISION must be a Git commit SHA.")
    checks = {}
    for line in (release / "SHA256SUMS").read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](?:\./)?([A-Za-z0-9_.+/-]+)", line)
        require(match, "Invalid SHA256SUMS line.")
        digest, name = match.groups()
        path = release / name
        require(
            not Path(name).is_absolute()
            and path.resolve(strict=True) == path
            and path.is_relative_to(release)
            and path.is_file()
            and name not in checks,
            "SHA256SUMS entries must name distinct regular files inside the release.",
        )
        require(sha256(path) == digest, f"Checksum does not match: {name}")
        checks[name] = digest
    for tree in CHECKED_TREES:
        for folder, dirs, files in os.walk(release / tree):
            for entry in files + [d for d in dirs if os.path.islink(os.path.join(folder, d))]:
                name = str(Path(folder, entry).relative_to(release))
                require(name in checks, f"File is not listed in SHA256SUMS: {name}")
    for name in ("bin/brewery", "bin/brewery-dispatch", "web/dist/index.html"):
        require(name in checks, f"SHA256SUMS does not list {name}.")
    for name in ("bin/brewery", "bin/brewery-dispatch"):
        meta = (release / name).stat()
        require(
            os.access(release / name, os.X_OK) and meta.st_uid == os.getuid() and not meta.st_mode & 0o022,
            f"{name} must be an executable of this user without group or other write permission.",
        )
    check_editor_package(release, checks)
    return revision, checks


def check_editor_package(release, checks):
    """editor.tar gives editor lanes their worker: it must be this release's."""
    package = release / "editor.tar"
    if not os.path.lexists(package):
        return
    require("editor.tar" in checks, "editor.tar is not listed in SHA256SUMS.")
    with tarfile.open(package, "r:") as tar:
        for name in ("brewery-worker", "brewery-engine"):
            if (pin := checks.get(f"bin/{name}")) is None:
                continue
            member = next((entry for entry in tar.getmembers() if entry.name == name), None)
            require(
                member is not None
                and member.isfile()
                and hashlib.file_digest(tar.extractfile(member), "sha256").hexdigest() == pin,
                f"editor.tar holds other {name} than bin/{name}. Build the package again.",
            )


def _copy_verified(source_path, target_path, expected_sha=None):
    """Copy a release file while hashing it once, then fsync."""
    digest = hashlib.sha256()
    with open(source_path, "rb") as reader, open(target_path, "wb") as writer:
        while chunk := reader.read(1 << 20):
            digest.update(chunk)
            writer.write(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    actual = digest.hexdigest()
    if expected_sha is not None:
        require(actual == expected_sha, f"The copy differs from the release: {target_path.name}")
    return actual


def install(source, destination, checks, *, verified_source=False):
    """Copy the listed files to a new release directory, verifying each copy once.

    A release directory is written once. An existing one must hold the same files.
    """
    if source == destination:
        if not verified_source:
            require(
                release_identity(destination)[1] == checks,
                f"{destination} holds other files. Do not change an installed release: build a new revision.",
            )
        return
    if not destination.exists():
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".install-", dir=destination.parent))
        try:
            for name in (*checks, "REVISION", "SHA256SUMS"):
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                _copy_verified(source / name, target, checks.get(name))
                target.chmod(0o500 if os.access(source / name, os.X_OK) else 0o400)
            stage.rename(destination)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return
    require(
        release_identity(destination)[1] == checks,
        f"{destination} holds other files. Do not change an installed release: build a new revision.",
    )


def has(checks, name):
    return name in checks or any(entry.startswith(name + "/") for entry in checks)


def within(path, root):
    return path == root or path.startswith(root.rstrip("/") + "/")


def release_root(path):
    """The release directory that contains path, or None."""
    for folder in (Path(path), *Path(path).parents):
        if folder.parent.name == "releases" and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", folder.name):
            return str(folder)
        try:
            if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", (folder / "REVISION").read_text().strip()):
                return str(folder)
        except (OSError, UnicodeDecodeError):
            pass
    return None


class Places:
    """Where a path that the new process uses is allowed to be."""

    def __init__(self, release, install_root, stable):
        self.release, self.install_root = str(release), str(install_root)
        self.stable = [os.path.normpath(path) for path in stable]

    def problem(self, path):
        # Check the name and the target: a link in a stable place can lead elsewhere.
        for form in (os.path.normpath(path), os.path.realpath(path)):
            if within(form, self.release) or any(within(form, root) for root in SYSTEM):
                continue
            if within(form, self.install_root) or release_root(form):
                return "it is in another release"
            if not any(within(form, root) for root in self.stable):
                return "it is not in the release or in a stable directory"
        return None


class Planner:
    def __init__(self, places, checks, rebinds, sets, source=None):
        self.places, self.checks, self.sets, self.source = places, checks, sets, source
        self.rebinds = sorted(rebinds, key=lambda pair: -len(pair[0]))
        self.refusals = []

    def release_path(self, name):
        return f"{self.places.release}/{name}"

    def read(self, path):
        """Read a file. Before the copy, a file of the new release is in the source."""
        if self.source and within(path, self.places.release):
            path = Path(self.source, os.path.relpath(path, self.places.release))
        return json.loads(Path(path).read_text())

    def exists(self, path):
        """Whether a path will exist. The release can be not yet installed."""
        if within(path, self.places.release):
            name = os.path.relpath(path, self.places.release)
            return name == "." or name == "activation" or has(self.checks, name)
        return os.path.exists(path)

    def moved(self, path, *, program=False):
        """The new name for a path that must not stay, or None."""
        for old, new in self.rebinds:
            if within(path, old):
                return new + path[len(old.rstrip("/")) :]
        root = release_root(path)
        if root and has(self.checks, name := os.path.relpath(path, root)):
            return self.release_path(name)
        if program and has(self.checks, name := f"bin/{os.path.basename(path)}"):
            return self.release_path(name)
        return None

    def keep(self, label, path, *, program=False):
        """Return path or its replacement. Record a refusal when neither is allowed."""
        if any(within(path, old) for old, _ in self.rebinds):
            path = self.moved(path)
            if not self.exists(path):
                self.refusals.append(f"{label}: {path}: --rebind names a path that does not exist.")
        elif reason := self.places.problem(path):
            replacement = self.moved(path, program=program)
            if replacement is None:
                self.refusals.append(f"{label}: {path}: {reason}.")
                return path
            path = replacement
        if reason := self.places.problem(path):
            self.refusals.append(f"{label}: {path}: {reason}.")
        return path

    def walk(self, label, value, *, key=""):
        if isinstance(value, dict):
            return {k: self.walk(label, v, key=k) for k, v in value.items()}
        if isinstance(value, list):
            return [self.walk(label, v, key=key) for v in value]
        if isinstance(value, str) and value.startswith("/"):
            return self.keep(f"{label} {key}", value, program=key in ("worker", "engine"))
        return value

    def environment(self, current, drops):
        """The environment of the new process, and the part that the release sets."""
        bound = {}
        for name, place in BINDINGS.items():
            if name in self.sets or name in drops:
                continue
            if has(self.checks, place):
                bound[name] = self.release_path(place)
            elif current.get(name):
                self.refusals.append(
                    f"{name}: the release has no {place}. Add it to the release, "
                    f"pass --set {name}=PATH, or pass --drop {name} to turn it off."
                )
                bound[name] = current[name]
        for name, value in self.sets.items():
            if not self.exists(value):
                self.refusals.append(f"{name}: {value}: --set names a path that does not exist.")
        bound.update(self.sets)
        for name, (source, inner) in DIGESTS.items():
            if name in self.sets or source not in bound:
                continue
            path = bound[source] + (f"/{inner}" if inner else "")
            relative = os.path.relpath(path, self.places.release)
            try:
                bound[name] = self.checks.get(relative) or sha256(path)
            except OSError:
                self.refusals.append(f"{name}: cannot read {path}.")
        final = {k: v for k, v in current.items() if k not in drops} | bound
        for name, value in final.items():
            if (
                name.startswith("BREWERY_")
                and value.startswith("/")
                and name != CONFIG
                and (reason := self.places.problem(value))
            ):
                if not any(line.startswith(f"{name}:") for line in self.refusals):
                    self.refusals.append(f"{name}: {value}: {reason}.")
        return final, bound

    def dispatch_config(self, source, directory):
        """Rebind local worker entries. Return the path to use and the files to write."""
        files = {}
        config = self.read(source)
        for host, entry in config.get("hosts", {}).items():
            if entry.get("local") is True:
                for key, program in (("worker", True), ("config", False)):
                    if key not in entry:
                        continue
                    path = entry[key]
                    if key == "config":
                        entry[key] = self.worker_config(host, path, directory, files)
                    else:
                        entry[key] = self.keep(f"host {host} {key}", path, program=program)
            for key, value in entry.items():
                # remote_* paths are on the worker host, not here.
                if key not in ("worker", "config") and not key.startswith("remote_"):
                    entry[key] = self.walk(f"host {host}", value, key=key)
        unchanged = config == self.read(source)
        if unchanged and not self.places.problem(source):
            return source, files
        files[f"{directory}/dispatch.json"] = config
        return f"{directory}/dispatch.json", files

    def worker_config(self, host, path, directory, files):
        """A worker configuration that names old code is copied and rebound."""
        source = path
        for old, new in self.rebinds:
            if within(path, old):
                source = new + path[len(old.rstrip("/")) :]
                break
        try:
            config = self.read(source)
        except (OSError, ValueError):
            self.refusals.append(f"host {host} config: cannot read {source}.")
            return path
        changed = self.walk(f"host {host} config", json.loads(json.dumps(config)))
        relative = os.path.relpath(source, release_root(source)) if release_root(source) else None
        if changed == config and not self.places.problem(source):
            return source
        if changed == config and relative and has(self.checks, relative):
            return self.release_path(relative)
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", host), f"Invalid host ID: {host}")
        files[f"{directory}/worker-{host}.json"] = changed
        return f"{directory}/worker-{host}.json"


def environment_lines(text):
    """Parse an EnvironmentFile."""
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if line and line[0] not in "#;" and "=" in line:
            name, _, value = line.partition("=")
            if value[:1] in ("'", '"') and value[-1:] == value[:1]:
                value = value[1:-1]
            values[name.strip()] = value
    return values


def quote(name, value):
    value = f"{name}={value}".replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    return f'"{value}"'


def superseded(text, replaced, read_env, stable):
    """Whether a drop-in selects the release, and the lines that must survive it.

    Returns (False, ..) for a drop-in that stays in place.
    """
    section, moves, names, kept, problems = "", False, [], {}, []
    for raw in text.replace("\\\n", " ").splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("["):
            section = line
            continue
        key, _, value = (part.strip() for part in line.partition("="))
        if key in ("ExecStart", "WorkingDirectory") and section == "[Service]":
            moves = True
        elif key == "Environment" and section == "[Service]":
            for item in shlex.split(value):
                name = item.partition("=")[0]
                if name in replaced:
                    moves = True
                elif name not in names:
                    names.append(name)
        elif key == "EnvironmentFile" and section == "[Service]" and value:
            path = value.removeprefix("-")
            found = read_env(path)
            if found.keys() & replaced:
                moves = True
                if found.keys() - replaced:
                    problems.append(f"{path} mixes release and host settings. Split the file.")
            elif reason := stable(path):
                problems.append(f"{path}: {reason}.")
            else:
                kept.setdefault(section, []).append(line)
        else:
            kept.setdefault(section, []).append(line)
    return moves, names, kept, problems
