#!/usr/bin/env python3
"""Build a release tree and a tarball from a clean Git checkout.

    deploy/package.py build --output DIR
        The portable release. It does not contain the CPU weight runtime.
    deploy/package.py build --output DIR --runtime \\
            --gguf-python GGUF_PY --dependency-sha256 SHA256
        A release for this host, with the weight runtime and editor.tar.
    deploy/package.py add-runtime RELEASE
        On the host that runs a portable release: build its weight runtime and
        editor.tar. It is in the release itself, so it needs no Git checkout.

The weight runtime copies NumPy and PyYAML of the host's /usr/bin/python3, so
it works only with the Python version that built it.
"""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (
    "brewery-controller",
    "brewery-worker",
    "brewery-engine",
    "brewery-live-daemon",
)
BINARIES = (
    "brewery",
    "brewery-dispatch",
    "brewery-worker",
    "brewery-engine",
    "brewery-live-daemon",
)
PROVISION = ("brewery-provision", "brewery-editor-provision")
RUNTIME = "bin/brewery-weight-runtime"
UNLISTED = ("REVISION", "SHA256SUMS")
TARGETS = {
    "x86_64": ("x86_64-unknown-linux-gnu", 62),
    "aarch64": ("aarch64-unknown-linux-gnu", 183),
}
TRIPLE_TO_ARCH = {triple: arch for arch, (triple, _) in TARGETS.items()}
# gguf-py of this llama.cpp commit. .github/workflows/web.yml tests with it.
GGUF_REPOSITORY = "https://github.com/ggml-org/llama.cpp"
GGUF_COMMIT = "184f6536024668e8908ab8c86033d56708e62b40"
PYTHON = "/usr/bin/python3"
# Files of the source tree that the release holds, besides tools/.
FILES = {
    "LICENSE": "LICENSE",
    "NOTICE": "NOTICE",
    "INSTALL.md": "INSTALL.md",
    "deploy/package.py": "deploy/package.py",
    "deploy/lan/release_activation.py": "deploy/lan/release_activation.py",
    "deploy/lan/release_plan.py": "deploy/lan/release_plan.py",
    # SHA256SUMS names cannot hold "@".
    "deploy/lan/model-brewery-failure@.service": "deploy/lan/model-brewery-failure.service.in",
    "deploy/live-daemon/model-brewery-live-daemon.service": "deploy/live-daemon/model-brewery-live-daemon.service",
    "deploy/live-daemon/install.py": "deploy/live-daemon/install.py",
}


def require(condition, message):
    if not condition:
        sys.exit(f"package: {message}")


def run(command, **options):
    print("+", " ".join(map(str, command)), file=sys.stderr, flush=True)
    subprocess.run(command, check=True, **options)


def output(command, **options):
    return subprocess.run(command, check=True, capture_output=True, text=True, **options).stdout.strip()


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def files_of(root):
    """The relative names of all files, in byte order."""
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if not path.is_dir())


def source_identity(root):
    """The revision and commit time. A tree with changes has no revision."""
    require(
        not output(["git", "-C", root, "status", "--porcelain", "--untracked-files=all"]),
        "the tree has changes. Commit them or remove them first.",
    )
    revision = output(["git", "-C", root, "rev-parse", "HEAD"])
    return revision, int(output(["git", "-C", root, "log", "-1", "--format=%ct"]))


def check_binary(path, line):
    found = output([path, "--version"], env={})
    require(found == line, f"{path.name} reports '{found}', not '{line}'. It is not this source.")


def resolve_target(target_triple, host_machine=None):
    """Return (arch, triple, elf_machine, is_cross) for a supported Linux target."""
    host = host_machine or os.uname().machine
    if target_triple is None:
        require(
            host in TARGETS,
            f"unsupported release architecture: {host} (supported: {', '.join(sorted(TARGETS))}).",
        )
        triple, machine = TARGETS[host]
        return host, triple, machine, False
    require(
        target_triple in TRIPLE_TO_ARCH,
        f"unsupported release target: {target_triple} (supported: {', '.join(sorted(TRIPLE_TO_ARCH))}).",
    )
    arch = TRIPLE_TO_ARCH[target_triple]
    triple, machine = TARGETS[arch]
    return arch, triple, machine, arch != host


def check_elf_arch(path, expected_machine):
    """Verify the 64-bit little-endian ELF header matches the expected e_machine."""
    header = path.read_bytes()[:20]
    require(
        len(header) >= 20 and header[:4] == b"\x7fELF" and header[4] == 2 and header[5] == 1,
        f"{path.name} is not a 64-bit little-endian ELF binary.",
    )
    found = int.from_bytes(header[18:20], "little")
    require(
        found == expected_machine,
        f"{path.name} has ELF machine {found}, expected {expected_machine}.",
    )


def check_no_local_names(tree, names):
    needles = [name.encode() for name in names]
    for name in files_of(tree):
        data = (tree / name).read_bytes()
        for needle in needles:
            require(needle not in data, f"{name} contains the local name '{needle.decode()}'.")


def local_names(source, target, cargo_home):
    # One component, such as /root, is a system name that any binary can hold.
    names = {str(path) for path in (source, target, cargo_home, Path.home()) if len(path.parts) > 2}
    host = socket.gethostname()
    if len(host) > 3 and host != "localhost":
        names.add(host)
    return sorted(names)


def write_checksums(tree):
    text = "".join(f"{sha256(tree / name)}  {name}\n" for name in files_of(tree) if name not in UNLISTED)
    temporary = tree / ".SHA256SUMS.new"
    temporary.write_text(text)
    temporary.replace(tree / "SHA256SUMS")


def verify_checksums(tree):
    listed = dict(line.split("  ", 1)[::-1] for line in (tree / "SHA256SUMS").read_text().splitlines())
    for name in files_of(tree):
        require(name in UNLISTED or name in listed, f"SHA256SUMS does not list {name}.")
    for name, digest in listed.items():
        require((tree / name).is_file() and sha256(tree / name) == digest, f"checksum does not match: {name}")


def write_tarball(tree, destination, top, epoch):
    """Sorted names, one time, owner 0: the same files give the same bytes."""
    entries = sorted([(path.relative_to(tree).as_posix(), path) for path in tree.rglob("*")])
    with (
        open(destination, "xb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed,
        tarfile.open(fileobj=packed, mode="w|", format=tarfile.GNU_FORMAT) as tar,
    ):
        for name, path in [("", tree), *entries]:
            info = tarfile.TarInfo(f"{top}/{name}".rstrip("/"))
            info.mtime = epoch
            require(not path.is_symlink(), f"a release holds no symlink: {name}")
            if path.is_dir():
                info.type, info.mode = tarfile.DIRTYPE, 0o755
                tar.addfile(info)
                continue
            info.mode = 0o755 if path.stat().st_mode & 0o100 else 0o644
            info.size = path.stat().st_size
            with path.open("rb") as file:
                tar.addfile(info, file)


def copy(source, destination, executable=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if executable is None:
        executable = os.access(source, os.X_OK)
    destination.chmod(0o755 if executable else 0o644)


def build_binaries(source, revision, version, target_triple, elf_machine, is_cross):
    """Build the five binaries from this source, with no local path in them."""
    metadata = json.loads(
        output(
            [
                "cargo",
                "metadata",
                "--format-version",
                "1",
                "--locked",
                "--filter-platform",
                target_triple,
            ],
            cwd=source,
        )
    )
    target = Path(metadata["target_directory"])
    cargo_home = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
    sysroot = output(["rustc", "--print", "sysroot"], cwd=source)
    # The last match wins: the more exact prefixes come last.
    remap = [
        (Path.home(), "/home"),
        (sysroot, "/sysroot"),
        (cargo_home, "/cargo"),
        (target, "/target"),
        (source, "/model-brewery"),
    ]
    prefix_maps = " ".join(f"-ffile-prefix-map={old}={new}" for old, new in remap)
    env = {
        **os.environ,
        "BREWERY_BUILD_REVISION": revision,
        "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(f"--remap-path-prefix={old}={new}" for old, new in remap),
        "CFLAGS": prefix_maps,
        "CXXFLAGS": prefix_maps,
    }
    members = [row["name"] for row in metadata["packages"] if row["id"] in metadata["workspace_members"]]
    target_args = ["--target", target_triple] if is_cross else []
    release_dir = (target / target_triple / "release") if is_cross else (target / "release")
    # A target directory that another checkout used can hold newer, other objects.
    run(
        ["cargo", "clean", "--release", *target_args, *(arg for name in members for arg in ("-p", name))],
        cwd=source,
        env=env,
    )
    run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            *target_args,
            *(arg for name in PACKAGES for arg in ("-p", name)),
        ],
        cwd=source,
        env=env,
    )
    for name in BINARIES:
        binary = release_dir / name
        require(
            f"{source}/" in binary.with_name(f"{name}.d").read_text(), f"{name} was not built from {source}."
        )
        check_elf_arch(binary, elf_machine)
        if not is_cross:
            check_binary(binary, f"{name} {version} ({revision})")
    return metadata, target, release_dir, cargo_home


def build_web(source, scratch):
    """Build web/dist. Return the npm packages that are in it."""
    bundled = scratch / "bundled.json"
    env = {**os.environ, "BREWERY_BUNDLED_PACKAGES": str(bundled)}
    run(["npm", "--prefix", source / "web", "ci"], env=env)
    run(["npm", "--prefix", source / "web", "run", "build"], env=env)
    return json.loads(bundled.read_text())


def npm_packages(modules, names):
    """(name, version, license, license text) of each package of the web bundle."""
    rows = []
    for name in names:
        folder = modules / name
        meta = json.loads((folder / "package.json").read_text())
        texts = [
            path.read_text().strip()
            for path in sorted(folder.iterdir())
            if path.is_file() and path.name.lower().startswith(("license", "licence", "copying"))
        ]
        require(texts and meta.get("license"), f"the npm package {name} has no license text.")
        rows.append((name, meta["version"], meta["license"], "\n\n".join(texts)))
    return rows


def third_party(source, scratch, npm):
    about = scratch / "rust.txt"
    tool = output([source / "ci/tool.sh", "cargo-about"])
    # --frozen reads only local files, so the crates of every target must be there.
    run(["cargo", "fetch", "--locked"], cwd=source)
    run([tool, "generate", "--workspace", "--frozen", "--fail", "-o", about, "deploy/about.hbs"], cwd=source)
    text = about.read_text().rstrip() + "\n\nnpm packages in the web page\n============================\n"
    for name, version, license_, body in npm:
        text += f"\n{'-' * 79}\n{name} {version} ({license_})\n\n{body}\n"
    return text


def rust_components(metadata, source):
    """The crates that the release binaries link, from the locked graph."""
    packages = {row["id"]: row for row in metadata["packages"]}
    nodes = {row["id"]: row for row in metadata["resolve"]["nodes"]}
    todo = [
        key
        for key, row in packages.items()
        if row["name"] in PACKAGES and key in metadata["workspace_members"]
    ]
    seen = set()
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        todo += [
            dep["pkg"] for dep in nodes[key]["deps"] if any(kind["kind"] is None for kind in dep["dep_kinds"])
        ]
    locked = re.findall(
        r'name = "([^"]+)"\nversion = "([^"]+)"\nsource = "[^"]+"\nchecksum = "([0-9a-f]{64})"',
        (source / "Cargo.lock").read_text(),
    )
    checksums = {(name, version): digest for name, version, digest in locked}
    rows = []
    for key in seen:
        row = packages[key]
        name, version = row["name"], row["version"]
        item = component("cargo", name, version, row["license"])
        if (name, version) in checksums:
            item["hashes"] = [{"alg": "SHA-256", "content": checksums[name, version]}]
        rows.append(item)
    return rows


def component(kind, name, version, license_):
    purl = f"pkg:{kind}/{name.replace('@', '%40')}@{version}"
    row = {"type": "library", "bom-ref": purl, "name": name, "version": version, "purl": purl}
    if license_:
        row["licenses"] = [{"expression": license_.replace("/", " OR ")}]
    return row


def sbom(version, revision, components):
    return (
        json.dumps(
            {
                "bomFormat": "CycloneDX",
                "specVersion": "1.5",
                "version": 1,
                "metadata": {
                    "component": {
                        "type": "application",
                        "bom-ref": "model-brewery",
                        "name": "model-brewery",
                        "version": version,
                        "licenses": [{"expression": "Apache-2.0"}],
                        "properties": [{"name": "git:revision", "value": revision}],
                    }
                },
                "components": sorted(components, key=lambda row: row["purl"]),
            },
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )


def gguf_source():
    """gguf-py of the pinned commit. Git checks the content against the commit ID."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "model-brewery-check"
    folder = cache / f"gguf-{GGUF_COMMIT}"
    if not (folder / "gguf-py/gguf").is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(dir=cache))
        for command in (
            ["init", "-q"],
            ["fetch", "-q", "--depth", "1", "--filter=blob:none", GGUF_REPOSITORY, GGUF_COMMIT],
            ["sparse-checkout", "set", "gguf-py"],
            ["checkout", "-q", "FETCH_HEAD"],
        ):
            run(["git", "-C", stage, *command])
        shutil.rmtree(folder, ignore_errors=True)
        stage.rename(folder)
    require(
        output(["git", "-C", folder, "rev-parse", "HEAD"]) == GGUF_COMMIT
        and not output(["git", "-C", folder, "status", "--porcelain"]),
        f"{folder} is not gguf-py of the pinned commit. Remove it.",
    )
    return folder / "gguf-py"


def weight_runtime(tree, gguf_python, dependency_sha256=None):
    """Put the weight runtime into bin/ and write editor.tar from it."""
    packager = [PYTHON, "-IB", tree / "tools/brewery-weight-runtime.py"]
    if dependency_sha256 is None:
        dependency_sha256 = output([*packager, "fingerprint", "--gguf-python", gguf_python])
    manifest = output(
        [
            *packager,
            "install",
            "--bin-dir",
            tree / "bin",
            "--gguf-python",
            gguf_python,
            "--dependency-sha256",
            dependency_sha256,
        ]
    )
    run(
        [
            *packager,
            "editor-archive",
            "--bin-dir",
            tree / "bin",
            "--output",
            tree / "editor.tar",
            "--worker-sha256",
            sha256(tree / "bin/brewery-worker"),
            "--engine-sha256",
            sha256(tree / "bin/brewery-engine"),
            "--runtime-sha256",
            manifest,
        ]
    )


def add_runtime(release):
    require(sys.version_info >= (3, 11), "use Python 3.11 or later.")
    release = release.resolve(strict=True)
    require(not (release / RUNTIME).exists(), "this release has a weight runtime already.")
    require((release / "gguf-py/gguf").is_dir(), "this is not a portable release: it has no gguf-py.")
    verify_checksums(release)
    weight_runtime(release, release / "gguf-py")
    write_checksums(release)
    print(f"Added the weight runtime and editor.tar to {release}.")


def build(args):
    sys.path.insert(0, str(ROOT / "ci"))
    import release as release_rules

    os.umask(0o022)
    version = release_rules.version(ROOT, args.tag)
    revision, epoch = source_identity(ROOT)
    epoch = int(os.environ.get("SOURCE_DATE_EPOCH") or epoch)
    target_arch, target_triple, elf_machine, is_cross = resolve_target(args.target)
    name = f"model-brewery-{version}-linux-{target_arch}"
    if args.runtime:
        name += f"-{sys.implementation.cache_tag}"
    destination = args.output.resolve()
    tree = destination / f"model-brewery-{version}"
    require(
        not (args.runtime and is_cross),
        "--runtime requires a native build on the target architecture.",
    )
    require(
        not tree.exists() and not (destination / f"{name}.tar.gz").exists(),
        f"{destination} holds a release already.",
    )
    require(
        not args.runtime or (args.gguf_python and args.dependency_sha256),
        "--runtime needs --gguf-python and --dependency-sha256.",
    )
    gguf = args.gguf_python.resolve(strict=True) if args.runtime else gguf_source()

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        metadata, target, release_dir, cargo_home = build_binaries(
            ROOT, revision, version, target_triple, elf_machine, is_cross
        )
        names = build_web(ROOT, scratch)
        npm = npm_packages(ROOT / "web/node_modules", names)
        tree.mkdir(parents=True)
        for binary in BINARIES:
            copy(release_dir / binary, tree / "bin" / binary, True)
        for helper in PROVISION:
            copy(ROOT / "tools" / helper, tree / "bin" / helper, True)
        for tracked in output(["git", "-C", ROOT, "ls-files", "tools", "licenses"]).splitlines():
            copy(ROOT / tracked, tree / tracked)
        for source, installed in FILES.items():
            copy(ROOT / source, tree / installed)
        shutil.copytree(ROOT / "web/dist", tree / "web/dist", copy_function=shutil.copyfile)
        for binary in ("brewery-worker", "brewery-engine"):
            copy(tree / "bin" / binary, tree / "bundle" / binary, True)
        (tree / "bundle/manifest.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "arch": target_arch,
                    "files": {
                        binary: sha256(tree / "bundle" / binary)
                        for binary in ("brewery-worker", "brewery-engine")
                    },
                }
            )
        )
        (tree / "VERSION").write_text(f"{version}\n")
        (tree / "REVISION").write_text(f"{revision}\n")

        components = rust_components(metadata, ROOT)
        components += [component("npm", row[0], row[1], row[2]) for row in npm]
        notices = third_party(ROOT, scratch, npm)
        components.append(component("github", "ggml-org/llama.cpp", GGUF_COMMIT, "MIT"))
        notices += (
            f"\n{'-' * 79}\ngguf-py of llama.cpp {GGUF_COMMIT} (MIT)\n\n{(gguf / 'LICENSE').read_text()}"
        )
        (tree / "THIRD-PARTY-LICENSES.txt").write_text(notices)
        bill = sbom(version, revision, components)
        (tree / "sbom.cdx.json").write_text(bill)

        if args.runtime:
            weight_runtime(tree, gguf, args.dependency_sha256)
        else:
            for path in sorted((gguf / "gguf").rglob("*.py")):
                copy(path, tree / "gguf-py" / path.relative_to(gguf), False)
            copy(gguf / "LICENSE", tree / "gguf-py/LICENSE", False)

    # copytree and the runtime packager keep other modes; the release has these.
    for path in [tree, *(tree / "web").rglob("*")]:
        path.chmod(0o755 if path.is_dir() else 0o644)
    check_no_local_names(tree, local_names(ROOT, target, cargo_home))
    write_checksums(tree)
    require(source_identity(ROOT)[0] == revision, "the source changed during the build.")

    write_tarball(tree, destination / f"{name}.tar.gz", f"model-brewery-{version}", epoch)
    (destination / f"{name}.cdx.json").write_text(bill)
    (destination / "SHA256SUMS").write_text(
        "".join(
            f"{sha256(destination / asset)}  {asset}\n" for asset in (f"{name}.cdx.json", f"{name}.tar.gz")
        )
    )
    print(f"Release tree: {tree}\nTarball: {destination / name}.tar.gz")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build")
    make.add_argument("--output", type=Path, required=True)
    make.add_argument("--tag", help="refuse when the version differs from this tag")
    make.add_argument("--target", help="Rust target triple to package (default: host Linux target)")
    make.add_argument("--runtime", action="store_true", help="include the weight runtime of this host")
    make.add_argument("--gguf-python", type=Path)
    make.add_argument("--dependency-sha256")
    add = commands.add_parser("add-runtime")
    add.add_argument("release", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "build":
            build(args)
        else:
            add_runtime(args.release)
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"package: {error}{(chr(10) + error.stderr) if getattr(error, 'stderr', None) else ''}")


if __name__ == "__main__":
    main()
