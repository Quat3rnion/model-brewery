#!/usr/bin/env python3
"""Install a release as INSTALL.md says, start it, and run one local job.

    ci/smoke_release.py DIST [--with-runtime]

DIST holds the tarball and SHA256SUMS of deploy/package.py. The script installs
into a new HOME below TMPDIR and removes it at the end. It runs the marked
install block of the INSTALL.md that is in the tarball, so a wrong document
fails here. It starts the controller directly, with the environment of the
documented user service: a CI runner or a container has no user systemd.

It needs only the Python standard library, so it runs on a clean host.
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

HTTP = build_opener(ProxyHandler({}))
MARKER = "<!-- release-install"


def require(condition, message):
    if not condition:
        sys.exit(f"smoke: {message}")


def install_block(tarball):
    with tarfile.open(tarball) as tar:
        name = next(name for name in tar.getnames() if name.endswith("/INSTALL.md") and name.count("/") == 1)
        text = tar.extractfile(name).read().decode()
    match = re.search(re.escape(MARKER) + r"[^\n]*\n\n```sh\n(.*?)```", text, re.S)
    require(match, "INSTALL.md has no marked install block.")
    return match[1]


def synthetic_model(folder):
    """A Hugging Face source with one small F32 matrix."""
    folder.mkdir(parents=True)
    data = struct.pack("<16f", *range(16))
    header = json.dumps(
        {
            "model.layers.0.mlp.down_proj.weight": {
                "dtype": "F32",
                "shape": [4, 4],
                "data_offsets": [0, len(data)],
            }
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + data)
    (folder / "config.json").write_text('{"model_type":"llama","num_hidden_layers":1}\n')


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def fetch(base, route, value=None):
    request = Request(
        base + route,
        data=None if value is None else json.dumps(value).encode(),
        headers={} if value is None else {"Content-Type": "application/json"},
    )
    with HTTP.open(request, timeout=10) as response:
        return response.read()


def api(base, route, value=None):
    return json.loads(fetch(base, route, value))


def wait(what, probe, seconds=90):
    limit = time.monotonic() + seconds
    while time.monotonic() < limit:
        try:
            if (value := probe()) is not None:
                return value
        except (URLError, ConnectionError):
            pass
        time.sleep(0.2)
    sys.exit(f"smoke: timed out: {what}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dist", type=Path)
    parser.add_argument(
        "--with-runtime", action="store_true", help="also run the documented add-runtime step"
    )
    args = parser.parse_args()
    dist = args.dist.resolve(strict=True)
    tarballs = list(dist.glob("model-brewery-*.tar.gz"))
    require(len(tarballs) == 1, f"{dist} must hold one tarball.")

    home = Path(tempfile.mkdtemp(prefix="brewery-smoke-"))
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
    try:
        smoke(args, dist, tarballs[0], home, env)
    finally:
        # The weight runtime is read-only.
        subprocess.run(["chmod", "-R", "u+w", home], check=False)
        shutil.rmtree(home, ignore_errors=True)


def smoke(args, dist, tarball, home, env):
    subprocess.run(["sh", "-c", install_block(tarball)], cwd=dist, env=env, check=True)
    base = home / ".local/share/model-brewery"
    release = (base / "current").resolve(strict=True)
    version = (release / "VERSION").read_text().strip()
    revision = (release / "REVISION").read_text().strip()
    require(release.name == revision, "the release directory is not named after its revision.")
    for name in ("brewery", "brewery-dispatch", "brewery-worker", "brewery-engine", "brewery-live-daemon"):
        line = subprocess.check_output([release / "bin" / name, "--version"], env=env, text=True)
        require(line.strip() == f"{name} {version} ({revision})", f"{name}: {line.strip()}")
    print(f"installed {version} ({revision})")

    if args.with_runtime:
        subprocess.run(
            [sys.executable, "-B", "deploy/package.py", "add-runtime", "."], cwd=release, env=env, check=True
        )
        capabilities = json.loads(
            subprocess.check_output([release / "bin/brewery-weight-edit", "--capabilities"], env=env)
        )
        require("weight_inspect" in capabilities["jobs"], "the weight runtime reports no jobs.")
        require((release / "editor.tar").is_file(), "add-runtime wrote no editor.tar.")
        print("weight runtime added")
    # The update command checks the release this way. It needs Python 3.11.
    if sys.version_info >= (3, 11):
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(release / "deploy/lan"))
        import release_plan

        require(release_plan.release_identity(release)[0] == revision, "wrong release identity.")
        print("release_activation accepts the release")

    config, state, models = home / ".config/model-brewery", base / "state", home / "models"
    config.mkdir(parents=True)
    synthetic_model(models / "tiny")
    (config / "dispatch.json").write_text(
        json.dumps(
            {
                "hosts": {
                    "workstation": {
                        "local": True,
                        "worker": str(base / "current/bin/brewery-worker"),
                        "config": str(config / "worker.json"),
                        "capabilities": {"portable_inspect": True},
                    }
                }
            }
        )
    )
    (config / "worker.json").write_text(
        json.dumps(
            {
                "root": str(home / ".local/state/model-brewery-worker"),
                "source_roots": [str(models)],
                "engine": str(base / "current/bin/brewery-engine"),
                # The job reads the file with a tool of the release and the host's Python.
                "engine_env": {
                    "BREWERY_INSPECT_PYTHON": "/usr/bin/python3",
                    "BREWERY_INSPECT_TOOL": str(release / "tools/portable_inspect.py"),
                },
            }
        )
    )
    (home / ".local/state/model-brewery-worker").mkdir(mode=0o700, parents=True)
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    server_env = {
        **env,
        "BREWERY_LISTEN": f"127.0.0.1:{port}",
        "BREWERY_DATA": str(state),
        "BREWERY_WEB_DIST": str(base / "current/web/dist"),
        "BREWERY_DISPATCH": str(base / "current/bin/brewery-dispatch"),
        "BREWERY_DISPATCH_CONFIG": str(config / "dispatch.json"),
    }
    with (
        open(home / "controller.log", "wb") as log,
        subprocess.Popen(
            [base / "current/bin/brewery"], env=server_env, stdout=log, stderr=subprocess.STDOUT, cwd=release
        ) as server,
    ):
        try:
            exercise(url, server, models / "tiny")
        except BaseException:
            sys.stderr.write((home / "controller.log").read_text(errors="replace")[-4000:])
            raise
        finally:
            server.terminate()


def exercise(url, server, model):
    def state():
        require(server.poll() is None, "the controller stopped.")
        return api(url, "/api/state")

    hosts = wait("/api/state", state)["hosts"]
    require([host["id"] for host in hosts] == ["workstation"], f"wrong hosts: {hosts}")
    page = fetch(url, "/").decode()
    script = re.search(r'src="\./(assets/[^"]+\.js)"', page)
    require(script and len(fetch(url, "/" + script[1])) > 10000, "the web page is not served.")
    print("controller and web page respond")

    entry = api(url, "/api/models", {"host": "workstation", "kind": "hf", "path": str(model)})
    job = api(
        url,
        "/api/jobs",
        {"kind": "portable_inspect", "input_ids": [entry["id"]], "options": {"offset": 0, "limit": 8}},
    )

    def ended():
        row = api(url, f"/api/jobs/{job['id']}")
        return row if row["state"] in ("succeeded", "failed", "cancelled") else None

    row = wait("the inspect job", ended, 120)
    require(row["state"] == "succeeded", f"inspect job: {row['state']}: {row.get('error')}")
    names = [tensor["name"] for tensor in row["result"]["report"]["tensors"]]
    require(names == ["model.layers.0.mlp.down_proj.weight"], f"wrong tensors: {names}")
    print("inspect job succeeded through dispatcher, worker and engine")


if __name__ == "__main__":
    main()
