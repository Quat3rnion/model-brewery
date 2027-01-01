# Install Model Brewery

This guide installs the controller and web page. It uses a user-level systemd
service, keeps state outside the program files, and adds no worker hosts by
default.

The controller listens on loopback by default. For network access, use the
[HTTPS gateway](OPERATOR.md#run-the-controller). The gateway does not ask for
a login. Allow only trusted client networks.

Use a [release](#install-from-a-release). To run a source revision that has no
release, [build from source](#get-the-source).

## Install from a release

A release is a pre-release. Model Brewery is not release-qualified.

### Release requirements

- Linux x86_64 or aarch64 with glibc 2.39 or later, for example Ubuntu 24.04 or later.
  For an older system, [build from source](#get-the-source).
- A working systemd user manager.
- The shared libraries of SQLite, libstdc++ and libgomp.
- Python 3.11 or later at `/usr/bin/python3`.
  On Ubuntu: `sudo apt install libsqlite3-0 libstdc++6 libgomp1 python3`.
- `curl` and [`gh`](https://cli.github.com/) for the download and the checks.

### Download and verify

Choose the version on the
[releases page](https://github.com/Quat3rnion/model-brewery/releases). Set
`version` here and in the install block to it.

```sh
version=0.1.0
arch="$(uname -m)"
mkdir -p model-brewery-download && cd model-brewery-download
gh release download "v$version" --repo Quat3rnion/model-brewery \
  --pattern "model-brewery-$version-linux-$arch.*" --pattern SHA256SUMS
grep -E "  model-brewery-$version-linux-$arch\.(tar\.gz|cdx\.json)$" SHA256SUMS | sha256sum -c
gh attestation verify "model-brewery-$version-linux-$arch.tar.gz" \
  --repo Quat3rnion/model-brewery
```

The checksum shows that the download is complete. The attestation shows that
the release workflow of this repository built the tarball. Do not install a
file that fails one of these checks.

### Install

Run this block in the download directory. It installs each release in its own
directory, named after its Git revision.

<!-- release-install: ci/smoke_release.py runs this block. -->

```sh
set -eu
version=0.1.0
arch="$(uname -m)"
base="$HOME/.local/share/model-brewery"

for path in "$base/state" "$base/current"; do
  if [ -e "$path" ] || [ -L "$path" ]; then
    printf 'Path already exists; see "Update a release": %s\n' "$path" >&2
    exit 1
  fi
done

grep -E "  model-brewery-$version-linux-$arch\.(tar\.gz|cdx\.json)$" SHA256SUMS | sha256sum -c
mkdir -p "$base/releases"
unpack="$(mktemp -d "$base/releases/.unpack-XXXXXX")"
tar -xzf "model-brewery-$version-linux-$arch.tar.gz" -C "$unpack"
release="$base/releases/$(cat "$unpack/model-brewery-$version/REVISION")"
if [ -e "$release" ]; then
  printf 'Release path already exists; inspect it: %s\n' "$release" >&2
  exit 1
fi
mv "$unpack/model-brewery-$version" "$release"
rmdir "$unpack"
(cd "$release" && sha256sum --quiet -c SHA256SUMS)

install -d -m 700 "$base/state"
ln -s "$release" "$base/current"
```

The `state` directory holds the controller database and the SSH host
definitions. Keep it when you update or stop the service.

### Add the weight runtime

The CPU weight runtime serves weight inspection and weight editing. It copies
NumPy and PyYAML of the host's Python, so it works only with that Python
version. For this reason the release does not contain it, or `editor.tar` for
SSH editor workers. Skip this step if you do not need them.

The command needs Python 3.11 or later, NumPy, PyYAML and Bubblewrap with
working unprivileged user namespaces. On Ubuntu:
`sudo apt install python3-numpy python3-yaml bubblewrap`. Some systems, such as
Ubuntu 24.04, restrict unprivileged user namespaces; then the command stops and
changes nothing.

```sh
cd "$HOME/.local/share/model-brewery/current"
python3 -B deploy/package.py add-runtime .
```

The command checks the release files, builds the runtime from the `gguf-py`
copy in the release and the two Python packages of the host, writes
`editor.tar`, and writes `SHA256SUMS` again. After an update of Python, NumPy
or PyYAML, install the release again in a new directory.

### Start

Create the service with [Install the user service](#install-the-user-service).
Then [verify it](#verify-the-service-and-settings-api). For a static worker,
see [Add a static local worker](#add-a-static-local-worker); the binaries are
in `~/.local/share/model-brewery/current/bin`.

### Update a release

[Download and verify](#download-and-verify) the new version. Unpack it into a
staging directory, add the weight runtime if the old release has it, and run
the activation command of the new release:

```sh
set -eu
version=0.1.0
base="$HOME/.local/share/model-brewery"
mkdir -p "$base/staging"
unpack="$(mktemp -d "$base/staging/XXXXXX")"
tar -xzf "model-brewery-$version-linux-x86_64.tar.gz" -C "$unpack"
new="$unpack/model-brewery-$version"
# python3 -B "$new/deploy/package.py" add-runtime "$new"
python3 -B "$new/deploy/lan/release_activation.py" \
  --unit model-brewery.service --data "$base/state" --port 4141 --no-bridge \
  "$new"
```

Add `--dry-run` first to see the plan. The command waits until no job runs,
installs the release under `releases/`, switches the service, checks it and
restores the old release if a check fails. With the gateway, give
`--bridge-unit` and `--front-url` in place of `--no-bridge`. See
[Activate a release when idle](OPERATOR.md#activate-a-release-when-idle).

### Roll back a release

A failed update rolls back by itself. To go back later, activate the old
release directory with the script of the current one:

```sh
set -eu
base="$HOME/.local/share/model-brewery"
python3 -B "$base/current/deploy/lan/release_activation.py" \
  --unit model-brewery.service --data "$base/state" --port 4141 --no-bridge \
  "$base/releases/<old revision>"
```

A new release can change the database so that an old one cannot read it. Then
the activation fails and restores the current release. To downgrade after such a
change, you must also restore the database backup that the update saved in
`releases/<new revision>/activation/<id>/`. The work after the update is lost.

## Get the source

Clone the repository, then run the remaining commands from its root:

```sh
git clone https://github.com/Quat3rnion/model-brewery.git
cd model-brewery
```

## Requirements to build from source

- Linux with a working systemd user manager.
- Rust 1.89 or later. With rustup, `rust-toolchain.toml` selects 1.99.1.
- Node.js 22.12 or later and npm.
- Python 3 for project CLI scripts.
- A C compiler and linker, `pkg-config`, and SQLite development headers.
- Git to identify each installed source revision.
- `curl` for the read-only API checks below.

The first build needs access to the configured Cargo and npm package sources.
Cached packages can allow an offline build. The controller and web page do not
need a GPU, Docker, or SSH access.

To use the optional SSH worker installer later, the controller host needs
`/usr/bin/python3`, `ssh`, and `ssh-keyscan`. The remote Linux host also needs
`/usr/bin/python3`. See [`OPERATOR.md`](OPERATOR.md) before you configure
workers.

To run QSA training or managed EXL3 GPU layer jobs on a worker, that worker
host also needs Bun 1.1 or later and the `resource-queue` CLI from
[agent-resource-queue](https://github.com/Quat3rnion/agent-resource-queue).
The environment that starts the worker must resolve `bun` on `PATH`. See
[Stage the optional QSA trainer on a GPU worker](#stage-the-optional-qsa-trainer-on-a-gpu-worker)
and [`OPERATOR.md`](OPERATOR.md).

## Build

Run these commands from the root of a fresh clone:

```sh
cargo build --workspace --release --locked
npm --prefix web ci
npm --prefix web run build
```

The Rust binaries go to `target/release/`. The web page goes to `web/dist/`.

## Install a build

Install each source revision in its own directory. This keeps a running
release separate from the clone and preserves earlier releases.

For the first installation, run this block from the clone root. For an update,
set `release="$base/staging/$release_id"`; see [Stop and update](#stop-and-update).

```sh
set -eu

base="$HOME/.local/share/model-brewery"
release_id="$(git rev-parse HEAD)"
release="$base/releases/$release_id"

if [ -e "$release" ] || [ -L "$release" ]; then
  printf 'Release path already exists; inspect it before continuing: %s\n' "$release" >&2
  exit 1
fi

install -d -m 755 "$release/bin" "$release/web"
install -m 755 target/release/brewery "$release/bin/brewery"
install -m 755 target/release/brewery-dispatch "$release/bin/brewery-dispatch"
install -m 755 target/release/brewery-worker "$release/bin/brewery-worker"
install -m 755 target/release/brewery-engine "$release/bin/brewery-engine"
cp -a web/dist "$release/web/dist"
git rev-parse HEAD > "$release/REVISION"
```

When the release has all its files, including the optional ones below, write
the checksum list. The update command refuses a release without it.

```sh
(cd "$release" && find . -type f ! -name REVISION ! -name SHA256SUMS \
  -printf '%P\0' | sort -z | xargs -0 sha256sum > SHA256SUMS)
```

### Stage the optional QSA trainer on a GPU worker

Stage the worker and engine binaries from the same release as the controller.
Keep the trainer, the Python environment and the `resource-queue` executable
outside the worker state and all source roots. Only the worker operator must
be able to change these files.

```sh
install -d -m 755 "$release/bin"
install -m 755 target/release/brewery-worker target/release/brewery-engine "$release/bin"
install -m 644 tools/qsa_train.py tools/qsa_train_requirements.txt "$release/bin"
```

Use a Python 3.11 or later virtual environment on that worker. Install a
GPU-enabled PyTorch build (2.6 or later) for the worker's ROCm or CUDA driver
from the PyTorch installation selector. Then install the other Python
dependencies with the virtual environment's
`python -m pip install -r "$release/bin/qsa_train_requirements.txt"`.
The controller does not install these packages or download a teacher or a
corpus for training. Do not substitute a CPU-only PyTorch wheel.

The worker config's `qsa_training` object takes three absolute paths: `python`
to the virtual environment's Python executable, `trainer` to the installed
`qsa_train.py`, and `gpu_queue` to the worker's `resource-queue` executable.
For an explicitly configured dispatch host, set `capabilities.qsa_train: true`.
For an enrolled SSH host, a worker operator can stage the matching binaries and
set `qsa_training` in the existing installed `worker.json`. In the controller
dispatch JSON, add that installed host ID to the top-level
`"qsa_ssh_hosts": ["your-enrolled-host-id"]` array next to `hosts`. Do not add
a second host definition to `hosts`. The default SSH package does not contain
this runtime. An absent or empty list does not contact any enrolled host for
QSA discovery.

The `resource-queue` executable comes from
[agent-resource-queue](https://github.com/Quat3rnion/agent-resource-queue). It
is a Bun script. Install Bun 1.1 or later, then install the CLI and check it:

```sh
git clone https://github.com/Quat3rnion/agent-resource-queue.git "$HOME/src/agent-resource-queue"
cd "$HOME/src/agent-resource-queue" && bun test
mkdir -p "$HOME/.local/bin" && ln -sfn "$PWD/src/cli.ts" "$HOME/.local/bin/resource-queue"
resource-queue config
resource-queue status
```

`resource-queue status` must list the `gpu` resource. The environment that
starts the worker must resolve `bun` on `PATH`, because the CLI's shebang runs
`bun`. For a local worker under the user service, set the service's full
`PATH`, including the Bun bin directory. For an SSH worker, the remote
account's non-interactive environment must also resolve `bun`. If the host
shares its GPU lock file with other tools, set `flocks.gpu` in the queue
config file and install `flock` from util-linux.

The controller checks opted-in hosts at startup. A successful GPU probe
enables QSA until the next restart or a change to the enrollment. A failed
probe, including when the shared GPU queue is busy, leaves QSA unavailable.
Startup uses the shared GPU queue. The pre-training probe runs inside the
same reservation as the training job. Both use the worker's `resource-queue`
with the shared `gpu` resource and configured GPU flock. See [OPERATOR.md](OPERATOR.md)
for the model and dataset requirements.

### Stage an optional SSH editor package

Build on Linux with the same architecture, Python ABI, and compatible system
libraries as the intended worker. The worker also needs `/usr/bin/python3`,
Bubblewrap with `--ro-bind-fd`, and working unprivileged user namespaces. Before
setup, confirm that the worker account can read and traverse the selected model
directory. A package that passes on the controller does not verify a remote worker.

Indexed HF scratch must share unchanged files with the model filesystem. If
the approved directory is on a different filesystem from the worker's home,
the installer can create a private scratch directory next to it. The worker
account must have write access to that parent directory. The installer does
not put scratch files inside the approved model directory.

Use the locked worker and engine build from this release. Install the pinned
CPU runtime as described in [OPERATOR.md](OPERATOR.md#package-the-local-cpu-weight-runtime).
Record the worker, engine and runtime manifest digests in the release record.
Then stage the archive and its two controller-side helpers:

Each release needs its own archive: the app updates an editor worker from it.
Build it again for every new source revision, before you write `SHA256SUMS`.

```sh
install -m 755 target/release/brewery-worker target/release/brewery-engine "$release/bin"
install -m 755 tools/brewery-editor-provision tools/brewery-provision "$release/bin"
# Install the pinned CPU runtime in "$release/bin" before this command.
# Use the digests that the release record holds.
/usr/bin/python3 -IB tools/brewery-weight-runtime.py editor-archive \
  --bin-dir "$release/bin" --output "$release/editor.tar" \
  --worker-sha256 "$WORKER_SHA256" --engine-sha256 "$ENGINE_SHA256" \
  --runtime-sha256 "$RUNTIME_MANIFEST_SHA256"
```

The command compares the package inputs to the recorded digests, checks that the
two binaries match the build host architecture, and prints the archive digest.
The archive contains only the worker, engine, the two runtime launchers, and
the manifest-verified runtime files. It contains no SSH credentials.
Write `SHA256SUMS` after this step, so that it lists `editor.tar`. The release
activation command refuses an `editor.tar` that the list does not name, or whose
worker or engine differs from the one in `bin/`. It binds these variables from
the release. For a first installation, set them on the controller with absolute paths:

```ini
Environment=BREWERY_REMOTE_EDITOR_PROVISION=/path/to/release/bin/brewery-editor-provision
Environment=BREWERY_REMOTE_EDITOR_PACKAGE=/path/to/release/editor.tar
Environment=BREWERY_REMOTE_EDITOR_PACKAGE_SHA256=<archive SHA-256>
```

Keep the two helpers together in the release. These settings stage an installer;
they do not sign in to any worker, change a saved SSH definition, or start setup.

### Update a worker from the app

A new release does not change a worker by itself. Update it on the
infrastructure settings page.

- An installed SSH worker gets the new bundle in a new directory below
  `~/.local/share/model-brewery/workers/<host>/`. The login must be able to run
  `/usr/bin/python3`.
- A remote editor gets the new package below
  `<generation>/releases/`. Its generation, state, scratch and job records do
  not change.

The new `worker.json` keeps every value of the one in use. Only the paths of
files that the new package ships point to the new directory. The controller
switches after the new worker answers, and keeps the previous one for
**Roll back**. It refuses while a job uses the host. It does not delete old
directories.

Create the private state directory and select this release for a first
installation:

```sh
set -eu

base="$HOME/.local/share/model-brewery"
release_id="$(git rev-parse HEAD)"
release="$base/releases/$release_id"

for path in "$base/state" "$base/current"; do
  if [ -e "$path" ] || [ -L "$path" ]; then
    printf 'Path already exists; inspect it before continuing: %s\n' "$path" >&2
    exit 1
  fi
done

install -d -m 700 "$base/state"
ln -s "$release" "$base/.current-$release_id.new"
mv -T "$base/.current-$release_id.new" "$base/current"
```

The controller requires `BREWERY_DATA` to name a private directory. The
`state` directory uses mode `0700`. It stores the controller database and SSH
host definitions. Keep it when you update or stop the service.

## Install the user service

The service listens only on `127.0.0.1:4141`. The controller has no login.
Do not expose this address on a network interface.

Create the service file. This command stops if a file with the same name
already exists:

```sh
set -eu

# A clone has the first file, a release has the second.
failure=deploy/lan/model-brewery-failure@.service
[ -e "$failure" ] || failure="$HOME/.local/share/model-brewery/current/deploy/lan/model-brewery-failure.service.in"
install -m 600 -D "$failure" \
  "$HOME/.config/systemd/user/model-brewery-failure@.service"

unit="$HOME/.config/systemd/user/model-brewery.service"
mkdir -p "$HOME/.config/systemd/user"

if [ -e "$unit" ] || [ -L "$unit" ]; then
  printf 'Service file already exists; inspect it before continuing: %s\n' "$unit" >&2
  exit 1
fi

umask 077
cat > "$unit" <<'EOF'
[Unit]
Description=Model Brewery local controller and web page
OnFailure=model-brewery-failure@%N.service
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=simple
Environment=BREWERY_LISTEN=127.0.0.1:4141
Environment=BREWERY_DATA=%h/.local/share/model-brewery/state
Environment=BREWERY_WEB_DIST=%h/.local/share/model-brewery/current/web/dist
Environment=BREWERY_DISPATCH=%h/.local/share/model-brewery/current/bin/brewery-dispatch
WorkingDirectory=%h/.local/share/model-brewery/current
ExecStart=%h/.local/share/model-brewery/current/bin/brewery
Environment=BREWERY_RELEASE_ACTIVATION=1
UMask=0077
Restart=on-failure
RestartMode=direct
RestartSec=2s
# Detached local workers continue when the controller stops or restarts.
KillMode=process

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now model-brewery.service
```

### Add a static local worker

The service starts with no static workers. `BREWERY_DISPATCH` selects the
executable, not the host list. Skip this step for SSH hosts that you enroll
in Settings. For a static worker, create `~/.config/model-brewery/dispatch.json`
and `~/.config/model-brewery/worker.json` as in the
[matching examples](OPERATOR.md#sample-json). Use absolute paths. Replace
`/home/me` with your home directory and `model-brewery/target/release` with
`.local/share/model-brewery/current/bin`. Remove the example SSH host and
omit `admission` unless you installed that wrapper. Create the worker root
with mode `0700` and set `source_roots` to your model directories.

Run `systemctl --user edit model-brewery.service` and add:

```ini
[Service]
Environment=BREWERY_DISPATCH_CONFIG=%h/.config/model-brewery/dispatch.json
```

When the controller is idle, run `systemctl --user restart model-brewery.service`.
Check `curl -fsS http://127.0.0.1:4141/api/state`. The `hosts` list must
include `workstation`. This confirms registration, not a successful job.

Use `systemctl --user` for this service. Do not install a system-wide unit.
The user service starts when your user manager starts. To keep it running
after logout and start it at boot, check linger:

```sh
loginctl show-user "$USER" -p Linger
```

If the result is `Linger=no`, enable linger if your system allows it:

```sh
loginctl enable-linger "$USER"
```

This command can require administrator approval.

If you later enable a local QSA or EXL3 worker on this host, the service
starts that worker and its jobs. The service environment must then resolve
`bun` on `PATH`. Add a drop-in that sets the full `PATH`, including the Bun
bin directory, for example:

```ini
[Service]
Environment=PATH=/usr/local/bin:/usr/bin:/bin:%h/.bun/bin
```

Adjust the standard directories to your system. Restart the service after the
change and run `resource-queue status` in that environment to verify the
queue CLI works.

## Verify the service and Settings API

Check the service and its recent log:

```sh
systemctl --user status --no-pager model-brewery.service
journalctl --user -u model-brewery.service --no-pager -n 50
```

Open `http://127.0.0.1:4141/` in a browser on the controller host. These
commands read the current API state, saved Settings, SSH host definitions,
and API contract:

```sh
curl --fail --silent --show-error http://127.0.0.1:4141/api/state
curl --fail --silent --show-error http://127.0.0.1:4141/api/settings
curl --fail --silent --show-error http://127.0.0.1:4141/api/admin/ssh-hosts
curl --fail --silent --show-error http://127.0.0.1:4141/api/openapi.json
```

These are `GET` requests. They do not add hosts or change Settings. Use the
Settings page and current API contract before you make an authorized change.

## OpenCode skills

The project skills are already in `.opencode/skills/`. OpenCode can load
them by ID when it uses this clone:

- `brewery-agent-operator`
- `brewery-weight-space`
- `brewery-calibration-benchmarks`
- `brewery-release-qualification`

You can copy the complete skill directories to your user skill directory for
use outside this clone. The command below keeps any existing skill directory:

```sh
mkdir -p "$HOME/.config/opencode/skills"

for skill in \
  brewery-agent-operator \
  brewery-weight-space \
  brewery-calibration-benchmarks \
  brewery-release-qualification
do
  destination="$HOME/.config/opencode/skills/$skill"
  if [ -e "$destination" ] || [ -L "$destination" ]; then
    printf 'Keeping existing skill: %s\n' "$destination"
  else
    cp -a ".opencode/skills/$skill" "$HOME/.config/opencode/skills/"
  fi
done
```

## Optional worker hosts

Default to no extra worker hosts. Ask the operator before you define or install
a worker. Do not scan the network, inspect SSH configuration, or enroll hosts
automatically.

If the operator wants a worker, request its host ID, display name, address,
SSH account, and port. In **Add SSH host**, enter the address and port to probe
that endpoint for its Ed25519 host key. Compare the displayed SHA-256
fingerprint with one from the host console or administrator before accepting
it. You can also enter a known fingerprint manually. The probe does not log
in, save a host, or install a worker.

Select a login key from the controller account's `~/.ssh/` directory, or
enter the absolute path to a key elsewhere on the controller. Use a key
whose public key is authorized for the remote SSH account. To change a
defined host, select **Edit definition**. Enter a path, not a password or
the contents of the key.

Use **Settings > Infrastructure > SSH hosts** to define an authorized host.
Saving a definition does not connect to it. Test the connection, review the
installation plan, and install only after the operator confirms that plan.
The installer requires its trusted helper and pinned worker bundle. If either
is unavailable, stop and ask the operator; do not use another enrollment path.

The current routes are `GET /api/admin/ssh-hosts` to list definitions,
`POST /api/admin/ssh-hosts` to save one, and
`POST /api/admin/ssh-hosts/{id}/action` for test, plan, or confirmed install.
Read `/api/openapi.json` before making an API change. Use the UI for the
confirmation step.

## Stop and update

This section is for a build from source. For a release, see
[Update a release](#update-a-release).

Stop the service without deleting state:

```sh
systemctl --user stop model-brewery.service
```

To also stop it from starting with your user manager, disable it:

```sh
systemctl --user disable model-brewery.service
```

Both commands keep the service file, releases, clone, and state directory.
The stop ends only the controller. Detached local workers continue. To end
them too, run `systemctl --user kill --kill-whom=all model-brewery.service`.

To update, build from the new source revision with the commands in
[Build](#build). Then run the first block in
[Install a build](#install-a-build) with
`release="$base/staging/$release_id"`, add any optional files, and write
`SHA256SUMS`. Do not recreate or replace the state directory.

The activation command waits until no job runs, installs the release under
`releases/`, switches the service, checks it and rolls back if a check fails:

```sh
python3 -B deploy/lan/release_activation.py \
  --unit model-brewery.service --data "$base/state" --port 4141 --no-bridge \
  "$base/staging/$release_id"
```

Add `--dry-run` first to see the plan. If you installed the gateway, give
`--bridge-unit` and `--front-url` in place of `--no-bridge`. See
[Activate a release when idle](OPERATOR.md#activate-a-release-when-idle).
The command also moves the `current` link. Old releases remain in place.
