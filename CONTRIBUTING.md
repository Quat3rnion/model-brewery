# Contributing

[Issues](https://github.com/Quat3rnion/model-brewery/issues) and [pull requests](https://github.com/Quat3rnion/model-brewery/pulls) are welcome. Report a vulnerability as [SECURITY.md](SECURITY.md) tells you.

Model Brewery is not release-qualified. Do not claim otherwise in code, documents, or results.

## Setup

[INSTALL.md](INSTALL.md) has the requirements and the build steps. For development, you need:

- Linux.
- Rust through rustup. [`rust-toolchain.toml`](rust-toolchain.toml) pins 1.99.1 with rustfmt and clippy, for your host and for CI.
- Node.js 22.12 or later and npm. CI uses Node.js 24.
- Python 3. CI uses Python 3.14 for the Python tools.
- A C compiler and linker, `pkg-config`, and SQLite development headers.
- For the full check: `curl`, `sshd`, `make`, and the json-c development files.

[`.github/workflows/web.yml`](.github/workflows/web.yml) lists the system packages, the pinned Python packages, and the pinned Caddy version that CI installs.

```sh
cargo build --workspace --locked
npm --prefix web ci
(cd web && npx playwright install chromium)
```

## Check

Run one command from the repository root before you open a pull request:

```sh
./check
```

It runs Rust formatting and clippy, the Rust tests, the web format, lint, type, unit, build, flow and browser tests, the Python format, lint and unit tests, the native tests, the security and dependency license scans, the coverage measurement, and the package test. It is slow. It downloads pinned versions of gitleaks, cargo-deny, cargo-llvm-cov and ruff into your cache directory and checks their SHA-256. It adds the `llvm-tools-preview` component to the toolchain.

- `./check --fast` leaves out the flow and browser tests, the Hugging Face job tests, the native tests, coverage and the package test.
- `./check package` builds the release package, installs it into a temporary `HOME` and runs one job. It needs a clean tree and prints SKIP otherwise.
- `./check rust`, `./check web`, `./check tools` or `./check security` runs the checks of one CI job. A part name, such as `./check clippy`, `./check web-lint`, `./check py-lint` or `./check coverage`, runs that part only.
- Both [`.github/workflows/web.yml`](.github/workflows/web.yml) and [`.gitlab-ci.yml`](.gitlab-ci.yml) run the same `./check` jobs.

The Python runner prints a SKIP line for each file whose packages your host does not have. In CI, a skipped file that [`ci/python-skips.txt`](ci/python-skips.txt) does not name fails the run. The Strata writer test uses `/usr/bin/python3`, or the interpreter in `BREWERY_TEST_PYTHON`, with `numpy` and `zstandard`.

Format code before you commit:

- Rust: `cargo fmt --all`
- Web: `npm --prefix web run format` (lint with `npm --prefix web run lint`)
- Python: `"$(ci/tool.sh ruff)" format .` (lint with `"$(ci/tool.sh ruff)" check .`)

The check refuses unformatted code.

## Changes

1. Write a test that fails.
2. Make the smallest change that makes the test pass.
3. Run the full check.

Tests must not need paths that exist only on your host.

[`coverage-policy.json`](coverage-policy.json) holds the coverage floors for each Rust crate and for the web app, the goal of 90% lines and 80% branches, and the documented rationales for unsupported metrics (Rust branch coverage requires nightly; Python has host-dependent suites) and exclusions (`web/src/lib/contract.gen.ts`, tests, and `.d.ts` files). Do not lower a floor without approval.

For web interface changes, follow [DESIGN.md](DESIGN.md).

## API contract

[`api/openapi.json`](api/openapi.json) is the API contract. When you change it, generate the web types again and commit the result:

```sh
npm --prefix web run contract
```

CI fails when a generated file is not current.

The controller, dispatcher, workers, and engine are released together.

## Commits and pull requests

- Use [Conventional Commits](https://www.conventionalcommits.org/) in ASCII.
- Do not add AI attribution lines or agent trailers.
- Send a pull request to `main`. The branch is protected.
- Pull requests are merged with merge commits.
- Add user-visible changes to the `Unreleased` section of [CHANGELOG.md](CHANGELOG.md).

## Versions

The project uses [Semantic Versioning](https://semver.org/).

## Make a release

The version has one source: `[workspace.package] version` in [`Cargo.toml`](Cargo.toml). `python3 ci/release.py version` checks the copies.

1. In [CHANGELOG.md](CHANGELOG.md), move the entries of `Unreleased` to a new section `## [X.Y.Z] - YYYY-MM-DD`. Add the link `[X.Y.Z]: https://github.com/Quat3rnion/model-brewery/releases/tag/vX.Y.Z`. Correct each sentence that says that there is no release.
2. Set the version:
   - `Cargo.toml`, then `cargo check` to update `Cargo.lock`.
   - `npm --prefix web version X.Y.Z --no-git-tag-version`, only when the number changes.
   - Each `version=` line in [INSTALL.md](INSTALL.md).
3. Run `python3 ci/release.py version --tag vX.Y.Z` and `python3 ci/release.py notes X.Y.Z`. Read the notes.
4. Merge these changes into `main` through a pull request. Wait until the CI of the merge commit passes.
5. Optional: run the release workflow without publication, with `gh workflow run release.yml --ref main`.
6. Tag the merge commit and push the tag:

   ```sh
   git fetch origin && git tag -a vX.Y.Z -m "Model Brewery X.Y.Z" origin/main
   git push origin vX.Y.Z
   ```

The [release workflow](.github/workflows/release.yml) then:

- refuses a tag that differs from the version, is not on `main`, or has no passed CI run of `main`;
- builds the Linux `x86_64` and `aarch64` packages on Ubuntu 24.04 with the pinned toolchain ([`deploy/package.py`](deploy/package.py));
- tests each platform package natively in a clean Ubuntu 24.04 container: it installs it as INSTALL.md says, as a normal user, and runs one local job;
- publishes a GitHub release, marked as a pre-release, with both platform tarballs, combined `SHA256SUMS`, CycloneDX SBOMs, the CHANGELOG section and build provenance attestations. GitLab CI (`.gitlab-ci.yml`) also builds and bundles both Linux `x86_64` and `aarch64` packages on version tags or manual `RELEASE_DRY_RUN=1` runs.

A release is not release-qualified. Do not remove that statement from the notes.

To deploy to a host that has the source, build a package with the weight runtime from a clean tree:

```sh
python3 -B deploy/package.py build --output DIR --runtime \
  --gguf-python "$GGUF_PY" --dependency-sha256 "$APPROVED_SHA256"
```

Then activate `DIR/model-brewery-X.Y.Z` with [`deploy/lan/release_activation.py`](deploy/lan/release_activation.py). See [OPERATOR.md](OPERATOR.md#activate-a-release-when-idle) and [Package the local CPU weight runtime](OPERATOR.md#package-the-local-cpu-weight-runtime).

## License of contributions

You contribute under the [Apache License 2.0](LICENSE). Some parts have other terms. See [NOTICE](NOTICE).
