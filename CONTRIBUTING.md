# Contributing

[Issues](https://github.com/Quat3rnion/model-brewery/issues) and [pull requests](https://github.com/Quat3rnion/model-brewery/pulls) are welcome. Report a vulnerability as [SECURITY.md](SECURITY.md) tells you.

Model Brewery is not release-qualified. Do not claim otherwise in code, documents, or results.

## Setup

[INSTALL.md](INSTALL.md) has the requirements and the build steps. For development, you need:

- Linux.
- Rust 1.89 or later. CI uses the current stable toolchain.
- Node.js 22.12 or later and npm. CI uses Node.js 24.
- Python 3. CI uses Python 3.14 for the Python tools.
- A C compiler and linker, `pkg-config`, and SQLite development headers.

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

For the quick part only, run `./check --fast`.

## Changes

1. Write a test that fails.
2. Make the smallest change that makes the test pass.
3. Run the full check.

Tests must not need paths that exist only on your host.

Coverage floors are in one tracked policy file. Do not lower a floor without approval.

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

The project uses [Semantic Versioning](https://semver.org/) from the first release. There is no release yet.

## License of contributions

You contribute under the [Apache License 2.0](LICENSE). Some parts have other terms. See [NOTICE](NOTICE).
