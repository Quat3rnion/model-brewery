#!/usr/bin/env bash
# Print the path of a pinned tool. Download it first, and check its SHA-256,
# when the cache does not have it. Supports Linux x86_64 and aarch64.
# Usage: ci/tool.sh gitleaks|cargo-deny|cargo-llvm-cov|cargo-about|ruff
set -euo pipefail

name=${1:?tool name}
arch=$(uname -m)
case $arch in
  x86_64|aarch64) ;;
  *)
    echo "unsupported architecture: $arch (supported: x86_64, aarch64)" >&2
    exit 2
    ;;
esac

case $name:$arch in
  gitleaks:x86_64)
    version=8.30.1
    sha=551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb
    url=https://github.com/gitleaks/gitleaks/releases/download/v$version/gitleaks_${version}_linux_x64.tar.gz
    ;;
  gitleaks:aarch64)
    version=8.30.1
    sha=e4a487ee7ccd7d3a7f7ec08657610aa3606637dab924210b3aee62570fb4b080
    url=https://github.com/gitleaks/gitleaks/releases/download/v$version/gitleaks_${version}_linux_arm64.tar.gz
    ;;
  cargo-deny:x86_64)
    version=0.22.3
    sha=f035cdae94653ba549241b4ef9e442b35649e9f7f5c1ee462381571763a9ff8c
    url=https://github.com/EmbarkStudios/cargo-deny/releases/download/$version/cargo-deny-$version-x86_64-unknown-linux-musl.tar.gz
    ;;
  cargo-deny:aarch64)
    version=0.22.3
    sha=7058ed596d0c395c793f8b9da2a5f9c1701bcf80988bead0e3774b30fc15b68d
    url=https://github.com/EmbarkStudios/cargo-deny/releases/download/$version/cargo-deny-$version-aarch64-unknown-linux-musl.tar.gz
    ;;
  cargo-llvm-cov:x86_64)
    version=0.9.4
    sha=d01fe75620737e7319bedcee93cd3a44d312ed0c0702cff6d4ea3e1a1f98b482
    url=https://github.com/taiki-e/cargo-llvm-cov/releases/download/v$version/cargo-llvm-cov-x86_64-unknown-linux-gnu.tar.gz
    ;;
  cargo-llvm-cov:aarch64)
    version=0.9.4
    sha=ec696360f94e7fca7ab941f4ac234edb5e6172c3132eff7fd6458b240f8d22b9
    url=https://github.com/taiki-e/cargo-llvm-cov/releases/download/v$version/cargo-llvm-cov-aarch64-unknown-linux-gnu.tar.gz
    ;;
  cargo-about:x86_64)
    version=0.9.3
    sha=3ad1e94ea1e63d69d1961f4fb15ccbbe9575d906111f96d2cb4dce6df48f71b4
    url=https://github.com/EmbarkStudios/cargo-about/releases/download/$version/cargo-about-$version-x86_64-unknown-linux-musl.tar.gz
    ;;
  cargo-about:aarch64)
    version=0.9.3
    sha=eb4d9ff6ebd2518152a8308729431a04b3836e71d2bd5ead7aea69f91a11162e
    url=https://github.com/EmbarkStudios/cargo-about/releases/download/$version/cargo-about-$version-aarch64-unknown-linux-musl.tar.gz
    ;;
  ruff:x86_64)
    version=0.17.8
    sha=eb8f0373b712c82e328f85665d1db98ca3442c7e3a7bf6ba64bc9cbaaf94d5d5
    url=https://github.com/astral-sh/ruff/releases/download/$version/ruff-x86_64-unknown-linux-gnu.tar.gz
    ;;
  ruff:aarch64)
    version=0.17.8
    sha=331d7d3e4a1c2f2faf54336f796c5b77f31befd57fab370b9eeec02b29c46e19
    url=https://github.com/astral-sh/ruff/releases/download/$version/ruff-aarch64-unknown-linux-gnu.tar.gz
    ;;
  *)
    echo "unknown tool: $name" >&2
    exit 2
    ;;
esac

directory=${BREWERY_CHECK_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/model-brewery-check}/$name-$version-$arch
if [ ! -x "$directory/$name" ]; then
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  curl -fsSL -o "$work/archive.tar.gz" "$url"
  echo "$sha  $work/archive.tar.gz" | sha256sum -c >&2
  tar xzf "$work/archive.tar.gz" -C "$work"
  mkdir -p "$directory"
  install -m 0755 "$(find "$work" -type f -name "$name" | head -n 1)" "$directory/$name"
fi
printf '%s\n' "$directory/$name"
