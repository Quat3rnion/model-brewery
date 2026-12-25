#!/usr/bin/env bash
# Print the path of a pinned tool. Download it first, and check its SHA-256,
# when the cache does not have it. Linux x86_64 only.
# Usage: ci/tool.sh gitleaks|cargo-deny|cargo-llvm-cov|cargo-about
set -euo pipefail

name=${1:?tool name}
case $name in
  gitleaks)
    version=8.30.1
    sha=551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb
    url=https://github.com/gitleaks/gitleaks/releases/download/v$version/gitleaks_${version}_linux_x64.tar.gz
    ;;
  cargo-deny)
    version=0.22.3
    sha=f035cdae94653ba549241b4ef9e442b35649e9f7f5c1ee462381571763a9ff8c
    url=https://github.com/EmbarkStudios/cargo-deny/releases/download/$version/cargo-deny-$version-x86_64-unknown-linux-musl.tar.gz
    ;;
  cargo-llvm-cov)
    version=0.9.4
    sha=d01fe75620737e7319bedcee93cd3a44d312ed0c0702cff6d4ea3e1a1f98b482
    url=https://github.com/taiki-e/cargo-llvm-cov/releases/download/v$version/cargo-llvm-cov-x86_64-unknown-linux-gnu.tar.gz
    ;;
  cargo-about)
    version=0.9.3
    sha=3ad1e94ea1e63d69d1961f4fb15ccbbe9575d906111f96d2cb4dce6df48f71b4
    url=https://github.com/EmbarkStudios/cargo-about/releases/download/$version/cargo-about-$version-x86_64-unknown-linux-musl.tar.gz
    ;;
  *)
    echo "unknown tool: $name" >&2
    exit 2
    ;;
esac

directory=${BREWERY_CHECK_TOOLS:-${XDG_CACHE_HOME:-$HOME/.cache}/model-brewery-check}/$name-$version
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
