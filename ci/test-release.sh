#!/usr/bin/env bash
# Test a release in a clean container: install the packages that INSTALL.md
# names, then install and run the release as a normal user.
#
#   ci/test-release.sh DIST [IMAGE]
#
# DIST holds the tarball and SHA256SUMS of deploy/package.py. Needs docker.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
dist=$(cd "$1" && pwd)
image=${2:-ubuntu:24.04}

# The weight runtime runs in Bubblewrap, so the container must allow user
# namespaces. A host with AppArmor also needs this setting:
#   sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
docker run --rm \
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$dist:/dist:ro" -v "$here/smoke_release.py:/smoke_release.py:ro" \
  "$image" bash -euc '
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq >/dev/null
    apt-get install -y -qq libsqlite3-0 libstdc++6 libgomp1 python3 >/dev/null
    useradd --create-home tester
    echo "== release without the weight runtime"
    su tester -c "python3 -B /smoke_release.py /dist"
    echo "== release with the weight runtime"
    apt-get install -y -qq python3-numpy python3-yaml bubblewrap >/dev/null
    su tester -c "python3 -B /smoke_release.py /dist --with-runtime"
  '
