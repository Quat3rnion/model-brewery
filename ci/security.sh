#!/usr/bin/env bash
# Secret, dependency and license scans.
#
# SCAN_BASE and SCAN_HEAD limit the secret scan to the commits of a pull
# request or a push. Without them, or when the base commit is unknown (a new
# branch or a forced push), the scan covers the full history of the head.
set -euo pipefail
cd "$(dirname "$0")/.."

gitleaks=$(ci/tool.sh gitleaks)
deny=$(ci/tool.sh cargo-deny)

head=${SCAN_HEAD:-HEAD}
range=$head
if [ -n "${SCAN_BASE:-}" ] && git cat-file -e "$SCAN_BASE^{commit}" 2>/dev/null; then
  range=$SCAN_BASE..$head
fi
"$gitleaks" git . --no-banner --redact --log-opts="$range"

"$deny" --locked check advisories licenses sources

(cd web && npm audit --audit-level=high)
