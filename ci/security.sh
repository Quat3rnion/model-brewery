#!/usr/bin/env bash
# Secret, dependency and license scans.
#
# SCAN_BASE and SCAN_HEAD limit the git history secret scan to the commits of a
# pull request or push. Without them, or when the base commit is unknown (a new
# branch or forced push), the scan covers the full history of the head. Locally,
# staged and unstaged working-tree diffs are scanned too.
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
if ! git diff --cached --quiet; then
  "$gitleaks" git . --no-banner --redact --staged
fi
if ! git diff --quiet; then
  "$gitleaks" git . --no-banner --redact --pre-commit
fi

"$deny" --locked check advisories licenses sources

python3 -B ci/npm_licenses.py
(cd web && npm audit --audit-level=high)
