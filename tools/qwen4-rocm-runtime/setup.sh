#!/bin/sh
# Install the pinned ROCm runtime of GPU neuron scores.
#   setup.sh DESTINATION [TRANSFORMERS_ARCHIVE]
# DESTINATION must be outside the model folders. It becomes private to this
# user. The wheels need about 15 GB. Without an archive, it is downloaded.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
revision=c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c
digest=a8e5b0a250af2b4533df3ae176fd48cb61fd6a1d8370347a0c601f4cdfa914ee
archive=transformers-$revision.tar.gz
[ $# -ge 1 ] || { echo "usage: $0 DESTINATION [TRANSFORMERS_ARCHIVE]" >&2; exit 2; }
command -v uv >/dev/null || { echo "install uv first" >&2; exit 1; }
umask 077
mkdir -p -- "$1"
chmod 700 -- "$1"
root=$(CDPATH= cd -- "$1" && pwd -P)
if [ $# -ge 2 ]; then
  cp -- "$2" "$root/$archive"
elif [ ! -f "$root/$archive" ]; then
  curl -fL -o "$root/$archive" "https://github.com/huggingface/transformers/archive/$revision.tar.gz"
fi
echo "$digest  $root/$archive" | sha256sum -c --quiet -
cp -- "$here/pyproject.toml" "$here/uv.lock" "$root/"
uv sync --project "$root" --python 3.12.13 --locked --no-dev
"$root/.venv/bin/python" -I -B -c 'import torch, transformers
assert torch.version.hip, "not a ROCm build"
print("torch", torch.__version__, "transformers", transformers.__version__)'
