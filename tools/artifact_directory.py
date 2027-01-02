"""Publish a new artifact directory in one step, or not at all."""

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import tempfile


def _sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def new_directory(output):
    """Yield a private sibling directory. It becomes `output` only on success."""
    output = Path(output)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        yield stage
        for path in stage.iterdir():
            _sync(path)
        umask = os.umask(0)
        os.umask(umask)
        stage.chmod(0o777 & ~umask)
        _sync(stage)
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    _sync(output.parent)
