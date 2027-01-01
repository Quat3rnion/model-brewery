"""Upload an explicit file list. Start with Python isolated mode and a private cwd."""

import ctypes
import json
import os
import sys
import threading
import time
from pathlib import Path

# Exit codes: 3 import, 4 refused, 5 the branch moved, 6 transport.
try:
    import huggingface_hub  # noqa: F401
except ImportError:
    sys.exit(3)

if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
    sys.exit(1)

request = json.load(sys.stdin)
files = list(request["files"])
file_sizes = request.get("file_sizes") or {}
total_bytes = sum(int(v) for v in file_sizes.values() if isinstance(v, int) and v >= 0)
progress_path = request.get("progress_file")


class _UploadTracker:
    def __init__(self, path, names, total):
        self._path = path
        self._names = list(names)
        self._by_base = {Path(name).name: name for name in names}
        self._name_set = set(names)
        self._total = total
        self._lock = threading.Lock()
        self._bars = {}
        self._done_files = set()
        self._bytes = 0
        self._current_file = names[0] if names else None
        self._last_write = 0.0
        self._last_bytes = 0

    def match_file(self, desc):
        if not isinstance(desc, str) or not desc:
            return None
        cleaned = desc.strip()
        if cleaned in self._name_set:
            return cleaned
        base = Path(cleaned).name
        if base in self._by_base:
            return self._by_base[base]
        for name in self._names:
            if name in cleaned or Path(name).name in cleaned:
                return name
        return None

    def reset(self):
        with self._lock:
            self._bars.clear()
            self._done_files.clear()
            self._bytes = 0
            self._current_file = self._names[0] if self._names else None
            self._write(force=True)

    def on_bar_reset(self, bar_id):
        with self._lock:
            self._bars[bar_id] = 0

    def on_update(self, bar_id, bar_n, matched_file, bar_total):
        if bar_n < 0:
            return
        with self._lock:
            prev_n = self._bars.get(bar_id, 0)
            if bar_n > prev_n:
                self._bars[bar_id] = bar_n
                self._bytes = (
                    min(self._total, self._bytes + (bar_n - prev_n))
                    if self._total > 0
                    else self._bytes + (bar_n - prev_n)
                )
            if matched_file is not None:
                self._current_file = matched_file
                if bar_total is not None and bar_total > 0 and bar_n >= bar_total:
                    self._done_files.add(matched_file)
            self._write(force=False)

    def on_close(self, bar_id, matched_file, bar_n, bar_total):
        with self._lock:
            if matched_file is not None and (bar_total is None or bar_n >= bar_total):
                self._done_files.add(matched_file)
            self._bars.pop(bar_id, None)
            self._write(force=True)

    def finish(self):
        with self._lock:
            if self._total > 0:
                self._bytes = self._total
            self._done_files.update(self._names)
            self._write(force=True)

    def _write(self, force):
        if not self._path:
            return
        now = time.monotonic()
        pct_delta = self._total > 0 and abs(self._bytes - self._last_bytes) * 100 >= self._total
        if not force and not pct_delta and (now - self._last_write) < 1.0:
            return
        payload = {
            "bytes_uploaded": int(self._bytes),
            "files_completed": len(self._done_files),
            "current_file": self._current_file,
        }
        tmp = f"{self._path}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            os.replace(tmp, self._path)
            self._last_write = now
            self._last_bytes = self._bytes
        except OSError:
            pass


tracker = _UploadTracker(progress_path, files, total_bytes)


def _patch_tqdm_references(orig_tqdm, tracked_tqdm):
    for mod in list(sys.modules.values()):
        if mod is None or not getattr(mod, "__name__", "").startswith("huggingface_hub"):
            continue
        try:
            items = list(vars(mod).items())
        except TypeError:
            continue
        for attr, value in items:
            if attr.startswith("__") and attr.endswith("__"):
                continue
            if value is orig_tqdm:
                try:
                    setattr(mod, attr, tracked_tqdm)
                except Exception:
                    pass


def _install_progress_hook():
    try:
        import huggingface_hub.utils.tqdm as hf_tqdm_mod
    except Exception:
        return None
    orig_tqdm = getattr(hf_tqdm_mod, "tqdm", None)
    if orig_tqdm is None:
        return None

    class _TrackedTqdm(orig_tqdm):
        def __init__(self, *args, **kwargs):
            self._brewery_is_bytes = kwargs.get("unit") == "B" or kwargs.get("unit_scale") is True
            self._brewery_file = tracker.match_file(kwargs.get("desc"))
            self._brewery_n = float(kwargs.get("initial") or 0)
            self._brewery_total = kwargs.get("total")
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            res = super().update(n)
            if self._brewery_is_bytes and isinstance(n, (int, float)) and n > 0:
                self._brewery_n += n
                tracker.on_update(
                    id(self),
                    int(self._brewery_n),
                    self._brewery_file,
                    self._brewery_total,
                )
            return res

        def reset(self, total=None):
            self._brewery_n = 0.0
            if total is not None:
                self._brewery_total = total
            if self._brewery_is_bytes:
                tracker.on_bar_reset(id(self))
            return super().reset(total=total)

        def close(self):
            if self._brewery_is_bytes:
                tracker.on_close(
                    id(self),
                    self._brewery_file,
                    int(self._brewery_n),
                    self._brewery_total,
                )
            return super().close()

    hf_tqdm_mod.tqdm = _TrackedTqdm
    _patch_tqdm_references(orig_tqdm, _TrackedTqdm)
    return orig_tqdm, _TrackedTqdm


_tqdm_hook = _install_progress_hook()

try:
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import HfHubHTTPError
except ImportError:
    sys.exit(3)

if _tqdm_hook is not None:
    _patch_tqdm_references(*_tqdm_hook)

hub = HfApi(endpoint=request["endpoint"], token=request["token"])
for attempt in range(3):
    tracker.reset()
    try:
        # Keep the original head as the parent on retry. If the previous
        # request committed but its reply was lost, this cannot commit twice.
        result = hub.create_commit(
            repo_id=request["repo"],
            repo_type="model",
            revision="main",
            parent_commit=request["parent"],
            commit_message="Publish verified Brewery artifact",
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(Path.cwd() / name))
                for name in files
            ],
        )
        tracker.finish()
        print(result.oid)
        break
    except HfHubHTTPError as error:
        code = error.response.status_code
        if code in (401, 403):
            sys.exit(4)
        if code in (409, 412):
            sys.exit(5)
        if attempt == 2 or code not in (400, 408, 429, 500, 502, 503, 504):
            sys.exit(6)
    except RuntimeError as error:
        # hf_xet reports transient HTTP 400 as a RuntimeError, not an
        # HfHubHTTPError. Never print its message or storage ticket.
        if attempt == 2 or not any(
            marker in str(error)
            for marker in (
                "HTTP status client error (400",
                "HTTP status server error (5",
                "status: 400",
                "status code: 400",
            )
        ):
            sys.exit(6)
    time.sleep(2**attempt)
