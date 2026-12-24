"""Upload an explicit file list. Start with Python isolated mode and a private cwd."""
import ctypes
import json
import sys
import time
from pathlib import Path

# Exit codes: 3 import, 4 refused, 5 the branch moved, 6 transport.
try:
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import HfHubHTTPError
except ImportError:
    sys.exit(3)

if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
    sys.exit(1)

request = json.load(sys.stdin)
hub = HfApi(endpoint=request["endpoint"], token=request["token"])
for attempt in range(3):
    try:
        # Keep the original head as the parent on retry. If the previous
        # request committed but its reply was lost, this cannot commit twice.
        result = hub.create_commit(
            repo_id=request["repo"], repo_type="model", revision="main",
            parent_commit=request["parent"], commit_message="Publish verified Brewery artifact",
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(Path.cwd() / name))
                for name in request["files"]
            ],
        )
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
        if attempt == 2 or not any(marker in str(error) for marker in (
            "HTTP status client error (400", "HTTP status server error (5",
            "status: 400", "status code: 400",
        )):
            sys.exit(6)
    time.sleep(2 ** attempt)
