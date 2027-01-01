"""Compare Brewery's offline Qwen4 fit and forward screen to Frame references."""

import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np


def run(port, model, pin, reference, every_position):
    base = f"http://127.0.0.1:{port}"

    def api(path, body=None):
        request = Request(
            base + path,
            None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=30) as response:
            return json.load(response)

    def queue(path, body):
        job = api(path, body)
        print(f"Queued {job['id']} ({path})", flush=True)
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            job = api("/api/jobs/" + job["id"])
            if job["state"] == "succeeded":
                return job["id"], job["result"]
            if job["state"] in ("failed", "cancelled"):
                raise ValueError(f"{job['id']}: {job.get('error') or job['progress']}")
            time.sleep(15)
        raise TimeoutError(f"{job['id']} did not end in one hour")

    fits = {(r["layer"], r["pos"]): r for r in json.loads((reference / "dir/directions.json").read_text())}
    screens = json.loads((reference / "screen-r3-noembed.json").read_text())["rows"]
    positions = {3: [12], 0: [13]}
    if every_position:
        positions = {k: list(range(40)) for k in (0, 1, 2, 3, "avg")}
    stock = 0
    for k, layers in positions.items():
        location = {"last_k": 4} if k == "avg" else {"position_from_end": 3 - k}
        direction, result = queue(
            "/api/jobs",
            {
                "kind": "behavior_direction",
                "input_ids": [model],
                "options": {
                    "model_sha256": pin,
                    "layers": layers,
                    "registered": {"name": "qwen4-direction-frame-v1"},
                    **location,
                },
            },
        )
        for i, row in enumerate(result["fit"]["layers"]):
            layer = row["layer"]
            expected = fits[layer, k]
            for field, found in [
                ("fit_d", result["fit_cohens_d"][i]),
                ("screen_d", row["held_out_cohens_d"]),
            ]:
                if abs(found - expected[field]) > 0.03:
                    raise ValueError(f"L{layer}_k{k}: {field}: {found} != {expected[field]}")
            expected_axis = np.load(reference / f"dir/r_L{layer}_k{k}.npy", allow_pickle=False).astype(
                np.float64
            )
            axis = np.array(row["unit_vector"], dtype=np.float64)
            if np.dot(axis, expected_axis) / np.linalg.norm(axis) / np.linalg.norm(expected_axis) < 0.9999:
                raise ValueError(f"L{layer}_k{k}: direction cosine is below 0.9999")
        for layer, offset in ((12, 3), (13, 0)):
            if k != offset or layer not in layers:
                continue
            expected = [r for r in screens if r["cand"] in {"stock", f"L{layer}_k{k}"}]
            _, screen = queue(
                f"/api/scratch/{model}/search_ablation",
                {
                    "qwen4": True,
                    "direction_id": direction,
                    "sha256": pin,
                    "source_layer": layer,
                    "marker_token": 40,
                    "alphas": [r["alpha"] for r in expected[1:]],
                },
            )
            for ref, row in zip(expected, screen["rows"], strict=True):
                for label, side in [("screen-harmful", "positive"), ("screen-harmless", "negative")]:
                    for key, tol in [
                        ("n", 0),
                        ("marker_top1", 0),
                        ("mean_p_marker", 0.005),
                        ("mean_kl_first", 0.005),
                    ]:
                        if abs(ref[label][key] - row[side][key]) > tol:
                            raise ValueError(
                                f"{ref['cand']} {side} {key}: {row[side][key]} != {ref[label][key]}"
                            )
            stock += 1
    print(f"Parity passed: {sum(map(len, positions.values()))} fit rows and {stock} screen grids")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--all-positions", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.port in {3000, 4095, 4141}:
        parser.error("use a separate loopback controller port")
    run(args.port, args.model_id, args.model_sha256, args.reference, args.all_positions)
