"""Run Library inspection against a fresh loopback controller, worker and engine."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from managed_safetensors_smoke import fixture, write_fixture
from managed_weight_smoke import HOST, REPO, controller, request, save

from acceptance_common import require


def run(root, bins, python, web):
    (root / "bin").symlink_to(bins)
    (root / "worker").mkdir(mode=0o700)
    source = root / "inputs" / "unknown-architecture"
    write_fixture(source, fixture("hf"))
    save(
        root / "worker.json",
        {
            "root": str(root / "worker"),
            "source_roots": [str(source.parent)],
            "engine": str(bins / "brewery-engine"),
            "engine_env": {
                "BREWERY_INSPECT_PYTHON": str(python),
                "BREWERY_INSPECT_TOOL": str(REPO / "tools/portable_inspect.py"),
            },
        },
    )
    save(
        root / "dispatch.json",
        {
            "hosts": {
                HOST: {
                    "local": True,
                    "worker": str(bins / "brewery-worker"),
                    "config": str(root / "worker.json"),
                    "capabilities": {"portable_inspect": True},
                }
            }
        },
    )
    for key in list(os.environ):
        if key.startswith("BREWERY_"):
            del os.environ[key]
    os.environ["BREWERY_WEB_DIST"] = str(web)
    with controller(root, 0) as url:
        require(not url.endswith(":4141"))
        state, _ = request(url, "state")
        require(state["hosts"][0]["capabilities"].get("portable_inspect"), "missing inspector")
        request(url, "models", {"host": HOST, "kind": "hf", "path": str(source), "name": "Portable fixture"})
        subprocess.run(
            [
                "node",
                "--input-type=module",
                "-e",
                """
            import { chromium, expect } from '@playwright/test';
            const browser = await chromium.launch();
            try {
                const page = await browser.newPage();
                await page.goto(process.argv[1] + '/#/library');
                await page.getByRole('button', {name: /Inspect weights of Portable fixture/}).click();
                const panel = page.getByRole('region', {name: 'Inspect weights'});
                try {
                    await panel.getByRole('button', {name: 'Select layer.indices'}).click({timeout: 20000});
                    await panel.getByRole('button', {name: 'Read values'}).click();
                    await expect(panel).toContainText('-3, 18014398509481985', {timeout: 20000});
                } catch (error) {
                    console.error(await panel.innerText());
                    throw error;
                }
            } finally { await browser.close(); }
        """,
                url,
            ],
            cwd=REPO / "web",
            timeout=90,
            check=True,
        )
        state, _ = request(url, "state")
        require(
            len(state["jobs"]) == 2
            and all(j["kind"] == "portable_inspect" and j["state"] == "succeeded" for j in state["jobs"])
        )
        print("Library inventory and exact I64 slice passed on a fresh worker.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--web", type=Path, default=REPO / "web/dist")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir="/arboretum", prefix="portable-smoke-") as tmp:
        run(Path(tmp), args.bin_dir.resolve(strict=True), args.python.absolute(), args.web.absolute())
