"""Unit tests for tools/brewery-agent URL validation, BREWERY_URL default, and SSE timeout."""

import contextlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

CLI = Path(__file__).resolve().with_name("brewery-agent")


def load_agent():
    loader = importlib.machinery.SourceFileLoader("brewery_agent_mod", str(CLI))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class BreweryAgentTests(unittest.TestCase):
    @contextlib.contextmanager
    def server(self, content=b"{}", mime="application/json"):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                calls.append((self.command, self.path, dict(self.headers)))
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.end_headers()
                self.wfile.write(content)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
            thread = threading.Thread(target=http.serve_forever)
            thread.start()
            try:
                yield http.server_port, calls
            finally:
                http.shutdown()
                thread.join()

    def test_loopback_accepts_localhost_and_loopback_ips_only(self):
        mod = load_agent()
        for good in (
            "http://localhost:4141",
            "http://LOCALHOST:4141/",
            "http://127.0.0.1:4141",
            "http://[::1]:4141",
        ):
            with self.subTest(good=good):
                self.assertTrue(mod.loopback(good).startswith("http://"))
        for bad in (
            "https://localhost:4141",
            "http://localhost",
            "http://localhost.example.com:4141",
            "http://192.0.2.1:4141",
            "http://user@localhost:4141",
            "http://localhost:4141/api",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(Exception):
                    mod.loopback(bad)

    def test_localhost_url_and_brewery_url_env_default(self):
        with self.server(b'{"ok":true}') as (port, calls):
            base_env = {k: v for k, v in os.environ.items() if k != "BREWERY_URL"}
            out = subprocess.run(
                [sys.executable, "-B", str(CLI), "state"],
                env={**base_env, "BREWERY_URL": f"http://localhost:{port}"},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(json.loads(out.stdout), {"ok": True})
            self.assertEqual(len(calls), 1)

            # Explicit --url overrides BREWERY_URL.
            out = subprocess.run(
                [sys.executable, "-B", str(CLI), "--url", f"http://127.0.0.1:{port}", "state"],
                env={**base_env, "BREWERY_URL": "https://example.org:443"},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(len(calls), 2)

            # Invalid BREWERY_URL without --url is rejected by loopback().
            bad = subprocess.run(
                [sys.executable, "-B", str(CLI), "state"],
                env={**base_env, "BREWERY_URL": "https://example.org:443"},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("loopback", bad.stderr)

    def test_events_stream_uses_no_socket_timeout(self):
        mod = load_agent()
        seen_timeouts = []

        class FakeResponse:
            status = 200

            class headers:
                @staticmethod
                def get_content_type():
                    return "text/event-stream"

            def __init__(self):
                self._lines = iter(
                    [
                        b"id: 2\n",
                        b"event: change\n",
                        b'data: {"id":2,"kind":"job.updated"}\n',
                        b"\n",
                    ]
                )

            def readline(self, _limit):
                return next(self._lines, b"")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class FakeOpener:
            def open(self, req, timeout="UNSET"):
                seen_timeouts.append((req.full_url, timeout))
                return FakeResponse()

        with (
            mock.patch.object(mod, "build_opener", return_value=FakeOpener()),
            mock.patch.object(
                sys,
                "argv",
                ["brewery-agent", "--url", "http://localhost:4141", "events", "--after", "1", "--limit", "1"],
            ),
        ):
            rc = mod.main()
        self.assertEqual(rc, 0)
        self.assertEqual(seen_timeouts, [("http://localhost:4141/api/events?after=1", None)])


if __name__ == "__main__":
    unittest.main()
