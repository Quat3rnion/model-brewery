"""Settings requests through the admission scripts of the two gated local workers."""

import os
import unittest
from unittest.mock import patch

import local_components
import local_gguf


class Settings(unittest.TestCase):
    def test_settings_pass_the_gate_as_plain_requests_and_fixed_tools_are_refused(self):
        for ops, gate in ((local_components, "validate_job"), (local_gguf, "check")):
            with self.subTest(ops=ops.__name__):
                ops.precheck({"op": "protocol"})
                ops.precheck({"op": "settings_probe", "settings": {"overrides": {"cpu_threads": 8}}})
                changed = {"overrides": {"tools": {"gguf_quantizer": {"path": "/usr/bin/true"}}}}
                for op in ("settings_probe", "prepare_configured"):
                    with self.assertRaisesRegex(ValueError, "tool paths cannot change"):
                        ops.precheck({"op": op, "action": "start", "job": {}, "settings": changed})
                # A configured job meets the same job checks as a plain one.
                with patch.object(ops, gate, side_effect=ValueError("job check")) as check:
                    with (
                        patch.object(local_gguf, "job_config", return_value=None),
                        self.assertRaisesRegex(ValueError, "job check"),
                    ):
                        ops.precheck(
                            {
                                "op": "prepare_configured",
                                "action": "start",
                                "job": {"kind": "inspect"},
                                "settings": {"overrides": {}},
                            }
                        )
                    self.assertEqual(check.call_count, 1)
                with self.assertRaises(ValueError):
                    ops.precheck({"op": "cleanup"})

    def test_the_thread_setting_reaches_the_engine(self):
        for ops in (local_components, local_gguf):
            for text, wanted in (("12", "12"), (None, "4")):
                env = {k: v for k, v in os.environ.items() if k != "BREWERY_CPU_THREADS"}
                with patch.dict(
                    os.environ, {**env, **({"BREWERY_CPU_THREADS": text} if text else {})}, clear=True
                ):
                    self.assertEqual(ops.cpu_threads(), wanted)
            for bad in ("0", "x", "4;id", "99999"):
                with patch.dict(os.environ, {"BREWERY_CPU_THREADS": bad}), self.assertRaises(ValueError):
                    ops.cpu_threads()


if __name__ == "__main__":
    unittest.main()
