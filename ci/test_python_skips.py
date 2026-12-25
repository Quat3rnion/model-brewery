import unittest

from qualification import run_python_tests as runner


class ExpectedSkips(unittest.TestCase):
    def test_ci_rejects_a_skip_that_is_not_listed(self):
        skipped = ["tools/test_train_sae.py", "tools/test_provision.py"]
        self.assertEqual(runner.unexpected_skips(skipped, {"CI": "true"}),
                         ["tools/test_provision.py"])

    def test_a_host_outside_ci_may_skip_any_file(self):
        self.assertEqual(runner.unexpected_skips(["tools/test_provision.py"], {}), [])


if __name__ == "__main__":
    unittest.main()
