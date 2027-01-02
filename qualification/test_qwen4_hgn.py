import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import qwen4_hgn


class Qwen4Hgn(unittest.TestCase):
    def test_conversion_rejects_wrong_vision_template_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "vision.header"
            reference.write_bytes(b"untrusted")
            with self.assertRaisesRegex(ValueError, "vision header"):
                qwen4_hgn.convert(root, root, "edited", reference, ["/not/an/executable"])

    def test_native_quant_requires_explicit_calibration_and_fresh_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models, source = root / "models", root / "source"
            models.mkdir()
            source.mkdir()
            text = root / "calibration.txt"
            text.write_text("fixture")
            for name in ("qwen4-35b-a3b-ht4.hgn", "qwen4-35b-a3b-ht4-ngram.hgn"):
                (models / name).write_bytes(b"fixture")
            (models / "tokenizer").mkdir()
            command = qwen4_hgn.quant_command(Path("/usr/bin/true"), source, models, text, "edited")
            self.assertEqual(command[1:3], ["quant", str(source)])
            self.assertIn(str(text), command)
            self.assertIn(str(models), command)
            for name in ("../bad", "qwen4-35b-a3b-ht4", "--bad"):
                with self.assertRaises(ValueError):
                    qwen4_hgn.quant_command(Path("/usr/bin/true"), source, models, text, name)
            (models / "edited-ngram.hgn").touch()
            with self.assertRaisesRegex(ValueError, "exists"):
                qwen4_hgn.quant_command(Path("/usr/bin/true"), source, models, text, "edited")

    def test_inspect_validates_all_source_shapes_without_tokenizer_or_gpu(self):
        evidence = Path(__file__).resolve().parents[1] / "native/strata/evidence"
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            for name in ("config.json", "model.safetensors.index.json"):
                (source / name).write_bytes((evidence / ("edited." + name)).read_bytes())
            for path in evidence.glob("*.safetensors.header.json"):
                raw = path.read_bytes()
                size = max(t["data_offsets"][1] for k, t in json.loads(raw).items() if k != "__metadata__")
                with (source / path.name.removesuffix(".header.json")).open("wb") as f:
                    f.write(struct.pack("<Q", len(raw)) + raw)
                    f.truncate(f.tell() + size)
            report = qwen4_hgn.inspect_source(source)
            self.assertEqual(report["components"]["vision"], 333)
            self.assertEqual(report["components"]["mtp"], 31)
            self.assertFalse(report["runtime_verified"])
            with next(source.glob("*.safetensors")).open("r+b") as f:
                f.truncate(256)
            with self.assertRaises(ValueError):
                qwen4_hgn.inspect_source(source)

    def test_native_plan_requires_all_four_components(self):
        evidence = Path(__file__).resolve().parents[1] / "native/strata/evidence"
        config = json.loads((evidence / "edited.config.json").read_bytes())
        mapping = json.loads((evidence / "edited.model.safetensors.index.json").read_bytes())["weight_map"]
        plan = qwen4_hgn.component_plan(config, mapping)
        self.assertEqual(plan, {"trunk": 974, "vision": 333, "mtp": 31, "lookup": 128})
        for prefix in ("mtp.", "model.visual.", qwen4_hgn.PREFIX):
            bad = mapping.copy()
            del bad[next(k for k in mapping if k.startswith(prefix))]
            with self.assertRaisesRegex(ValueError, "component"):
                qwen4_hgn.component_plan(config, bad)

    def test_lookup_checks_source_order_and_fp8_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = [qwen4_hgn.PREFIX + str(i) + ".weight" for i in range(2)]
            header = {
                n: dict(dtype="BF16", shape=[1, 2], data_offsets=[4 * i, 4 * i + 4])
                for i, n in enumerate(names)
            }
            raw = json.dumps(header).encode()
            shard = root / "model.safetensors"
            shard.write_bytes(
                struct.pack("<Q", len(raw)) + raw + struct.pack("<4H", 0x3F80, 0xC000, 0x4000, 0x4080)
            )
            lookup = root / "lookup.hgn"
            payload = bytes([0x40, 0xC8, 0x48, 0x50]) + struct.pack("<f", 0.5)
            head = struct.pack("<4sI4Q64s", b"HGN1", 2, 1, 104, 320, 384, b"test-ngram")

            def write(data):
                a, b = struct.unpack("<II", data)
                entry = struct.pack(
                    "<96sII4QQQII",
                    b"layers.1.ple.ngram_embedding.weight",
                    10,
                    3,
                    2,
                    1,
                    2,
                    0,
                    320,
                    len(data),
                    a ^ b,
                    0,
                )
                lookup.write_bytes((head + entry).ljust(320, b"\0") + data + bytes(56))

            write(payload)
            mapping = {n: shard.name for n in reversed(names)}
            self.assertEqual(qwen4_hgn.check_lookup(root, mapping, lookup, (2, 1, 2)), 4)
            write(payload[2:4] + payload[:2] + payload[4:])
            with self.assertRaisesRegex(ValueError, "lookup mismatch"):
                qwen4_hgn.check_lookup(root, mapping, lookup, (2, 1, 2))
