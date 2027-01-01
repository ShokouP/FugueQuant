"""Private format directory, packet identity and refusal behavior."""

import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fuguequant as fq
from fuguequant.gguf import GgufSource, build_header
from fuguequant.gguf_native import export


def template(path, arrays, *, reserved=False):
    file_type = 32 if any(v.dtype == np.uint16 for v in arrays.values()) else 0
    metadata = {
        "general.file_type": (4, struct.pack("<I", file_type)),
        "general.architecture": (8, struct.pack("<Q", 7) + b"test-fq"),
    }
    if reserved:
        metadata["fuguequant.abi"] = (4, struct.pack("<I", 42))
    tensors = {k: (30 if v.dtype == np.uint16 else 0, v.shape, v.nbytes) for k, v in arrays.items()}
    h, loc, n = build_header(metadata, tensors)
    raw = bytearray(n)
    raw[: len(h)] = h
    for name, v in arrays.items():
        raw[loc[name] : loc[name] + v.nbytes] = v.tobytes()
    path.write_bytes(raw)


class PrivateGGUF(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.template = Path(temp.name) / "template.gguf"
        self.out = Path(temp.name) / "out.gguf"

    def test_all_packets_unchanged(self):
        for d, kind in [(16, 144), (32, 145), (64, 146), (128, 147)]:
            x = np.linspace(-0.5, 0.5, 2048, dtype="<f4").reshape(2, 1024)
            if d == 128:
                x = fq.bf16_bits(x).reshape(16, 128)
            template(self.template, {"matrix": x})
            data = fq.dumps({"w": x}, roles={"w": d}, profile="qm41" if d == 128 else "standard")
            dest = self.out.with_name(f"{d}.gguf")
            info = fq.decompress(
                data,
                dest,
                template=self.template,
                private_gguf=True,
                names={"w": "matrix"},
                expected_sha256=hashlib.sha256(data).hexdigest(),
            )
            self.assertEqual(info["native_tiers"], {"matrix": d})
            blob = dest.read_bytes()
            self.assertEqual(info["bytes"], len(blob))
            self.assertEqual(hashlib.sha256(blob).hexdigest(), info["sha256"])
            head = blob[: info["header_bytes"]]
            self.assertIn(b"fuguequant.abi", head)
            self.assertIn(b"fq-packet-v1", head)
            self.assertNotIn(b"general.file_type", head)
            self.assertIn(b"matrix" + struct.pack("<IQQIQ", 2, *x.shape[::-1], kind, 0), head)
            with fq.open(data) as r:
                payload = b"".join(data[g.offset : g.offset + g.size] for g in r.runs["w"])
            self.assertEqual(blob[len(head) :], payload + bytes(-len(payload) % 32))
            with self.assertRaises(ValueError), GgufSource(dest):
                self.fail("must not be parsed as floating GGUF")

    def test_fallback_is_explicit(self):
        arrays = {
            "w": np.arange(2048, dtype="f4").reshape(2, 1024) / 3200.0,
            "tail": np.ones((3, 71), "f4"),
            "raw": np.arange(6, dtype="f4"),
        }
        template(self.template, arrays)
        data = fq.dumps(arrays, roles={"w": 16, "tail": 32, "raw": 0})
        with self.assertRaisesRegex(ValueError, "unaligned"):
            export(data, self.template, self.out)
        self.assertFalse(self.out.exists())
        with fq.open(data) as r:
            out = export(r, self.template, self.out, fallback="float")
            self.assertEqual(out["float_fallbacks"], ["tail"])
            self.assertEqual(out["native_tiers"], {"w": 16})
            blob = self.out.read_bytes()
            self.assertIn(r.tensor("tail").tobytes(), blob)
            self.assertIn(arrays["raw"].tobytes(), blob)
        with self.assertRaises(FileExistsError):
            export(data, self.template, self.out, fallback="float")
        self.assertEqual(self.out.read_bytes(), blob)

    def test_mixed_and_raw_only(self):
        arr = {"w": np.ones((2, 1024), "f4")}
        template(self.template, arr)
        p = fq.plan(arr, budget=0, roles={"w": 32})
        data = fq.dumps(arr, roles={"w": 32}, cap=p.minimum_bytes + 262)
        with self.assertRaisesRegex(ValueError, "mixed tiers"):
            export(data, self.template, self.out)
        for blob in [data, fq.dumps(arr, roles={"w": 0})]:
            with self.assertRaisesRegex(ValueError, "no packet"):
                export(blob, self.template, self.out, fallback="float")
        self.assertFalse(self.out.exists())

    def test_metadata_and_packet_checks(self):
        arr = {"w": np.ones((2, 1024), "f4")}
        data = fq.dumps(arr, roles={"w": 32})
        template(self.template, arr, reserved=True)
        with self.assertRaisesRegex(ValueError, "reserved"):
            export(data, self.template, self.out)
        template(self.template, arr)
        with self.assertRaises(ValueError):
            export(data[:-2] + b"\x00\x7e", self.template, self.out)
        with self.assertRaises(ValueError):
            export(data, self.template, self.out, expected_sha256="0" * 64)
        with self.assertRaises(ValueError):
            export(data, self.template, self.out, names={"w": "other"})
        self.assertFalse(self.out.exists())
