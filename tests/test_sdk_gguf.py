"""Ordinary GGUF v3 interop, including independent records and bad layouts."""

import json
import struct
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import fuguequant as fq
from fuguequant.core import write_file
from fuguequant.gguf import GgufSource, atomic_output, build_header, export, metadata_only


def _text(value):
    return struct.pack("<Q", len(value)) + value


def _meta():
    return {
        "general.architecture": (8, _text(b"llama")),
        "general.alignment": (4, struct.pack("<I", 64)),
        "general.file_type": (4, struct.pack("<I", 1)),
        "tokenizer.ggml.tokens": (9, struct.pack("<IQ", 8, 2) + _text(b"hi") + _text(b"\xff")),
        "tokenizer.ggml.scores": (9, struct.pack("<IQff", 6, 2, -0.0, -2.3)),
        "custom.flag": (7, b"\1"),
        "custom.date": (10, struct.pack("<Q", 2**40)),
    }


def _fixture():
    # Independent wire writer. Tensor order differs from FQ's lexical order.
    arrays = {
        "x.weight": np.linspace(-0.9, 0.78, 2048, dtype="<f2").reshape(32, 64),
        "b.weight": fq.bf16_bits(np.linspace(-2.3, 1.5, 105)).reshape(3, 5, 7),
        "a.weight": np.arange(7, dtype="<f4"),
        "c.weight": np.arange(3, dtype="<f8"),
    }
    meta = _meta()
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(arrays), len(meta)))
    for key, (tag, raw) in meta.items():
        header.extend(_text(key.encode()) + struct.pack("<I", tag) + raw)
    body = bytearray()
    for (key, data), kind in zip(arrays.items(), (1, 30, 0, 28), strict=True):
        header.extend(_text(key.encode()) + struct.pack("<I", data.ndim))
        header.extend(struct.pack(f"<{data.ndim}Q", *data.shape[::-1]))
        header.extend(struct.pack("<IQ", kind, len(body)))
        body.extend(data.tobytes())
        body.extend(bytes(-len(body) % 64))
    header.extend(bytes(-len(header) % 64))
    return arrays, bytes(header), bytes(body)


class GgufTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "work" / "hub-next"
        root.mkdir(parents=True, exist_ok=True)
        tmp = TemporaryDirectory(prefix="gguf-", dir=root)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.template = self.tmp / "source.gguf"
        self.out = self.tmp / "result.gguf"
        self.fq = self.tmp / "packed.fq"
        self.arrays, self.header, self.body = _fixture()
        self.template.write_bytes(self.header + self.body)

    def test_slices_shapes_metadata_and_bounded_access(self):
        with GgufSource(self.template) as src:
            self.assertEqual(src.header_bytes, len(self.header))
            self.assertEqual(src.alignment, 64)
            self.assertEqual(src.metadata, _meta())
            self.assertEqual(src.specs["x.weight"], ("F16", (32, 64)))
            self.assertEqual(src.specs["b.weight"], ("BF16", (3, 5, 7)))
            self.assertEqual(src.specs["a.weight"], ("F32", (7,)))
            self.assertEqual(src.specs["c.weight"], ("F64", (3,)))
            for name, array in self.arrays.items():
                result = src.read(name, 1, array.size - 1)
                self.assertEqual(result.dtype, array.dtype)
                self.assertTrue(result.flags.c_contiguous)
                np.testing.assert_array_equal(result, array.ravel()[1:])
                self.assertEqual(src.read(name, array.size, 0).size, 0)
            for start, count in ((-1, 1), (3, 1), (0, -1), (0.0, 1), (False, 1)):
                with self.assertRaises(ValueError):
                    src.read("c.weight", start, count)
        with self.assertRaisesRegex(ValueError, "closed"):
            src.read("x.weight", 0, 1)

    def test_roundtrip_file_receipt_and_names(self):
        with GgufSource(self.template) as src:
            info = write_file(src, fq.plan_specs(src.specs), self.fq)
        self.assertEqual(self.fq.read_bytes(), fq.dumps(self.arrays))
        receipt = export(self.fq, self.template, self.out, expected_sha256=info["sha256"])
        blob = self.out.read_bytes()
        self.assertEqual(receipt["sha256"], sha256(blob).hexdigest())
        self.assertEqual(receipt["header_bytes"], len(self.header))
        self.assertEqual(receipt["payload_bytes"], sum(x.nbytes for x in self.arrays.values()))
        self.assertEqual(receipt["padding_bytes"], len(self.body) - receipt["payload_bytes"])
        self.assertEqual(receipt["bytes"], len(blob))
        self.assertEqual(blob[: len(self.header)], self.header)
        self.assertEqual(metadata_only(self.out), _meta())
        self.assertNotEqual(blob, self.template.read_bytes())
        with GgufSource(self.out) as restored:
            for key, data in fq.unpack(self.fq, native=True).items():
                self.assertEqual(data.tobytes(), restored.read(key, 0, data.size).tobytes())
        renamed = self.arrays.copy()
        renamed["source.w"] = renamed.pop("x.weight")
        dest = self.tmp / "alias.gguf"
        fq.decompress(
            fq.dumps(renamed), dest, template=self.template, names={"source.w": "x.weight"}
        )
        self.assertEqual(dest.read_bytes(), blob)

    def test_sdk_plan_compress_restore_and_errors(self):
        with patch.object(GgufSource, "read", side_effect=AssertionError("planning read payload")):
            plan = fq.plan(self.template)
        self.assertEqual(plan.source_bytes, sum(x.nbytes for x in self.arrays.values()))
        self.assertEqual(plan.actual_bytes, len(fq.dumps(self.arrays)))
        with GgufSource(self.template) as src:
            self.assertEqual(fq.plan(src).receipt(), plan.receipt())
            bill = fq.compress(src, self.fq, expected_header_sha256=plan.receipt()["header_sha256"])
            src.check_stamps()
        self.assertEqual(self.fq.read_bytes(), fq.dumps(self.arrays))
        for options in (
            {},
            {"template": self.template, "graph": self.template},
            {"template": self.template, "max_shard_size": 500},
            {"template": self.template, "private_gguf": "no"},
        ):
            with self.assertRaises(ValueError):
                fq.decompress(self.fq, self.out, **options)
            self.assertFalse(self.out.exists())
        receipt = fq.decompress(
            self.fq, self.out, template=self.template, expected_sha256=bill["sha256"]
        )
        self.assertEqual(receipt["bytes"], self.template.stat().st_size)
        self.assertEqual(receipt["sha256"], sha256(self.out.read_bytes()).hexdigest())
        self.assertEqual(metadata_only(self.out), metadata_only(self.template))

    def test_cli(self):
        from fuguequant.__main__ import main

        for args in (
            ["plan", str(self.template)],
            ["compress", str(self.template), "-o", str(self.fq)],
            ["decompress", str(self.fq), "-o", str(self.out), "--template", str(self.template)],
        ):
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(args), 0)
            self.assertGreater(json.loads(out.getvalue())["bytes"], 0)
        self.assertEqual(self.fq.read_bytes(), fq.dumps(self.arrays))
        self.assertEqual(self.out.read_bytes()[: len(self.header)], self.header)

    def test_borrowed_reader_and_sha(self):
        data = fq.dumps(self.arrays)
        with fq.open(data) as reader:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                export(reader, self.template, self.out, expected_sha256="00" * 32)
            with self.assertRaises(ValueError):
                export(reader, self.template, self.out, timeout=1)
            self.assertFalse(self.out.exists())
            export(reader, self.template, self.out, expected_sha256=sha256(data).hexdigest())
            self.assertEqual(reader.tensor("x.weight").shape, (32, 64))

    def test_refuses_partial_or_implicit_conversion(self):
        x = self.arrays["x.weight"]
        for changed, names in (
            ({"x.weight": x}, None),
            ({**self.arrays, "extra.weight": x}, None),
            ({**self.arrays, "x.weight": x.T}, None),
            ({**self.arrays, "x.weight": x.astype("<f4")}, None),
            (self.arrays, {"x.weight": "b.weight"}),
            (self.arrays, {"unknown": "x.weight"}),
            (self.arrays, ["x.weight"]),
        ):
            with self.assertRaises(ValueError):
                export(fq.dumps(changed), self.template, self.out, names=names)
            self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            export(fq.dumps(self.arrays), self.template, self.fq)

    def test_unreadable_payload_does_not_leave_output(self):
        with fq.open(fq.dumps(self.arrays)) as reader:
            original = reader.read
            calls = []

            def interrupted(name, *args, **kwargs):
                calls.append(name)
                if len(calls) == 2:
                    raise OSError("interruption")
                return original(name, *args, **kwargs)

            with (
                patch.object(reader, "read", side_effect=interrupted),
                self.assertRaisesRegex(OSError, "interruption"),
            ):
                export(reader, self.template, self.out)
            self.assertEqual(calls, ["x.weight", "b.weight"])
        self.assertEqual(list(self.tmp.iterdir()), [self.template])

    def test_concurrent_creation_never_overwritten(self):
        with self.assertRaises(FileExistsError), atomic_output(self.out) as pending:
            pending.write(b"pending")
            self.out.write_bytes(b"winner")
        with self.assertRaises(FileExistsError):
            export(fq.dumps(self.arrays), self.template, self.out)
        self.assertEqual(self.out.read_bytes(), b"winner")
        self.assertFalse(list(self.tmp.glob(".fq-*")))

    def test_changed_file_and_bad_directory(self):
        data = self.header + self.body
        with GgufSource(self.template) as src:
            with self.template.open("ab") as f:
                f.write(b"!")
            with self.assertRaisesRegex(ValueError, "changed"):
                src.read("x.weight", 0, 1)
        name = self.header.index(b"x.weight")
        rank = name + len(b"x.weight")
        kind = rank + 4 + 16
        align = self.header.index(b"general.alignment") + len(b"general.alignment") + 4
        tag = self.header.index(b"general.file_type") + len(b"general.file_type") + 4
        variants = [
            data[:-1],
            data + b"!",
            data[:17],
            b"FUGU" + data[4:],
            data.replace(b"a.weight", b"b.weight"),
            data.replace(b"general.architecture", b"invalid.architecture"),
            data.replace(b"custom.flag", b"split.count"),
            data.replace(b"custom.date", b"custom.flag"),
        ]
        for index, raw in (
            (4, b"\2"),
            (rank, b"\0"),
            (rank, b"\5"),
            (rank + 4, bytes(8)),
            (rank + 4, b"\xff" * 8),
            (kind, b"\2"),
            (kind + 4, b"\1"),
            (align, b"\x18"),
            (tag, b"\0"),
            (tag, b"\7"),
            (len(self.header) - 1, b"\1"),
            (24, b"\xff" * 8),
        ):
            variants.append(data[:index] + raw + data[index + len(raw) :])
        for number, bad in enumerate(variants):
            with self.subTest(case=number):
                self.template.write_bytes(bad)
                with self.assertRaises(ValueError):
                    GgufSource(self.template)

    def test_private_header_helpers_do_not_decode_private_weights(self):
        meta = metadata_only(self.template)
        meta["general.file_type"] = (4, struct.pack("<I", 0xFACE))
        tensors = {"a": (0x9876, (2, 256), 213), "b": (0, (3,), 12)}
        header, offsets, size = build_header(meta, tensors)
        self.assertEqual(offsets, {"a": len(header), "b": len(header) + 256})
        self.assertEqual(size, len(header) + 320)
        self.out.write_bytes(header + bytes(size - len(header)))
        self.assertEqual(metadata_only(self.out), meta)
        with self.assertRaisesRegex(ValueError, "floating"):
            GgufSource(self.out)

    def test_invalid_wire_values_rejected(self):
        for tag, raw in (
            (13, b""),
            (7, b"\2"),
            (8, b"\xff" * 8),
            (9, struct.pack("<IQ", 9, 1)),
            (9, struct.pack("<IQ", 8, 2**60)),
            (6, bytes(5)),
        ):
            with self.assertRaises(ValueError):
                build_header({"key": (tag, raw)}, {})
        for entry in (
            (0, (1,), 2),
            (1, (), 2),
            (1, (-1,), 2),
            (1, (True,), 2),
            (-1, (1,), 1),
            (99, (10,), 2**63),
        ):
            with self.assertRaises(ValueError):
                build_header({}, {"a": entry})
        with self.assertRaises(ValueError):
            build_header({}, {"x" * 64: (0, (1,), 4)})

    @unittest.skipUnless(find_spec("gguf"), "optional gguf package")
    def test_external_writer_and_reader(self):
        import gguf

        src = self.tmp / "external.gguf"
        writer = gguf.GGUFWriter(src, arch="llama")
        try:
            writer.add_custom_alignment(64)
            writer.add_token_list(["a", "▁b", "c"])
            writer.add_token_types([1, 1, 1])
            for name, array in self.arrays.items():
                raw = gguf.GGMLQuantizationType.BF16 if array.dtype == "<u2" else None
                writer.add_tensor(name, array, raw_dtype=raw)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        with GgufSource(src) as source:
            self.assertEqual(source.specs["b.weight"], ("BF16", (3, 5, 7)))
            write_file(source, fq.plan_specs(source.specs), self.fq)
        export(self.fq, src, self.out)
        self.assertEqual(metadata_only(src), metadata_only(self.out))
        expected = fq.unpack(self.fq, native=True)
        external = gguf.GGUFReader(self.out)
        try:
            self.assertEqual(
                external.get_field("tokenizer.ggml.tokens").contents(), ["a", "▁b", "c"]
            )
            self.assertEqual(len(expected), len(external.tensors))
            for record in external.tensors:
                array = expected[record.name]
                self.assertEqual(tuple(record.shape[::-1]), array.shape)
                self.assertEqual(record.data.tobytes(), array.tobytes())
        finally:
            external.data._mmap.close()


if __name__ == "__main__":
    unittest.main()
