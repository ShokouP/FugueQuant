"""Small trusted ONNX fixtures. No network, GPU or framework model loads."""

import json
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
from fuguequant.adapters import from_onnx
from fuguequant.onnx import OnnxSource, restore


def _graph(*, raw_shape=False):
    from onnx import TensorProto as t
    from onnx import helper as h
    from onnx import numpy_helper as nh

    weight = nh.from_array(np.linspace(-0.77, 0.83, 2048, dtype="<f4").reshape(32, 64), "w")
    weight.doc_string = "preserve this tensor annotation"
    bias = nh.from_array(np.linspace(-0.5, 0.5, 32, dtype="<f4"), "b")
    shape = (
        nh.from_array(np.array([2, 32], "<i8"), "shape")
        if raw_shape
        else h.make_tensor("shape", t.INT64, [2], [2, 32])
    )
    g = h.make_graph(
        [
            h.make_node("Gemm", ["x", "w", "b"], ["z"], transB=1),
            h.make_node("Reshape", ["z", "shape"], ["y"]),
        ],
        "small",
        [h.make_tensor_value_info("x", t.FLOAT, [2, 64])],
        [h.make_tensor_value_info("y", t.FLOAT, [2, 32])],
        [weight, bias, shape],
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", 15)], ir_version=8)


def _write_external(root, *, raw_shape=False):
    import onnx

    graph = root / "input.onnx"
    side = root / "source.bin"
    onnx.save_model(
        _graph(raw_shape=raw_shape),
        graph,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=side.name,
        size_threshold=0,
        convert_attribute=False,
    )
    return graph, side


@unittest.skipUnless(find_spec("onnx") and find_spec("ml_dtypes"), "install the onnx extra")
class OnnxTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "work" / "hub-next"
        root.mkdir(parents=True, exist_ok=True)
        tmp = TemporaryDirectory(prefix="onnx-", dir=root)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.output = self.tmp / "restored.onnx"
        self.side = self.tmp / "restored.onnx.data"
        self.arrays = from_onnx(_graph())
        self.archive = fq.dumps(self.arrays)

    def _assert_model(self, graph, archive):
        import onnx

        onnx.checker.check_model(str(graph))
        model = onnx.load(graph)
        self.assertEqual(len(model.graph.initializer), 3)
        w, _, shape = model.graph.initializer
        self.assertEqual(w.doc_string, "preserve this tensor annotation")
        np.testing.assert_array_equal(onnx.numpy_helper.to_array(shape), [2, 32])
        expected = fq.unpack(archive, native=True)
        restored = from_onnx(model)
        self.assertEqual(set(restored), {"b", "w"})
        for key, data in restored.items():
            np.testing.assert_array_equal(data, expected[key])
        self.assertFalse(np.array_equal(restored["w"], self.arrays["w"]))
        np.testing.assert_array_equal(restored["b"], self.arrays["b"])

    def test_embedded_input_is_unchanged_and_reader_is_borrowed(self):
        model = _graph()
        original = model.SerializeToString()
        with OnnxSource(model) as src:
            self.assertEqual(src.specs, {"w": ("F32", (32, 64)), "b": ("F32", (32,))})
            np.testing.assert_array_equal(src.read("w", 62, 5), self.arrays["w"].ravel()[62:67])
            with self.assertRaises(ValueError):
                src.read("w", -1, 3)
        with self.assertRaises(ValueError):
            src.read("w", 0, 1)
        with fq.open(self.archive) as reader:
            receipt = restore(
                model, reader, self.output, expected_sha256=sha256(self.archive).hexdigest()
            )
            self.assertEqual(reader.tensor("w").shape, (32, 64))
        self.assertEqual(model.SerializeToString(), original)
        self.assertEqual(receipt["bytes"], self.output.stat().st_size)
        self.assertEqual(receipt["external_bytes"], 0)
        self.assertFalse(self.side.exists())
        self._assert_model(self.output, self.archive)

    def test_external_read_then_restore_without_old_float_file(self):
        graph, side = _write_external(self.tmp)
        with OnnxSource(graph) as src:
            for name, array in self.arrays.items():
                np.testing.assert_array_equal(src.read(name, 2, 4), array.ravel()[2:6])
                self.assertEqual(src.read(name, array.size, 0).size, 0)
        self.assertEqual(side.stat().st_size, 2080 * 4)
        # The fresh directory contains only the graph and its embedded int64 shape.
        sub = self.tmp / "template"
        sub.mkdir()
        template = sub / graph.name
        template.write_bytes(graph.read_bytes())
        with self.assertRaises(FileNotFoundError):
            OnnxSource(template)
        receipt = restore(template, self.archive, self.output, external_data=True)
        self.assertEqual(receipt["external_data"], str(self.side))
        self.assertEqual(receipt["external_bytes"], self.side.stat().st_size)
        self.assertEqual(receipt["initializer_bytes"], 2080 * 4)
        self.assertEqual(receipt["bytes"], self.output.stat().st_size + self.side.stat().st_size)
        self._assert_model(self.output, self.archive)

    def test_nonfloat_external_constants_required_and_embedded(self):
        graph, _ = _write_external(self.tmp, raw_shape=True)
        sub = self.tmp / "no-constants"
        sub.mkdir()
        template = sub / graph.name
        template.write_bytes(graph.read_bytes())
        with self.assertRaises(FileNotFoundError):
            restore(template, self.archive, self.output)
        restore(graph, self.archive, self.output)
        self._assert_model(self.output, self.archive)

    def test_types_and_typed_storage(self):
        import onnx
        from onnx import TensorProto as t
        from onnx import helper as h
        from onnx import numpy_helper as nh

        bits = fq.bf16_bits(np.array([1, -3.25], "<f4"))
        tensors = [
            t(name="bf", data_type=t.BFLOAT16, dims=[2], raw_data=bits.tobytes()),
            nh.from_array(np.array([0.5, -0.75], "<f2"), "half"),
            h.make_tensor("double", t.DOUBLE, [2], [1.0, -2.0]),
            h.make_tensor("single", t.FLOAT, [2], [0.0, 0.3]),
        ]
        outputs = [h.make_tensor_value_info(item.name, item.data_type, [2]) for item in tensors]
        g = h.make_graph([], "types", [], outputs, tensors)
        model = h.make_model(g, opset_imports=[h.make_opsetid("", 15)], ir_version=8)
        with OnnxSource(model) as src:
            self.assertEqual(
                [label for label, _ in src.specs.values()], ["BF16", "F16", "F64", "F32"]
            )
            np.testing.assert_array_equal(src.read("bf", 0, 2), bits)
            np.testing.assert_array_equal(src.read("double", 0, 2), [1, -2])
        raw = fq.dumps(from_onnx(model))
        restore(model, raw, self.output, external_data=True)
        actual = onnx.load(self.output)
        self.assertEqual(
            [t.data_type for t in actual.graph.initializer], [t.data_type for t in tensors]
        )
        for key, data in from_onnx(actual).items():
            self.assertEqual(data.tobytes(), from_onnx(model)[key].tobytes())

    def test_external_stamp_and_extent_checks(self):
        import onnx

        graph, side = _write_external(self.tmp)
        for i, (field, value) in enumerate(
            [
                ("location", "../escape"),
                ("location", "/absolute"),
                ("location", "C:\\outside"),
                ("location", "source.bin:b"),
                ("location", "foo//bar"),
                ("offset", "-1"),
                ("offset", "1.5"),
                ("offset", "999999"),
                ("length", "1"),
            ]
        ):
            model = onnx.load(graph, load_external_data=False)
            fields = {it.key: it for it in model.graph.initializer[0].external_data}
            fields[field].value = value
            bad = self.tmp / f"bad{i}.onnx"
            bad.write_bytes(model.SerializeToString())
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                OnnxSource(bad)
        model = onnx.load(graph, load_external_data=False)
        fields = {it.key: it for it in model.graph.initializer[1].external_data}
        fields["offset"].value = "0"
        bad = self.tmp / "overlap.onnx"
        bad.write_bytes(model.SerializeToString())
        with self.assertRaisesRegex(ValueError, "overlapping"):
            OnnxSource(bad)
        with OnnxSource(graph) as src:
            with side.open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "changed"):
                src.read("w", 0, 1)
            with self.assertRaisesRegex(ValueError, "changed"):
                src.check_stamps()

    def test_unsupported_scope_and_inexact_archives(self):
        import onnx

        for mode in ["duplicate", "sparse", "nested", "attribute", "float8", "int-only"]:
            model = _graph()
            if mode == "duplicate":
                model.graph.initializer[0].name = "b"
            elif mode == "sparse":
                model.graph.sparse_initializer.add()
            elif mode == "nested":
                model.graph.node[0].attribute.add().g.name = "external subgraph"
            elif mode == "attribute":
                model.graph.node[0].attribute.add().t.data_location = onnx.TensorProto.EXTERNAL
            elif mode == "float8":
                model.graph.initializer[0].data_type = onnx.TensorProto.FLOAT8E4M3FN
            else:
                del model.graph.initializer[:2]
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                OnnxSource(model)
        for state in [
            {"w": self.arrays["w"]},
            self.arrays | {"b": self.arrays["b"].reshape(2, 16)},
            self.arrays | {"b": self.arrays["b"].astype("<f2")},
        ]:
            with self.assertRaisesRegex(ValueError, "differ"):
                restore(_graph(), fq.dumps(state), self.output, external_data=True)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.side.exists())

    def test_validation_failure_and_no_overwrite(self):
        invalid = _graph()
        invalid.graph.node[0].input[0] = "missing"
        with self.assertRaisesRegex(ValueError, "validation"):
            restore(invalid, self.archive, self.output, external_data=True)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.side.exists())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            restore(_graph(), self.archive, self.output, expected_sha256="0" * 64)
        self.side.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            restore(_graph(), self.archive, self.output, external_data=True)
        self.assertEqual(self.side.read_bytes(), b"keep")
        self.assertFalse(self.output.exists())
        self.output.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            restore(_graph(), self.archive, self.output)
        self.assertEqual(self.output.read_bytes(), b"keep")

    @unittest.skipUnless(find_spec("onnxruntime"), "install ONNX Runtime")
    def test_runtime_cpu_matches_decoded_initializers(self):
        import onnxruntime as rt

        opts = rt.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        opts.execution_mode = rt.ExecutionMode.ORT_SEQUENTIAL
        x = np.linspace(-0.2, 0.3, 128, dtype="<f4").reshape(2, 64)
        decoded = fq.unpack(self.archive)
        expected = x @ decoded["w"].T + decoded["b"]
        for external in (False, True):
            path = self.tmp / f"ort-{external}.onnx"
            restore(_graph(), self.archive, path, external_data=external)
            session = rt.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            self.assertEqual(session.get_providers(), ["CPUExecutionProvider"])
            output = session.run(["y"], {"x": x})[0]
            np.testing.assert_allclose(output, expected, rtol=1e-5, atol=1e-5)
            del session

    def test_public_file_flow(self):
        graph, _ = _write_external(self.tmp)
        with patch.object(OnnxSource, "_raw", side_effect=AssertionError("weight read in plan")):
            plan = fq.plan(graph)
        self.assertEqual(plan.source_bytes, 2080 * 4)
        packed = self.tmp / "graph.fq"
        bill = fq.compress(graph, packed, expected_header_sha256=plan.receipt()["header_sha256"])
        self.assertEqual(packed.read_bytes(), self.archive)
        receipt = fq.decompress(
            packed, self.output, graph=graph, external_data=True, expected_sha256=bill["sha256"]
        )
        self.assertEqual(receipt["tensors"], 2)
        self._assert_model(self.output, self.archive)

    def test_public_proto_and_cli(self):
        from fuguequant.__main__ import main

        model = _graph()
        before = model.SerializeToString()
        plan = fq.plan(model)
        path = self.tmp / "model.fq"
        fq.compress(model, path, budget=plan.actual_bytes)
        self.assertEqual(path.read_bytes(), self.archive)
        self.assertEqual(model.SerializeToString(), before)
        graph, _ = _write_external(self.tmp)
        packed = self.tmp / "cli.fq"
        for args in [
            ["compress", str(graph), "-o", str(packed)],
            [
                "decompress",
                str(packed),
                "-o",
                str(self.output),
                "--graph",
                str(graph),
                "--external-data",
            ],
        ]:
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(args), 0)
            self.assertGreater(json.loads(out.getvalue())["bytes"], 0)
        self.assertTrue(self.side.exists())
        self._assert_model(self.output, self.archive)

    def test_bad_proto_and_missing_graph(self):
        path = self.tmp / "invalid.onnx"
        path.write_bytes(b"\xff\xffbad")
        with self.assertRaises(ValueError):
            fq.plan(path)
        with self.assertRaisesRegex(ValueError, "template"):
            fq.decompress(self.archive, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
