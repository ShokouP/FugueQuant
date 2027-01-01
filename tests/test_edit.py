"""Exercise the command-line implementation without importing any optional runtimes."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fuguequant as fq
from fuguequant import edit


class EditCLI(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.src = self.root / "source.fq"
        self.mask = self.root / "selection.json"
        self.mask.write_text('{"x":[3,0]}', encoding="utf8")
        self.x = np.random.default_rng(773).normal(size=(32, 32)).astype("f4")
        self.report = fq.pack({"x": self.x}, self.src, roles={"x": 32})
        self.npz = self.root / "inputs.npz"
        self.out = self.root / "trial.fq"

    def run_cmd(self, op, *argv, fail=False):
        out, err = io.StringIO(), io.StringIO()
        args = list(map(str, [op, self.src, self.mask, *argv]))
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if fail:
                with self.assertRaises(SystemExit) as ctx:
                    edit.main(args)
                self.assertEqual(ctx.exception.code, 2)
                self.assertTrue(err.getvalue())
                return
            edit.main(args)
        return json.loads(out.getvalue())

    def test_set_and_inspect(self):
        inspect = self.run_cmd("inspect", "--sha256", self.report["sha256"])
        self.assertEqual([p["pos"] for p in inspect["packets"]], [0, 256])
        self.assertEqual([p["index"] for p in inspect["packets"]], [3, 0])
        np.savez(self.npz, gains=[1.5, 0.0])
        commit = self.run_cmd("gains", self.npz, self.out)
        self.assertEqual(
            self.run_cmd("audit", self.out, "--output-sha256", commit["sha256"]), commit
        )
        self.run_cmd("audit", self.out, "--policy", "words", fail=True)
        self.run_cmd("gains", self.npz, self.out, fail=True)
        np.testing.assert_array_equal(fq.refine.select(self.out, {"x": [3, 0]}).gains, [1.5, 0.0])

    def test_fit_and_scan(self):
        v = fq.refine.select(self.src, {"x": [3, 0]})
        t = v.take({"x": self.x})
        np.savez(
            self.npz,
            target=t,
            weights=np.ones(len(t)),
            projections=np.ones((1, len(t))),
            totals=[t.sum()],
        )
        for command, policy in [("fit", "gains"), ("scan", "words")]:
            dest = self.out.with_name(command + ".fq")
            result = self.run_cmd(command, self.npz, dest)
            step = result.pop("round")
            self.assertLessEqual(step["after"], step["before"])
            self.assertEqual(result, self.run_cmd("audit", dest, "--policy", policy))
        zero = self.run_cmd("scan", self.npz, self.out, "--max-words", "0")
        self.assertFalse(zero["round"]["accepted"])
        self.assertEqual(self.out.read_bytes(), self.src.read_bytes())

    def test_no_silent_input_substitution(self):
        np.savez(self.npz, gains=np.ones(2), extra=np.ones(1))
        self.run_cmd("gains", self.npz, self.out, fail=True)
        np.savez(self.npz, target=np.array([None], dtype=object))
        self.run_cmd("fit", self.npz, self.out, fail=True)
        self.mask.write_text('{"x":[0],"x":[3]}', encoding="utf8")
        self.run_cmd("inspect", fail=True)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
