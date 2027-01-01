"""Offline invariants for same-byte, application-directed revisions."""

import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fuguequant as fq
from fuguequant import refine as rf
from fuguequant.layout import TARIFF, settings


def ordinary():
    rng = np.random.default_rng(705)
    values = {
        "b": rng.normal(size=(19, 31)).astype("f4"),
        "a": rng.normal(size=(8, 128)).astype("f4"),
        "raw": np.arange(97, dtype="i4"),
    }
    return fq.dumps(values, roles={"a": 16, "b": 32, "raw": 0}), values


def pick():
    blob, _ = ordinary()
    return rf.select(blob, {"b": [2, 0], "a": [3, 1]})


class Neighborhood(unittest.TestCase):
    def test_modular_generators(self):
        for d in (16, 32):
            info = settings()[str(d)]
            q = int(info["q"])
            # Recover the coefficients independently using the equation
            # A^T r = q e0 and the prescribed final sign.
            a = info["a"]
            r = [0] * (d + 1)
            r[d - 1] = -1
            for i in range(d - 1, 0, -1):
                r[i - 1] = r[i + 1] - a[i] * r[i]
            self.assertEqual(a[0] * r[0] - r[1], q)
            hs = (0, 1, q // 2, q - 1)
            raw = b"".join(h.to_bytes(16, "little") for h in hs)
            choices = rf.lift_neighbors(raw, d)
            self.assertEqual(choices.shape, (4, 1 + 2 * d, 16))
            for h, trial in zip(hs, choices, strict=True):
                got = [int.from_bytes(c, "little") for c in trial]
                self.assertEqual(got, [h] + [(h + k * r[i]) % q for i in range(d) for k in (-1, 1)])
                self.assertEqual(len(set(got)), 1 + 2 * d)
            with self.assertRaises(ValueError):
                rf.lift_neighbors(q.to_bytes(16, "little"), d)

    def test_matches_whole_packets(self):
        for d in (16, 32):
            _, size, _ = TARIFF[d]
            src = np.random.default_rng(d).normal(size=1024).astype("f4")
            raw = fq.encode_group(src, d)[: size * 2]
            raw = raw[:-2] + bytes(2)
            for unit in (False, True):
                z = rf.decode_packets(raw, d, unit_gain=unit).ravel()
                moves = [
                    m
                    for batch in rf.neighbor_batches(
                        raw, d, unit_gain=unit, batch_words=3, visible=257
                    )
                    for m in batch
                ]
                self.assertEqual(len(moves), 9 * (32 // d))
                self.assertEqual(moves[-1].values.shape[1], 1)
                self.assertEqual(moves[-1].start, 256)
                if not unit:
                    self.assertFalse(moves[-1].delta.any())
                for move in moves:
                    self.assertEqual(
                        move.code(0),
                        raw[
                            move.packet * size + move.word * 16 : move.packet * size
                            + move.word * 16
                            + 16
                        ],
                    )
                    self.assertFalse(move.delta[0].any())
                    np.testing.assert_array_equal(z[move.positions], move.values[0])
                    trial = np.repeat(
                        np.frombuffer(raw, "u1").reshape(1, -1), len(move.codes), axis=0
                    )
                    off = move.packet * size + 16 * move.word
                    trial[:, off : off + 16] = move.codes
                    dec = rf.decode_packets(trial.tobytes(), d, unit_gain=unit).reshape(
                        len(trial), -1
                    )
                    expect = np.broadcast_to(z[:257], (len(trial), 257)).astype("f8")
                    expect[:, move.positions] += move.delta
                    np.testing.assert_array_equal(dec[:, :257], expect)
                if d == 16 and unit:
                    self.assertTrue(moves[-1].delta.any(), "padded d16 partner affects first lane")

    def test_reject_malformed_inputs(self):
        for d in (16, 32):
            raw = bytes(TARIFF[d][1])
            with self.assertRaises(ValueError):
                list(rf.neighbor_batches(raw, d, batch_words=0))
            for bad in (raw + b"0", b"", raw[:-2] + struct.pack("<e", -1), raw[:-2] + b"\x00\x7c"):
                with self.assertRaises(ValueError):
                    list(rf.neighbor_batches(bad, d, unit_gain=True))
            for b in (0, -1, 257):
                with self.assertRaises(ValueError):
                    list(rf.neighbor_batches(raw, d, visible=b))
        for d in (64, 128, 0, 16.0):
            with self.assertRaises(ValueError):
                rf.lift_neighbors(bytes(16), d)
        for raw in (b"", bytes(15), np.ones(16, dtype="i2")):
            with self.assertRaises(ValueError):
                rf.lift_neighbors(raw, 16)


class Editing(unittest.TestCase):
    def test_offsets_and_take(self):
        blob, values = ordinary()
        s = rf.select(blob, {"b": [np.int32(2), 0], "a": [1]})
        self.assertEqual(
            [(p.key, p.start, p.count, p.pos) for p in s.packets],
            [("b", 512, 77, 0), ("b", 0, 256, 77), ("a", 256, 256, 333)],
        )
        self.assertEqual(s.count, 589)
        self.assertEqual(s.dumps(), blob)
        x = s.take(values)
        for p in s.packets:
            np.testing.assert_array_equal(values[p.key].ravel()[p.tensor_positions], x[p.positions])
        with fq.Reader(blob) as reader:
            self.assertEqual(s.source_sha256, reader.sha256())
            f = reader.state()
        np.testing.assert_array_equal(s.decode(), s.take(f))
        y = s.scatter(f, x)
        np.testing.assert_array_equal(s.take(y), x)
        self.assertFalse(np.shares_memory(y["b"], f["b"]))
        with self.assertRaises(ValueError):
            s.take({"b": np.ones(589), "a": values["a"]})
        with self.assertRaises(ValueError):
            s.scatter(f, np.zeros(12))

    def test_exact_gain_budget_and_digest(self):
        original, _ = ordinary()
        selection = rf.select(original, {"a": [2], "b": [0, 2]})
        proposal = selection.with_gains([1.0005, 0, 0.009])
        actual = proposal.dumps(gains_only=True)
        self.assertEqual(len(actual), len(original))
        self.assertEqual(original, selection.dumps())
        allowed = {p.gain_offset + i for p in selection.packets for i in (0, 1)}
        edits = {j for j, (x, y) in enumerate(zip(original, actual, strict=True)) if x != y}
        self.assertTrue(edits and edits <= allowed)
        receipt = proposal.receipt(gains_only=True)
        self.assertEqual(receipt["changed_bytes"], len(edits))
        self.assertEqual(receipt["changed_packets"], 3)
        self.assertEqual(receipt["sha256"], hashlib.sha256(actual).hexdigest())
        np.testing.assert_array_equal(proposal.gains, np.array([1.0005, 0, 0.009], dtype="f2"))
        with fq.Reader(actual) as f:
            f.verify()
            np.testing.assert_array_equal(proposal.take(f.state()), proposal.decode())
        # A stored zero still has a recoverable unit-gain direction.
        self.assertFalse(proposal.decode()[256:512].any())
        self.assertTrue(proposal.decode(unit_gain=True)[256:512].any())
        recovered = rf.refit_gains(proposal, rf.Quadratic(proposal.decode(unit_gain=True)))
        self.assertTrue(recovered.accepted)
        np.testing.assert_array_equal(recovered.selection.gains, np.ones(3))

    def test_path_snapshot_and_no_overwrite(self):
        raw, _ = ordinary()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.fq"
            path.write_bytes(raw)
            new = path.with_name("rev.fq")
            view = rf.select(path, {"a": [1]}, expected_sha256=hashlib.sha256(raw).hexdigest())
            candidate = view.with_gains([2.0])
            self.assertEqual(candidate.write(new), candidate.receipt())
            self.assertEqual(candidate.dumps(), new.read_bytes())
            for p in (path, new):
                with self.assertRaises(FileExistsError):
                    candidate.write(p)
            self.assertEqual(path.read_bytes(), raw)
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            dest = path.with_name("must-not-exist.fq")
            with self.assertRaises(ValueError):
                candidate.write(dest)
            self.assertFalse(dest.exists())
            with self.assertRaises(ValueError):
                candidate.dumps()

    def test_invalid_selections(self):
        blob, _ = ordinary()
        for bad in (
            {},
            {"a": []},
            {"a": [-1]},
            {"a": [0, 0]},
            {"a": [4]},
            {"a": [True]},
            {"raw": [0]},
            {"z": [0]},
            {"a": {1}},
        ):
            with self.assertRaises(ValueError):
                rf.select(blob, bad)
        with self.assertRaises(ValueError):
            rf.select(blob, {"a": None}, max_positions=1023)
        with self.assertRaises(ValueError):
            rf.select(blob, {"b": None}, expected_sha256="0" * 64)
        s = rf.select(blob, {"a": [0]})
        for bad in ([-1], [float("inf")], [1, 1], [float("nan")], [65505], [False]):
            with self.assertRaises(ValueError):
                s.with_gains(bad)
        with self.assertRaises(ValueError):
            s.neighbors(0, 16)
        with self.assertRaises(ValueError):
            s.neighbors(1, 0)
        with self.assertRaises(ValueError):
            s.neighbors(0, 0).code(-1)
        # A malformed unselected packet cannot silently pass through.
        b = rf.select(blob, {"b": [1]}).packets[0]
        corrupt = bytearray(blob)
        struct.pack_into("<e", corrupt, b.gain_offset, float("nan"))
        with self.assertRaises(ValueError):
            rf.select(corrupt, {"a": [0]})

    def test_mixed_rates_and_long_packet(self):
        a = np.random.default_rng(2).standard_normal((7, 512), dtype="f4")
        arrays = {"w": a}
        roles = {"w": 16}
        layout = fq.plan(arrays, roles=roles)
        data = fq.dumps(arrays, roles=roles, cap=layout.cost(1)[0])
        s = rf.select(data, {"w": None})
        self.assertEqual({16, 32, 64}, {p.d for p in s.packets})
        exact = rf.Quadratic(s.take(arrays))
        z = rf.sweep(s, exact)
        self.assertLessEqual(z.after, z.before)
        self.assertEqual(z.visits, 2 * sum(p.words for p in s.packets if p.d < 64))
        for old, edited in zip(s.packets, z.selection.packets, strict=True):
            if old.d == 64:
                self.assertEqual(old.data, edited.data)
        w = fq.bf16_bits(a[:2, :].reshape(8, 128))
        blob = fq.dumps({"w": w}, roles={"w": 128}, profile="qm41")
        subset = rf.select(blob, {"w": [7, 0]})
        trial = subset.with_gains([2, 1])
        with fq.Reader(trial.dumps(gains_only=True)) as f:
            np.testing.assert_array_equal(subset.take(f.state()), trial.decode())
        self.assertFalse(rf.sweep(subset, rf.Quadratic(trial.decode())).accepted)
        with self.assertRaises(ValueError):
            subset.neighbors(0, 0)


class IndependentAudit(unittest.TestCase):
    def test_batched_selection_and_joint_choice(self):
        s = pick()
        for unit in (False, True):
            batches = list(s.neighbor_batches(batch_words=7, unit_gain=unit))
            self.assertTrue(all(0 < len(b) <= 7 and len({m.d for m in b}) == 1 for b in batches))
            moves = [m for b in batches for m in b]
            self.assertEqual(
                [(m.packet, m.word) for m in moves],
                [(i, j) for i, p in enumerate(s.packets) for j in range(p.words)],
            )
            for m in moves:
                single = s.neighbors(m.packet, m.word, unit_gain=unit)
                self.assertEqual(m.start, single.start)
                self.assertEqual(m.gain, single.gain)
                for field in ("values", "codes", "delta"):
                    np.testing.assert_array_equal(getattr(m, field), getattr(single, field))
        # Two neighbors in one Walsh block plus one in a different tensor.
        proposals = [(2, 0, 1), (2, 1, 3), (0, 1, 6)]
        blob = bytearray(s.dumps())
        for i, j, k in proposals:
            start = s.packets[i].offset + 16 * j
            blob[start : start + 16] = s.neighbors(i, j).code(k)
        target = s.take(fq.unpack(bytes(blob)))
        step = rf.try_moves(s, proposals, rf.Quadratic(target))
        self.assertTrue(step.accepted)
        self.assertEqual(step.after, 0)
        self.assertEqual(step.selection.dumps(), bytes(blob))
        allow = {"b": [2, 0], "a": [3, 1]}
        self.assertEqual(
            rf.verify_changes(s.dumps(), blob, allow, policy="words"), step.selection.receipt()
        )
        with self.assertRaises(ValueError):
            rf.verify_changes(s.dumps(), blob, allow)
        for bad in ([proposals[0]] * 2, [(0, 1, -1)], [(4, 0, 0)], [(0, 100, 1)]):
            with self.assertRaises(ValueError):
                rf.try_moves(s, bad, rf.Quadratic(target))

    def test_guard_and_composed_round(self):
        s = pick()
        x = s.decode()
        first = s.with_gains(s.gains / 2)
        second = rf.sweep(first, rf.Quadratic(x), max_words=5).selection
        accepted = rf.assess(s, second, rf.Quadratic(second.decode()))
        self.assertTrue(accepted.accepted)
        rejected = rf.assess(s, second, rf.Quadratic(x))
        self.assertIs(rejected.selection, s)
        rejected = rf.assess(s, second, rf.Quadratic(second.decode()), guard=lambda old, new: False)
        self.assertEqual(rejected.selection.dumps(), s.dumps())
        for other in (
            rf.select(s.dumps(), {"b": [0, 2], "a": [3, 1]}),
            rf.select(second.dumps(), {"b": [2, 0], "a": [3, 1]}),
            rf.select(s.dumps(), {"b": [2, 0], "a": [3]}),
        ):
            with self.assertRaises(ValueError):
                rf.assess(s, other, rf.Quadratic(x))

    def test_audit_rejects_extra_changes(self):
        original, state = ordinary()
        allowed = {"b": [2]}
        s = rf.select(original, allowed)
        patched = s.with_gains([3])
        raw = patched.dumps()
        receipt = patched.receipt()
        self.assertEqual(
            rf.verify_changes(
                original,
                raw,
                allowed,
                expected_sha256=receipt["source_sha256"],
                expected_output_sha256=receipt["sha256"],
            ),
            receipt,
        )
        with self.assertRaises(ValueError):
            rf.verify_changes(original, raw, allowed, policy="words")
        with self.assertRaises(ValueError):
            rf.verify_changes(original, raw, allowed, policy="anything")
        with self.assertRaises(ValueError):
            rf.verify_changes(original, raw, allowed, expected_output_sha256="0" * 64)
        unchosen = rf.select(raw, {"a": [0]}).with_gains([2]).dumps()
        with fq.Reader(raw) as f:
            pos = f.runs["raw"][0].offset
        raw_edit = bytearray(raw)
        raw_edit[pos] ^= 1
        # Still a legal file, but with a changed directory.
        state["c"] = state.pop("a")
        renamed = fq.dumps(state, roles={"c": 16, "b": 32, "raw": 0})
        padding = bytearray(raw)
        padding[s.packets[0].offset + 16 * 6] ^= 1
        for extra in (unchosen, raw_edit, renamed, padding, raw[:-1], raw + bytes(1)):
            with self.assertRaises(ValueError):
                rf.verify_changes(original, extra, allowed, policy="both")
        for invalid in (1, "01", True):
            with self.assertRaises(ValueError):
                rf.select(original, {"a": invalid})

    def test_long_words_and_mixed_batches(self):
        values = {"w": np.random.default_rng(11).normal(size=(7, 512)).astype("f4")}
        cap = fq.plan(values, roles={"w": 16}).cost(1)[0]
        data = fq.dumps(values, roles={"w": 16}, cap=cap)
        view = rf.select(data, {"w": None})
        observed = {m.packet for batch in view.neighbor_batches() for m in batch}
        self.assertEqual(observed, {i for i, p in enumerate(view.packets) if p.d < 64})
        packet = next(p for p in view.packets if p.d == 64)
        changed = bytearray(data)
        changed[packet.offset] ^= 2
        with self.assertRaises(ValueError):
            rf.verify_changes(data, changed, {"w": None}, policy="both")
        with self.assertRaises(ValueError):
            rf.try_moves(view, [(packet.index, 0, 1)], lambda y: float(np.mean(y)))
        for b in (0, True, -1, 257):
            with self.assertRaises(ValueError):
                list(view.neighbor_batches(batch_words=b))


class JointObjective(unittest.TestCase):
    def test_local_delta_against_full_objective(self):
        s = pick()
        g = np.random.default_rng(173)
        a = s.decode()
        w = g.random(s.count)
        p = g.normal(0, 0.2, (5, s.count))
        q = rf.Quadratic(a + 0.03, weights=w, projections=p, totals=np.ones(5))
        for i, packet in enumerate(s.packets):
            for j in (0, packet.words - 1):
                move = s.neighbors(i, j)
                scores = q.scores(a, move)
                for k, val in enumerate(move.values):
                    v = a.copy()
                    v[move.positions] = val
                    self.assertAlmostEqual(scores[k], q(v) - q(a), 9)
        a[0] += 1
        with self.assertRaises(ValueError):
            q.scores(a, s.neighbors(0, 0))

    def test_projection_only(self):
        s = pick()
        z = s.decode(unit_gain=True)
        p = np.sign(z)[None, :]
        low = s.with_gains([0, 0, 0, 0])
        q = rf.Quadratic(z, weights=0, projections=p)
        r = rf.refit_gains(low, q)
        self.assertTrue(r.accepted)
        self.assertLess(r.after, r.before * 1.0e-5)
        self.assertTrue(r.selection.receipt(gains_only=True)["changed_bytes"] > 0)
        # Compare a well-conditioned continuous optimum with the packet fit.
        q = rf.Quadratic(2 * z, projections=0.1 * p)
        solved = rf.refit_gains(low, q)
        np.testing.assert_allclose(solved.selection.gains, 2, atol=0.002)
        np.testing.assert_allclose(solved.selection.decode(), 2 * z, atol=0.002)

    def test_rollback_and_acceptance(self):
        s = pick()
        initial = s.dumps()
        x = s.decode()
        loss = rf.Quadratic(x)
        bad = rf.try_gains(s, s.gains / 2, loss)
        self.assertFalse(bad.accepted)
        self.assertGreater(bad.trial, bad.after)
        self.assertIs(bad.selection, s)
        proxy = rf.Quadratic(x / 2)
        rejected = rf.refit_gains(s, proxy, objective=loss)
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.selection.dumps(), initial)
        denied = rf.try_gains(s, s.gains / 2, proxy, guard=lambda old, new: False)
        self.assertEqual(denied.reason, "guard")
        self.assertIs(denied.selection, s)

        # Even a hostile local scoring function cannot force acceptance.
        def choose_last(current, move):
            self.assertFalse(current.flags.writeable)
            self.assertFalse(move.codes.flags.writeable)
            return -np.arange(len(move.codes))

        bad = rf.sweep(s, loss, score=choose_last, order="forward", max_words=18)
        self.assertEqual(bad.updates, 18)
        self.assertGreater(bad.trial, 0)
        self.assertEqual(bad.selection.dumps(), initial)
        self.assertIs(bad.selection, s)
        self.assertEqual(bad.stopped, "max_words")
        self.assertEqual(bad.before, bad.after)
        self.assertEqual(rf.sweep(s, loss, seconds=0).stopped, "seconds")
        self.assertEqual(rf.sweep(s, loss, max_words=0).visits, 0)
        self.assertEqual(rf.sweep(s, loss, score=lambda a, m: np.zeros(len(m.codes))).updates, 0)

    def test_exact_external_and_surrogate(self):
        s = pick()
        x = s.decode()
        m = s.neighbors(0, 0)
        target = x.copy()
        target[m.positions] = m.values[1]

        def physical(y):
            return float(np.square((y - target) * 0.1).sum() + (y.sum() - target.sum()) ** 2)

        r = rf.sweep(s, physical, max_words=1)
        self.assertTrue(r.accepted)
        self.assertEqual(r.after, 0)
        with self.assertRaises(ValueError):
            r.selection.dumps(gains_only=True)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "misclassified.fq"
            with self.assertRaises(ValueError):
                r.selection.write(dest, gains_only=True)
            self.assertFalse(dest.exists())
        q = rf.Quadratic(target, projections=np.ones((1, len(x))))
        proxy = rf.sweep(s, physical, score=q, max_words=1)
        callback = rf.sweep(s, physical, score=q.scores, max_words=1)
        self.assertEqual(r.selection.dumps(), proxy.selection.dumps())
        self.assertEqual(proxy.selection.dumps(), callback.selection.dumps())
        self.assertEqual(r.selection.gains.tolist(), s.gains.tolist())
        with fq.Reader(r.selection.dumps()) as f:
            np.testing.assert_array_equal(s.take(f.state()), target)

    def test_invalid_scores_and_controls(self):
        s = pick()
        x = s.decode()
        for kwargs in (
            {"weights": -1},
            {"projections": x},
            {"projections": [x], "totals": [1, 2]},
            {"totals": [1]},
            {"weights": np.nan},
        ):
            with self.assertRaises(ValueError):
                rf.Quadratic(x, **kwargs)
        q = rf.Quadratic(x)
        for kw in (
            {"seconds": -1},
            {"max_words": -1},
            {"max_words": True},
            {"order": "bad"},
            {"score": lambda a, m: np.full(len(m.codes), np.nan)},
            {"score": lambda a, m: np.array([0])},
        ):
            with self.assertRaises(ValueError):
                rf.sweep(s, q, **kw)
        for loss in (lambda y: np.nan, lambda y: np.array([1, 2])):
            with self.assertRaises(ValueError):
                rf.try_gains(s, s.gains, loss)
        with self.assertRaises(ValueError):
            rf.refit_gains(s, q, passes=0)


if __name__ == "__main__":
    unittest.main()
