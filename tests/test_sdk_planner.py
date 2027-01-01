"""Independent forward enumeration on small directories, with no model files."""

import json
import math
import unittest
from array import array
from itertools import accumulate, product
from unittest.mock import patch

from fuguequant.layout import Layout, price, split
from fuguequant.planner import Plan, _rank, _select, parse_size


def _mixed(profile):
    rows = {
        "a": ("BF16", (1024 + 257,), 16),
        "b": ("I32", (17, 154), 0),
        "c": ("BF16", (1,), 32),
        "d": ("BF16", (3, 1024), 32),
        "e": ("BF16", (1024,), 16),
        "f": ("BF16", (3, 32, 64), 64),
        "g": ("BF16", (1023,), 32),
        "h": ("BF16", (9, 512), 32),
        "i": ("F64", (), 0),
        "j": ("BF16", (2, 16, 64), 64),
        "k": ("BF16", (1024,), 32),
    }
    if profile == "qm41":
        rows["中文"] = ("BF16", (25, 128), 128)
        rows["l"] = ("BF16", (5, 128), 128)
        rows["m"] = ("BF16", (16, 128), 128)
    else:
        rows["l"] = ("F16", (2, 1250), 64)
        rows["m"] = ("F32", (13, 42), 16)
    return Layout.from_specs(
        {key: (dt, shape) for key, (dt, shape, _) in rows.items()},
        roles={key: role for key, (_, _, role) in rows.items()},
        profile=profile,
    )


def _addresses(layout, step):
    """Expand only tiny oracle fixtures, directly from the shipping run decoder."""
    out = {}
    for name, runs in layout.runs(step).items():
        dt = layout.by[name][0]
        for run in runs:
            assert run.pos % 1024 == 0
            for i in range(0, run.n, 1024):
                n = min(1024, run.n - i)
                offset = run.offset + price(run.d, i, dt)[0]
                out[name, (run.pos + i) // 1024] = (
                    run.d,
                    run.pos + i,
                    n,
                    offset,
                    *price(run.d, n, dt),
                )
    return out


class SizeTests(unittest.TestCase):
    def test_exact(self):
        for text, expected in (
            (0, 0),
            (" 12 ", 12),
            ("1000 B", 1000),
            ("1.000 kB", 1000),
            ("2 KB", 2000),
            ("2 KiB", 2048),
            ("0.000001MB", 1),
            ("1.25 MiB", 1310720),
            ("0.000000001GB", 1),
            ("1.5 GiB", 3 << 29),
            ("0.000000000931322574615478515625 GiB", 1),
            ("9007199254.740993 MB", 2**53 + 1),
            ("2TiB", 2 << 40),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_size(text), expected)
                self.assertIs(type(parse_size(text)), int)

    def test_invalid(self):
        for text in (
            -1,
            False,
            True,
            None,
            1.0,
            float("inf"),
            b"123",
            "0.1 B",
            "0.1 KiB",
            "1.23 GiB",
            "0.000000000000001GB",
            "",
            "1.0",
            "1.",
            "1. MB",
            ".1",
            "-0",
            "+3",
            "1e9",
            "1mb",
            "8Mb",
            "1G",
            "1K",
            "NaN",
            "10 000",
            "1,000",
            "２ GB",
            "20\nB",
            "2.5GB\n",
            "1" * 129,
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_size(text)


class PlanTests(unittest.TestCase):
    def test_every_small_split(self):
        # Exhaust all 1,364 capacity vectors, including all-zero subtrees.
        for m in range(1, 6):
            for counts in product(range(4), repeat=m):
                prefix = array("Q", accumulate(counts, initial=0))
                previous = [0] * m
                for rank in range(1, sum(counts) + 1):
                    current = split(counts, rank)
                    changed = [(i, previous[i]) for i in range(m) if current[i] != previous[i]]
                    self.assertEqual(len(changed), 1)
                    self.assertEqual(_select(prefix, rank), changed[0])
                    self.assertEqual(_rank(prefix, *changed[0]), rank)
                    previous = current

    def test_all_prefixes(self):
        for profile in ("standard", "qm41"):
            with self.subTest(profile=profile):
                self._enumerate(_mixed(profile))

    def _enumerate(self, layout):
        forward = [_addresses(layout, s) for s in range(layout.total + 1)]
        events = {k: [] for k in forward[0]}
        changes = []
        step = 0
        for role, old, new, count, db, df in layout.schedule(layout.total):
            for _ in range(count):
                step += 1
                changed = [k for k in events if forward[step][k][0] != forward[step - 1][k][0]]
                self.assertEqual(len(changed), 1)
                k = changed[0]
                changes.append(k)
                self.assertEqual(layout.by[k[0]][2], role)
                self.assertEqual((forward[step - 1][k][0], forward[step][k][0]), (old, new))
                events[k].append((step, old, new, *layout.cost(step), db, df))
        self.assertEqual(step, layout.total)
        self.assertEqual(Plan(layout).step, layout.anchor)
        self.assertEqual(Plan(layout).remaining_bytes, None)
        for step, spans in enumerate(forward):
            b, f = layout.cost(step)
            plan = Plan(layout, budget=f"{b} B", field_cap=f)
            self.assertEqual((plan.step, plan.actual_bytes, plan.actual_fields), (step, b, f))
            self.assertTrue(plan.feasible)
            self.assertEqual((plan.remaining_bytes, plan.remaining_fields), (0, 0))
            self.assertEqual(Plan(layout, budget=b).step, step)
            self.assertEqual(Plan(layout, field_cap=f).step, step)
            receipt = plan.receipt()
            canonical = layout.receipt(b, f)
            self.assertEqual({k: receipt[k] for k in canonical}, canonical)
            self.assertEqual(json.loads(json.dumps(receipt)), receipt)
            self.assertEqual(receipt["header_bytes"], layout.header_length)
            if step:
                self.assertEqual(Plan(layout, budget=b - 1, field_cap=f).step, step - 1)
                self.assertEqual(Plan(layout, budget=b, field_cap=f - 1).step, step - 1)
            if step < layout.total:
                nb, nf = layout.cost(step + 1)
                changed = plan.next_upgrade()
                self.assertEqual(changed, plan.upgrade_threshold(*changes[step]))
                self.assertEqual(changed["next"]["step"], step + 1)
                self.assertEqual(changed["next"]["bytes"], nb)
                self.assertEqual(changed["next"]["fields"], nf)
                self.assertEqual((plan.next_bytes, plan.next_fields), (nb, nf))
                self.assertEqual(
                    (plan.next_upgrade_bytes, plan.next_upgrade_fields), (nb - b, nf - f)
                )
                self.assertEqual((plan.additional_bytes, plan.additional_fields), (nb - b, nf - f))
                self.assertEqual(receipt["blocked_by"], ["budget", "field_cap"])
                adjacent = Plan(layout, budget=nb - 1, field_cap=nf - 1)
                self.assertEqual((adjacent.additional_bytes, adjacent.additional_fields), (1, 1))
                next_event = adjacent.next_upgrade()["next"]
                self.assertEqual(
                    (next_event["additional_bytes"], next_event["additional_fields"]), (1, 1)
                )
                self.assertLessEqual(adjacent.remaining_bytes, 511)
            else:
                self.assertIsNone(plan.next_upgrade())
                self.assertEqual(receipt["blocked_by"], [])
                self.assertIsNone(plan.next_bytes)
                self.assertIsNone(plan.next_upgrade_bytes)
                self.assertIsNone(plan.additional_bytes)
            for key, expected in spans.items():
                location = plan.locate(*key)
                self.assertEqual(
                    tuple(location[k] for k in ("d", "pos", "n", "offset", "size", "fields")),
                    expected,
                )
                report = plan.upgrade_threshold(*key)
                self.assertEqual({k: report[k] for k in location}, location)
                self.assertEqual(
                    [
                        tuple(
                            e[k]
                            for k in (
                                "step",
                                "old_d",
                                "new_d",
                                "bytes",
                                "fields",
                                "upgrade_bytes",
                                "upgrade_fields",
                            )
                        )
                        for e in report["upgrades"]
                    ],
                    events[key],
                )
                for e in report["upgrades"]:
                    self.assertEqual(e["reached"], e["step"] <= step)
                    self.assertEqual(e["within_budget"], e["reached"])
                    self.assertEqual(e["within_field_cap"], e["reached"])
                target = next((e for e in events[key] if e[0] > step), None)
                if target is not None:
                    self.assertIsNone(report["reason"])
                    self.assertEqual(report["next"]["step"], target[0])
                    self.assertEqual(report["next"]["additional_bytes"], target[3] - b)
                    self.assertEqual(report["next"]["additional_fields"], target[4] - f)
                else:
                    self.assertIsNone(report["next"])
                    kind = "raw" if not expected[0] else "tail" if expected[2] < 1024 else "top"
                    self.assertEqual(report["reason"], kind)

    def test_ties_empty_stages_and_zero_capacity(self):
        # The two equal children each include tail-only leaves. Left wins a half.
        names = ("a", "b", "c", "d")
        sizes = (17, 2048, 2048, 64)
        layout = Layout.from_specs(
            {k: ("BF16", (n,)) for k, n in zip(names, sizes, strict=True)},
            roles=dict.fromkeys(names, 32),
        )
        self._enumerate(layout)
        p = Plan(layout, step=0)
        first_steps = [p.upgrade_threshold(k, g)["next"]["step"] for k in "bc" for g in range(2)]
        self.assertEqual(first_steps, [1, 3, 2, 4])
        self.assertEqual(p.locate("a")["padded_positions"], 239)
        self.assertEqual(p.upgrade_threshold("d")["reason"], "tail")
        self.assertEqual(Plan(layout, step=1).locate("c")["d"], 64)
        self.assertEqual(Plan(layout, step=2).locate("c")["d"], 32)

    def test_low_caps_pinned_step_and_field_only_stop(self):
        layout = _mixed("qm41")
        b, f = layout.lo
        p = Plan(layout, budget=b - 7, field_cap=f - 2)
        self.assertFalse(p.feasible)
        self.assertEqual((p.step, p.actual_bytes, p.minimum_bytes), (0, b, b))
        self.assertEqual((p.remaining_bytes, p.remaining_fields), (-7, -2))
        self.assertFalse(p.locate("a")["feasible"])
        self.assertEqual(p.receipt()["blocked_by"], ["budget", "field_cap"])
        self.assertEqual(p.receipt()["shortfall_bytes"], 7)
        self.assertEqual(p.receipt()["shortfall_fields"], 2)
        self.assertFalse(Plan(layout, field_cap=f - 1).feasible)
        self.assertFalse(Plan(layout, budget=b - 1).feasible)
        pinned = Plan(layout, step=layout.total, budget=b)
        self.assertFalse(pinned.feasible)
        self.assertEqual(pinned.step, layout.total)
        self.assertEqual(pinned.receipt()["blocked_by"], ["budget"])
        p = Plan(layout, budget=layout.hi[0], field_cap=f)
        self.assertEqual(p.step, 0)
        self.assertGreater(p.remaining_bytes, 511)
        self.assertEqual(p.additional_bytes, 0)
        self.assertEqual(p.receipt()["blocked_by"], ["field_cap"])
        event = p.upgrade_threshold("中文", 2)["next"]
        self.assertTrue(event["within_budget"])
        self.assertFalse(event["within_field_cap"])
        self.assertGreater(event["additional_fields"], 0)

    def test_read_only_and_no_op(self):
        # Synthetic directory only. Reader validates the actual Nano header separately.
        config = json.loads(_mixed("standard").body)
        nano = Layout(config, profile="nano")
        self.assertLess(nano.anchor, nano.total)
        anchor, fields = nano.cost(nano.anchor)
        p = Plan(nano, budget=anchor - 1)
        self.assertFalse(p.feasible)
        self.assertEqual((p.minimum_bytes, p.maximum_bytes), (anchor, anchor))
        self.assertEqual((p.minimum_fields, p.maximum_fields), (fields, fields))
        self.assertEqual(p.receipt()["step_limit"], nano.anchor)
        self.assertIsNone(p.receipt()["next_bytes"])
        self.assertIsNone(p.next_upgrade())
        self.assertEqual(p.upgrade_threshold("f", 2)["reason"], "read_only")
        self.assertEqual(p.upgrade_threshold("f", 2)["upgrades"], [])
        self.assertEqual(Plan(nano, budget=nano.hi[0]).step, nano.anchor)
        with self.assertRaises(ValueError):
            Plan(nano, step=nano.total)
        fixed = Layout.from_specs({"x": ("I8", (3,)), "tail": ("F32", (20,))}, roles={"tail": 16})
        self.assertEqual(fixed.total, 0)
        self._enumerate(fixed)
        self.assertIsNone(Plan(fixed, budget=0).additional_bytes)

    def test_experts_and_table(self):
        p = Plan(_mixed("qm41"), step=0)
        self.assertEqual(p.locate("f", 3)["leaf_group"], 1)
        self.assertEqual(p.locate("f", 3)["tensor_leaf"], 1)
        self.assertEqual(p.locate("j", 1)["leaf_index"], 4)
        self.assertIsNone(p.locate("b", 2)["leaf_index"])
        u = p.upgrade_threshold("中文", 1)
        self.assertEqual([e["new_d"] for e in u["upgrades"]], [64, 32, 16])
        self.assertEqual([e["upgrade_bytes"] for e in u["upgrades"]], [114, 262, 512])
        self.assertEqual(json.loads(json.dumps(u)), u)
        self.assertEqual(p.locate("中文", 3)["n"], 128)
        self.assertEqual(p.locate("中文", 3)["size"], 18)

    def test_invalid(self):
        layout = _mixed("standard")
        for step in (False, -1, 0.0, layout.total + 1):
            with self.assertRaises(ValueError):
                Plan(layout, step=step)
        for fields in (True, -1, 3.0, "10000"):
            with self.assertRaises(ValueError):
                Plan(layout, field_cap=fields)
        p = Plan(layout)
        for group in (False, -1, 0.0, 2):
            with self.assertRaises(ValueError):
                p.upgrade_threshold("a", group)
        with self.assertRaises(KeyError):
            p.locate("unknown")
        with self.assertRaises(ValueError):
            Plan(layout, budget=False)
        with self.assertRaises(ValueError):
            Plan(None)

    def test_billion_groups_no_payload(self):
        count = 10**9
        layout = Layout.from_specs({"w": ("BF16", (count, 1024))})
        self.assertEqual(math.prod(layout.by["w"][1]), count * 1024)
        with patch.object(layout, "runs", side_effect=AssertionError("should not need a run scan")):
            p = Plan(layout, step=count - 1)
            u = p.upgrade_threshold("w", count - 1)
            self.assertEqual(u["offset"], layout.header_length + (count - 1) * 520)
            self.assertEqual([e["step"] for e in u["upgrades"]], [count, count * 2])
            self.assertEqual(u["next"]["additional_bytes"], 262)
            self.assertEqual(p.locate("w", 42)["d"], 32)
            self.assertEqual(p.next_upgrade(), u)


if __name__ == "__main__":
    unittest.main()
