"""Deterministic byte and field accounting for the portable FQ formats."""

from __future__ import annotations

import json
import math
import re
import struct
from collections import Counter
from hashlib import sha256
from importlib.resources import files
from itertools import accumulate
from typing import NamedTuple

# (scalar positions, stored bytes, fields), one gain per packet.
TARIFF = {16: (256, 258, 17), 32: (256, 130, 9), 64: (1024, 258, 17), 128: (128, 18, 2)}
RAW = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "I32": 4,
    "I64": 8,
    "F64": 8,
    "BOOL": 1,
}
STAGES = (
    (16, 64, 32),
    (16, 32, 16),
    (32, 64, 32),
    (64, 64, 32),
    (128, 128, 64),
    (128, 64, 32),
    (32, 32, 16),
    (64, 32, 16),
    (128, 32, 16),
)
MAX_HEADER = 64 << 20
MAX_LEAVES = 1_000_000
_BOOKS = files(__package__).joinpath("codebooks.json").read_bytes()
if sha256(_BOOKS).hexdigest() != "adbd63211a370c1eb8306e581294ddb8e8e11f1f2b6eb2fddbdb6d08ad718a62":
    raise RuntimeError("codebook integrity check failed")


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def settings(profile="standard"):
    need(profile in ("standard", "qm41", "nano"), "unknown profile")
    result = json.loads(_BOOKS)
    if profile != "qm41":
        del result["128"]
    return result


def _canonical(obj, profile):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=profile == "qm41", allow_nan=False
    ).encode("utf-8")


def price(d, n, dt="BF16"):
    """Cost of n positions. A short final packet still costs its full price."""
    if d == 0:
        return n * RAW[dt], n
    unit, b, f = TARIFF[d]
    packets = (n + unit - 1) // unit
    return packets * b, packets * f


def split(counts, k):
    """Give a proportional prefix to each leaf, rounding halves to the left."""
    cum = list(accumulate(counts, initial=0))
    need(0 <= k <= cum[-1], "split capacity")
    out = [0] * len(counts)
    todo = [(0, len(out), k)]
    while todo:
        lo, hi, t = todo.pop()
        if not t:
            continue
        if hi - lo == 1:
            out[lo] = t
            continue
        i = (lo + hi) // 2
        size = cum[hi] - cum[lo]
        q, r = divmod(t * (cum[i] - cum[lo]), size)
        left = q + int(2 * r >= size)
        todo.extend(((lo, i, left), (i, hi, t - left)))
    return out


def role(key, dt, shape):
    """Default role of a named tensor in the portable three-rate profile."""
    if dt not in ("BF16", "F16", "F32") or len(shape) < 2 or math.prod(shape) < 1280:
        return 0
    alias = re.sub(
        r"\.attention\.self\.(key|value)(?:_proj)?\.weight$",
        lambda m: ".attention.self." + m[1][0] + "_proj.weight",
        key,
    )
    alias = re.sub(
        r"(\.(?:SelfAttention|EncDecAttention))\.([kv])\.weight$", r"\1.\2_proj.weight", alias
    )
    if len(shape) == 2 and alias.endswith((".k_proj.weight", ".v_proj.weight", ".router.weight")):
        return 16
    return 32


class Run(NamedTuple):
    d: int
    pos: int
    n: int
    offset: int
    size: int
    fields: int


class Layout:
    """Small directory plus a path of upgrades. No tensor values are required."""

    @classmethod
    def from_specs(cls, specs, *, roles=None, profile="standard"):
        """specs maps unique names to (dtype label, shape). Roles override defaults."""
        need(profile != "nano", "the Nano anchor is read-only")
        roles = {} if roles is None else roles
        need(set(roles) <= set(specs), "unknown tensor in roles")
        rows = []
        off = 0
        for key, (dt, dims) in sorted(specs.items()):
            shape = list(dims)
            need(dt in RAW, "unsupported dtype")
            d = roles.get(key, role(key, dt, shape))
            need(type(d) is int and (d == 0 or d in TARIFF), "invalid role")
            size = price(d, math.prod(shape), dt)[0]
            rows.append([key, dt, shape, d, off, size])
            off += size
        return cls({"arrays": rows, "format": 1, "settings": settings(profile)}, profile)

    def __init__(self, config, profile="standard"):
        books = settings(profile)
        need(
            isinstance(config, dict)
            and set(config) == {"arrays", "settings", "format"}
            and type(config["format"]) is int
            and config["format"] == 1,
            "invalid format",
        )
        need(
            _canonical(config["settings"], profile) == _canonical(books, profile),
            "unsupported or modified codebook",
        )
        rows = config["arrays"]
        need(isinstance(rows, list) and 0 < len(rows) <= MAX_LEAVES, "invalid tensor count")
        self.profile = profile
        self.body = _canonical(config, profile)
        need(len(self.body) <= MAX_HEADER, "directory too large")
        self.header_length = 16 + len(self.body)
        self.stages = tuple(row for row in STAGES if str(row[0]) in books)
        self.by = {}
        self.leaves = {d: [] for d in TARIFF if str(d) in books}
        b = f = self.header_length
        last = ""
        offset = leaves = 0
        for row in rows:
            need(isinstance(row, list) and len(row) == 6, "invalid tensor entry")
            key, dt, shape, d, off, size = row
            if profile == "nano" and dt == "MX4":
                # Expert stacks store reconstructed logical weights, not MXFP4 bytes.
                need(d == 64, "unexpected Nano expert rate")
                dt = "BF16"
            need(
                isinstance(key, str)
                and bool(key)
                and key not in self.by
                and (profile == "nano" or key > last)
                and "\0" not in key,
                "key order, type or uniqueness",
            )
            last = key
            need(
                isinstance(shape, list)
                and len(shape) <= 32
                and all(type(x) is int and x > 0 for x in shape),
                "invalid tensor dimensions",
            )
            n = math.prod(shape)
            need(n < 2**60 and isinstance(dt, str) and dt in RAW, "invalid tensor size or dtype")
            need(
                type(d) is int and (d == 0 or (d in self.leaves and dt in ("BF16", "F16", "F32"))),
                "invalid role or nonfloating input",
            )
            need(
                type(off) is int
                and off == offset
                and type(size) is int
                and size == price(d, n, dt)[0],
                "anchor offset or length",
            )
            offset += size
            self.by[key] = (dt, tuple(shape), d)
            if d == 0:
                b += size
                f += n
                continue
            copies = 1
            if profile == "qm41":
                need(dt == "BF16", "QM41 coded tensors must be BF16")
                if d == 64:
                    need(len(shape) == 3 and math.prod(shape[1:]) % 1024 == 0, "QM41 expert shape")
                    copies = shape[0]
                if d == 128:
                    need(len(shape) == 2 and shape[1] == 128, "QM41 table width")
            leaves += copies
            need(leaves <= MAX_LEAVES, "excessive leaf count")
            count, tail = divmod(n // copies, 1024)
            self.leaves[d].extend((key, count, tail) for _ in range(copies))
            sb, sf = price(128 if d == 128 else 64, count * 1024)
            tb, tf = price(d, tail)
            b += copies * (sb + tb)
            f += copies * (sf + tf)
        self.lo = (b, f)
        self.count = {d: sum(el[1] for el in rows) for d, rows in self.leaves.items()}
        self.total = sum(self.count[d] for d, _, _ in self.stages)
        self.anchor = 2 * self.count[16] + self.count[32]
        need(
            self.total < 2**32 and self.cost(self.anchor)[0] == self.header_length + offset,
            "step overflow or inconsistent anchor",
        )
        self.hi = self.cost(self.total)

    def schedule(self, step):
        need(type(step) is int and 0 <= step <= self.total, "invalid step")
        for d, old, new in self.stages:
            m = min(self.count[d], step)
            bo, fo = price(old, 1024)
            bn, fn = price(new, 1024)
            yield d, old, new, m, bn - bo, fn - fo
            step -= m

    def cost(self, step):
        b, f = self.lo
        for _, _, _, n, db, df in self.schedule(step):
            b += db * n
            f += df * n
        return b, f

    def pick(self, cap=None, field_cap=None):
        """Choose the longest feasible prefix. With no limits, use the anchor."""
        if cap is None and field_cap is None:
            return self.anchor
        B = self.hi[0] if cap is None else cap
        F = self.hi[1] if field_cap is None else field_cap
        need(type(B) is int and type(F) is int, "integer limits required")
        b, f = self.lo
        need(B >= b and F >= f, f"below minimum {b} bytes, {f} fields")
        step = 0
        for _, _, _, limit, db, df in self.schedule(self.total):
            m = min(limit, (B - b) // db, (F - f) // df)
            step += m
            b += db * m
            f += df * m
            if m < limit:
                break
        return step

    def header(self, step):
        self.cost(step)
        if self.profile == "nano":
            need(step == self.anchor, "only the Nano anchor is supported")
            return b"EPATG01\n" + struct.pack("<Q", len(self.body)) + self.body
        if self.profile == "standard" and step == self.anchor:
            return b"EPATM01\n" + struct.pack("<Q", len(self.body)) + self.body
        tag = b"QM41" if self.profile == "qm41" else b"EMB2"
        return struct.pack("<4sIQ", tag, step, len(self.body)) + self.body

    def runs(self, step):
        """Reconstruct disjoint contiguous spans in storage order."""
        plan = {k: [] for k in self.by}
        up = {(d, new): m for d, _, new, m, _, _ in self.schedule(step)}
        for d, rows in self.leaves.items():
            ns = [a for _, a, _ in rows]
            thresholds = [
                split(ns, up.get((d, v), self.count[d] if v == 64 else 0)) for v in (16, 32, 64)
            ]
            for (key, n, tail), a, b, c in zip(rows, *thresholds, strict=True):
                need(0 <= a <= b <= c <= n, "non-nested prefixes")
                plan[key].extend(
                    (v, qty)
                    for v, qty in (
                        (16, a * 1024),
                        (32, (b - a) * 1024),
                        (64, (c - b) * 1024),
                        (128, (n - c) * 1024),
                        (d, tail),
                    )
                    if qty
                )
        offset = fields = self.header_length
        out = {}
        for k, (dt, shape, d) in self.by.items():
            parts = []
            pos = 0
            for v, n in plan[k] if d else [(0, math.prod(shape))]:
                b, f = price(v, n, dt)
                parts.append(Run(v, pos, n, offset, b, f))
                offset += b
                fields += f
                pos += n
            need(pos == math.prod(shape), k)
            out[k] = parts
        need((offset, fields) == self.cost(step), "inconsistent accounting")
        return out

    def receipt(self, cap=None, field_cap=None, *, step=None):
        if step is None:
            step = self.pick(cap, field_cap)
        size, fields = self.cost(step)
        need(cap is None or (type(cap) is int and cap >= size), "byte cap exceeded")
        need(
            field_cap is None or (type(field_cap) is int and field_cap >= fields),
            "field cap exceeded",
        )
        nxt = self.cost(step + 1) if step < self.total else None
        totals = {}
        bill = Counter(header=self.header_length, code=0, scales=0, raw=0)
        for parts in self.runs(step).values():
            for p in parts:
                rec = totals.setdefault(str(p.d), {"bytes": 0, "positions": 0})
                rec["bytes"] += p.size
                rec["positions"] += p.n
                if not p.d:
                    bill["raw"] += p.size
                else:
                    g = (p.n + TARIFF[p.d][0] - 1) // TARIFF[p.d][0]
                    bill["scales"] += 2 * g
                    bill["code"] += p.size - 2 * g
        need(sum(bill.values()) == size, "byte split")
        n = sum(r["positions"] for r in totals.values())
        return {
            "profile": self.profile,
            "step": step,
            "cap": cap,
            "field_cap": field_cap,
            "bytes": size,
            "fields": fields,
            "next_bytes": nxt[0] if nxt else None,
            "next_fields": nxt[1] if nxt else None,
            "unused": None if cap is None else cap - size,
            "minimum": self.lo[0],
            "maximum": self.hi[0],
            "step_limit": self.total,
            "anchor_step": self.anchor,
            "anchor_bytes": self.cost(self.anchor)[0],
            "header_sha256": sha256(self.header(step)).hexdigest(),
            "by_level": totals,
            "split": dict(bill),
            "positions": n,
            "bpw": size * 8 / n,
            "tensors": len(self.by),
        }
