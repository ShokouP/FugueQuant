"""Metadata-only budget selection and inverse queries on the FQ upgrade path."""

from __future__ import annotations

import math
import re
from array import array
from functools import cached_property
from itertools import accumulate

from .layout import TARIFF, Layout, need, price, split

_GROUP = 1024
_SIZE = re.compile(r"([0-9]+)(?:\.([0-9]+))?[ \t]*([a-zA-Z]*)")
_UNITS = {"": 1, "B": 1, "kB": 1000}
for _power, _prefix in enumerate("KMGTPEZY", 1):
    _UNITS[_prefix + "B"] = 1000**_power
    _UNITS[_prefix + "iB"] = 1024**_power


def parse_size(value: int | str) -> int:
    """Parse whole bytes or an exact SI/IEC quantity. Never round a byte ceiling."""
    if type(value) is int:
        need(value >= 0, "negative byte budget")
        return value
    need(isinstance(value, str) and len(value) <= 128, "expected bytes or a size such as 2.5 GiB")
    match = _SIZE.fullmatch(value.strip(" \t"))
    need(match is not None, "invalid byte budget")
    whole, digits, unit = match.groups()
    need(unit in _UNITS, "unknown size unit (use B, MB, MiB, GB, GiB, ...)")
    need(not digits or unit, "decimal quantities require a unit")
    digits = digits or ""
    result, remainder = divmod(int(whole + digits) * _UNITS[unit], 10 ** len(digits))
    need(remainder == 0, "size is a fractional number of bytes")
    return result


def _rank(prefix: array, leaf: int, group: int) -> int:
    """One-based stage rank of a full group. Reverse each half-up split exactly."""
    lo, hi = 0, len(prefix) - 1
    path = []
    while hi - lo > 1:
        total = prefix[hi] - prefix[lo]
        mid = (lo + hi) // 2
        left = leaf < mid
        if left:
            hi = mid
        else:
            lo = mid
        path.append((total, prefix[hi] - prefix[lo], left))
    rank = group + 1
    for total, child, left in reversed(path):
        # A left child wins equality. A right child needs a strict inequality.
        rank = ((2 * rank - 1) * total - int(left)) // (2 * child) + 1
    return rank


def _select(prefix: array, rank: int) -> tuple[int, int]:
    """Follow the single child whose count increases from rank - 1 to rank."""
    lo, hi = 0, len(prefix) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        total = prefix[hi] - prefix[lo]
        left = prefix[mid] - prefix[lo]
        after = (2 * rank * left + total) // (2 * total)
        before = (2 * (rank - 1) * left + total) // (2 * total)
        if after > before:
            rank = after
            hi = mid
        else:
            rank -= after
            lo = mid
    return lo, rank - 1


class _Index:
    """One compact prefix per role plus a second prefix for the sole partial stage."""

    def __init__(self, layout: Layout, step: int):
        self.qm41 = layout.profile == "qm41"
        self.prefix = {
            d: array("Q", accumulate((n for _, n, _ in rows), initial=0))
            for d, rows in layout.leaves.items()
        }
        self.base = {d: 128 if d == 128 else 64 for d in layout.leaves}
        self.partial = None
        for d, old, new, used, db, _ in layout.schedule(step):
            if used and used == layout.count[d]:
                self.base[d] = new
            elif used:
                # A prefix can end inside at most one nonempty stage.
                used_by_leaf = split([n for _, n, _ in layout.leaves[d]], used)
                self.partial = d
                self.up = array("Q", accumulate(used_by_leaf, initial=0))
                self.new = new
                self.db = db
                need(self.base[d] == old, "inconsistent partial stage")

        self.starts = {}
        first = dict.fromkeys(layout.leaves, 0)
        offset = layout.header_length
        for key, (dt, shape, role) in layout.by.items():
            n = math.prod(shape)
            start = first.get(role)
            self.starts[key] = (offset, start)
            if not role:
                offset += price(0, n, dt)[0]
                continue
            copies = shape[0] if self.qm41 and role == 64 else 1
            first[role] += copies
            # QM41 validates full group alignment for every expert separately.
            full, tail = divmod(n, _GROUP)
            offset += price(self.base[role], full * _GROUP)[0] + price(role, tail)[0]
            if self.partial == role:
                offset += (self.up[first[role]] - self.up[start]) * self.db
        need(offset == layout.cost(step)[0], "inconsistent planner length")

    def address(self, name, group, dt, role, n):
        offset, first = self.starts[name]
        pos = group * _GROUP
        if not role:
            return offset + price(0, pos, dt)[0], 0, None, None, None
        leaf_delta, local = 0, group
        if self.qm41 and role == 64:
            prefix = self.prefix[role]
            leaf_delta, local = divmod(group, prefix[first + 1] - prefix[first])
        leaf = first + leaf_delta
        d = self.base[role]
        offset += price(d, pos)[0]
        if self.partial == role:
            taken = self.up[leaf + 1] - self.up[leaf]
            before = self.up[leaf] - self.up[first] + min(local, taken)
            offset += before * self.db
            if local < taken:
                d = self.new
        return offset, role if n < _GROUP else d, leaf, leaf_delta, local


def _gap(target, cap, current):
    """Extra cap required, using current charge as baseline when uncapped."""
    return None if target is None else max(0, target - (current if cap is None else cap))


class Plan:
    """A selected FQ prefix, or an explicit audit of a reader's existing step.

    An infeasible cap returns a diagnostic plan. Inspect `feasible` before packing.
    The directory is treated as immutable for the lifetime of this object.
    """

    def __init__(self, layout: Layout, *, budget=None, field_cap=None, step=None):
        need(isinstance(layout, Layout), "expected a Layout")
        if budget is not None:
            budget = parse_size(budget)
        need(
            field_cap is None or (type(field_cap) is int and field_cap >= 0),
            "field_cap must be a nonnegative integer",
        )
        self._layout = layout
        self._budget = budget
        self._field_cap = field_cap
        self._minimum = layout.cost(layout.anchor) if self.read_only else layout.lo
        self._maximum = self._minimum if self.read_only else layout.hi
        if step is not None:
            need(type(step) is int and 0 <= step <= layout.total, "invalid step")
            need(not self.read_only or step == layout.anchor, "only the Nano anchor is supported")
        elif self.read_only:
            step = layout.anchor
        elif (budget is not None and budget < self.minimum_bytes) or (
            field_cap is not None and field_cap < self.minimum_fields
        ):
            step = 0
        else:
            step = layout.pick(budget, field_cap)
        self._step = step
        self._actual = layout.cost(step)
        self._next = (
            layout.cost(step + 1) if not self.read_only and step < layout.total else (None, None)
        )

    @property
    def layout(self):
        return self._layout

    @property
    def step(self):
        return self._step

    @property
    def budget(self):
        return self._budget

    @property
    def field_cap(self):
        return self._field_cap

    @property
    def read_only(self):
        return self.layout.profile == "nano"

    @property
    def minimum_bytes(self):
        return self._minimum[0]

    @property
    def maximum_bytes(self):
        return self._maximum[0]

    @property
    def actual_bytes(self):
        return self._actual[0]

    @property
    def minimum_fields(self):
        return self._minimum[1]

    @property
    def maximum_fields(self):
        return self._maximum[1]

    @property
    def actual_fields(self):
        return self._actual[1]

    @property
    def remaining_bytes(self):
        return None if self.budget is None else self.budget - self.actual_bytes

    @property
    def remaining_fields(self):
        return None if self.field_cap is None else self.field_cap - self.actual_fields

    @property
    def feasible(self):
        return (self.remaining_bytes or 0) >= 0 and (self.remaining_fields or 0) >= 0

    @property
    def next_bytes(self):
        return self._next[0]

    @property
    def next_fields(self):
        return self._next[1]

    @property
    def next_upgrade_bytes(self):
        return None if self.next_bytes is None else self.next_bytes - self.actual_bytes

    @property
    def next_upgrade_fields(self):
        return None if self.next_fields is None else self.next_fields - self.actual_fields

    @property
    def additional_bytes(self):
        return _gap(self.next_bytes, self.budget, self.actual_bytes)

    @property
    def additional_fields(self):
        return _gap(self.next_fields, self.field_cap, self.actual_fields)

    def receipt(self) -> dict:
        """Extend Layout.receipt, retaining the caps even for diagnostic plans."""
        out = self.layout.receipt(step=self.step)
        for key in (
            "budget",
            "field_cap",
            "read_only",
            "feasible",
            "minimum_bytes",
            "actual_bytes",
            "maximum_bytes",
            "remaining_bytes",
            "minimum_fields",
            "actual_fields",
            "maximum_fields",
            "remaining_fields",
            "next_bytes",
            "next_fields",
            "next_upgrade_bytes",
            "next_upgrade_fields",
            "additional_bytes",
            "additional_fields",
        ):
            out[key] = getattr(self, key)
        # For infeasible plans identify the caps violated by the selected step.
        # Otherwise identify the supplied caps that would block one more upgrade.
        blocked = []
        b, f = self._next if self.feasible else self._actual
        if b is not None and self.budget is not None and b > self.budget:
            blocked.append("budget")
        if f is not None and self.field_cap is not None and f > self.field_cap:
            blocked.append("field_cap")
        out.update(
            cap=self.budget,
            unused=self.remaining_bytes,
            minimum=self.minimum_bytes,
            maximum=self.maximum_bytes,
            minimum_step=self.layout.anchor if self.read_only else 0,
            step_limit=self.layout.anchor if self.read_only else self.layout.total,
            header_bytes=self.layout.header_length,
            shortfall_bytes=max(0, -(self.remaining_bytes or 0)),
            shortfall_fields=max(0, -(self.remaining_fields or 0)),
            blocked_by=blocked,
        )
        return out

    @cached_property
    def _index(self):
        return _Index(self.layout, self.step)

    def locate(self, name: str, group: int = 0) -> dict:
        """Return the absolute byte span of one flat, zero-based 1,024-scalar group."""
        need(isinstance(name, str), "invalid tensor name")
        dt, shape, role = self.layout.by[name]
        count = math.prod(shape)
        need(type(group) is int and 0 <= group * _GROUP < count, "group out of range")
        pos = group * _GROUP
        n = min(_GROUP, count - pos)
        offset, d, leaf, tensor_leaf, local = self._index.address(name, group, dt, role, n)
        size, fields = price(d, n, dt)
        unit = TARIFF[d][0] if d else 1
        return {
            "name": name,
            "shape": list(shape),
            "dtype": dt,
            "role": role,
            "step": self.step,
            "feasible": self.feasible,
            "read_only": self.read_only,
            "group": group,
            "pos": pos,
            "n": n,
            "d": d,
            "offset": offset,
            "size": size,
            "fields": fields,
            "padded_positions": (-n) % unit,
            "kind": "raw" if not role else "tail" if n < _GROUP else "coded",
            "leaf_index": leaf,
            "tensor_leaf": tensor_leaf,
            "leaf_group": local,
        }

    def upgrade_threshold(self, name: str, group: int = 0) -> dict:
        """Locate a group and report its exact archive-wide change points in path order."""
        out = self.locate(name, group)
        events = []
        if self.read_only:
            reason = "read_only"
        elif out["kind"] != "coded":
            reason = out["kind"]
        else:
            reason = "top"
            role = out["role"]
            rank = _rank(self._index.prefix[role], out["leaf_index"], out["leaf_group"])
            start = 0
            for d, old, new, length, db, df in self.layout.schedule(self.layout.total):
                if d == role:
                    step = start + rank
                    b, f = self.layout.cost(step)
                    events.append(
                        {
                            "step": step,
                            "old_d": old,
                            "new_d": new,
                            "reached": step <= self.step,
                            "bytes": b,
                            "fields": f,
                            "upgrade_bytes": db,
                            "upgrade_fields": df,
                            "additional_bytes": _gap(b, self.budget, self.actual_bytes),
                            "additional_fields": _gap(f, self.field_cap, self.actual_fields),
                            "within_budget": self.budget is None or b <= self.budget,
                            "within_field_cap": self.field_cap is None or f <= self.field_cap,
                        }
                    )
                start += length
        nxt = next((event for event in events if not event["reached"]), None)
        out.update(upgrades=events, next=nxt, reason=None if nxt else reason)
        return out

    def next_upgrade(self) -> dict | None:
        """Identify the group upgraded by the very next step of the archive."""
        if self.next_bytes is None:
            return None
        remaining = self.step
        for role, _, _, count, _, _ in self.layout.schedule(self.layout.total):
            if remaining >= count:
                remaining -= count
                continue
            prefix = self._index.prefix[role]
            leaf, local = _select(prefix, remaining + 1)
            name = self.layout.leaves[role][leaf][0]
            first = self._index.starts[name][1]
            group = prefix[leaf] - prefix[first] + local
            return self.upgrade_threshold(name, group)
        raise ValueError("inconsistent upgrade schedule")
