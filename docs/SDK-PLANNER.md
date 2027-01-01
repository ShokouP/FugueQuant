# Plan an archive and find its next upgrade

[Archive format](FORMAT.md) · [Planner](../fuguequant/planner.py) · [Forward checks](../tests/test_sdk_planner.py)

`Plan` uses tensor names, shapes, dtypes and roles. It reads no values and writes
no archive. Its byte counts cover the 16-byte prefix, JSON directory, raw arrays,
codewords and gains. Each incomplete packet costs its full stored width.

## A four-group example

```python
from fuguequant.layout import Layout
from fuguequant.planner import Plan, parse_size

layout = Layout.from_specs(
    {"left": ("BF16", (2, 1024)), "right": ("BF16", (2, 1024))},
    roles={"left": 32, "right": 32},
)
p = Plan(layout, budget=layout.lo[0] + 300)
assert p.feasible and p.step == 1
assert (p.remaining_bytes, p.next_upgrade_bytes, p.additional_bytes) == (38, 262, 224)

change = p.next_upgrade()
assert (change["name"], change["group"], change["next"]["step"]) == ("right", 0, 2)
assert change["next"]["bytes"] == p.next_bytes

span = p.locate("right", group=1)
assert (span["pos"], span["n"], span["d"], span["size"]) == (1024, 1024, 64, 258)
target = p.upgrade_threshold("right", group=1)
assert [event["step"] for event in target["upgrades"]] == [4, 8]
assert target["next"]["additional_bytes"] == 748
assert parse_size("1.5 GiB") == 1610612736
```

The next step costs 262 bytes. The selected group first changes at step 4, after
two other groups move. Reaching that group needs another 748 bytes of budget.

## Choosing and auditing a step

Use `Plan(layout, *, budget=None, field_cap=None, step=None)`. Treat the supplied
`Layout` as immutable. With no limits the plan uses the original anchor. With
limits it chooses the longest prefix satisfying both ceilings on the [published
path](FORMAT.md#deterministic-budgets). Supplying `step` pins that assignment
and tests it against any limits. To inspect an existing archive, use
`Plan(reader.layout, step=reader.step)`.

* `parse_size` accepts nonnegative Python integers, ASCII integer strings and
  exact decimal quantities with a unit. Use `B`, `kB` or `KB`, `MB`, `GB`, …, `YB`
  for powers of 1000 and `KiB`, `MiB`, …, `YiB` for powers of 1024. The text limit
  is 128 characters. Booleans, floats, signs, exponents, ambiguous units, separators
  inside numbers and fractional bytes such as `0.1 KiB` raise `ValueError`.
* `field_cap` accepts a nonnegative integer. Count one field per header byte,
  raw scalar, codeword or gain. For example, a full d64 group uses 17 fields.
  The d64 → d32 change adds 19 fields and 262 bytes. Both limits must fit.
* **Check `p.feasible` before packing.** Below the minimum, a free selection
  returns the cheapest assignment for inspection with `feasible=False`. A pinned
  step stays pinned. The receipt gives the selected step's `shortfall_bytes` and
  `shortfall_fields`. The packer still rejects budgets below the minimum.
* The Nano `EPATG01` profile is read-only. Its only supported step is the
  anchor. Minimum and maximum equal the anchor cost, and there is no next step.

`p.receipt()` retains the [Layout](../fuguequant/layout.py) ledger keys, including
`bytes`, `fields`, `split`, `by_level` and `header_sha256`. It also includes the
following properties and their field-count equivalents.

| Property | Meaning |
|---|---|
| `minimum_bytes`, `maximum_bytes` | Supported endpoints of the path |
| `actual_bytes` | Charge at the selected step |
| `remaining_bytes` | Budget minus charge, negative on overrun, `None` if uncapped |
| `next_upgrade_bytes` | Increase from this step to its successor |
| `next_bytes` | Total charge at the successor |
| `additional_bytes` | Extra budget needed to reach the successor, floored at zero. Without a cap, measured from the selected charge |

The last three entries are `None` at the end of the path. Receipt key
`blocked_by` lists the supplied caps violated by the current assignment if
infeasible, otherwise by its successor if one exists. A field cap may block
an upgrade even when `additional_bytes == 0`. The 511-byte slack bound only
applies to a feasible byte-selected prefix with a successor whose price exceeds
the byte cap, since the largest single increase is 512 bytes.

## Addresses and change points

Tensor groups start at zero in C order, each covering up to 1,024 logical
scalars. `locate(name, group=0)` gives the current file interval
`[offset, offset + size)`, scalar interval `[pos, pos + n)`, padding count,
dimension `d`, role and field charge. Offsets are absolute at this step and
can move when another group upgrades. A raw group has `kind="raw"` and `d=0`.
A short coded tail keeps its role and has `kind="tail"`. All other coded groups
have `kind="coded"`. Unknown names raise `KeyError`. Invalid groups raise `ValueError`.

`leaf_index` counts leaves within the role, `tensor_leaf` within the tensor,
and `leaf_group` counts groups within that leaf. All three are zero-based and
null for raw tensors. QM41 role-64 stacks have one leaf per expert. Role-128
tables have one leaf and up to three changes per full group, 128 → 64 → 32 → 16.

`upgrade_threshold(name, group=0)` adds `upgrades` in path order, including
past changes. Each entry gives the step, old and new dimensions, whole-file
`bytes` and `fields`, local increments, budget gaps and the two cap checks.
`reached` compares step numbers. An absent cap always passes its check.
`next` is the first future event, or `None` with `reason` equal to `raw`, `tail`,
`top` or `read_only`. `p.next_upgrade()` gives this same report for the group
changed by the next **archive** step, or `None` if there is no successor.
The reported span always describes the current step. Recreate a plan at the
event step to read the resulting address.

## Why the queries are exact

With a validated layout, selection scans at most nine stages. Let `m` count
leaves and raw tensors. The first group query builds a shared index in O(m)
time and space. Completed stages give a base price per role. At most one
stage is partially used. A single proportional split gives its upgraded prefix
per leaf. An address is a tensor start plus the base price of preceding groups
and the extra charge of preceding upgrades. The index gives both counts in
O(1) time with a dictionary lookup. The full receipt separately scans the
directory and runs.

For an internal node of capacity `N`, its left count at prefix `t` is
`floor(t a / N + 1/2)`, where `a` is left capacity. Exactly one child gains
one group from `t-1` to `t`, so following this difference identifies the next
leaf. For the inverse, start with the desired one-based count `j` in the leaf.
For a child of capacity `c`, its count first reaches `j` at the least integer
`t` satisfying

* `2 t c >= (2 j - 1) N` for a left child,
* `2 t c >  (2 j - 1) N` for a right child.

The strict right inequality gives ties to the left. A requested full group
has positive capacity at every ancestor on its path. Apply these integer
inverses up to the root, then add each matching stage's starting step. Empty
stages add zero. Midpoint splits halve the leaf range at each descent, so
both change queries take O(log(m + 1)) time after indexing. No per-group
table is allocated.

Run `python -B -m unittest tests.test_sdk_planner` to compare every prefix
of small layouts against `Layout.runs` and `Layout.schedule`, and to query
a synthetic billion-group shape without any payload.
