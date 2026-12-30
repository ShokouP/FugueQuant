"""Make two rate plans and read a flat range without writing a file."""

import numpy as np

from fuguequant import Reader, dumps, plan
from fuguequant.allocation import by_bytes


def main():
    state = {
        "in.weight": np.eye(128, dtype="f4"),
        "out.weight": np.arange(32 * 128, dtype="f4").reshape(32, 128) / 4096,
        "out.bias": np.zeros(32, dtype="f4"),
    }
    layout = plan(state)
    for upper in (layout.lo[0] + 500, layout.lo[0] + 2000):
        receipt = layout.receipt(upper)
        blob = dumps(state, cap=upper)
        with Reader(blob) as reader:
            print("cap", upper, "used", len(blob), "left", receipt["unused"])
            print("view", reader.read("out.weight", 1020, 8))
        assert len(blob) == receipt["bytes"] <= upper

    # A separate three-level allocation for user-supplied toy utilities.
    utilities = [(0, 30, 37), (0, 16, 70), (0, 8, 10)]
    fixed = 128
    floor = fixed + 258 * len(utilities)
    result = by_bytes(utilities, floor, floor + 1036)
    length = floor + 2 * result.cost
    print("standalone", result.levels, "utility", result.value, "bytes", length)
    assert length == fixed + sum([258, 520, 1032][i] for i in result.levels)


if __name__ == "__main__":
    main()
