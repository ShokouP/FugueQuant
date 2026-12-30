# Allocation V2 · three-choice integer solver

[Return to FugueQuant](../README.md) · [Source](../fuguequant/allocation/solver.py) · [Exhaustive toy tests](../tests/test_solver.py)

Use this standalone API when each group has three options with shared prices and you can supply an integer utility for each option. It maximizes total utility and breaks equal-utility ties in favor of lower total cost. The caller defines the utilities. This API does not change `fuguequant.pack`, which uses a reconstructible prefix.

## A byte budget

```python
from fuguequant.allocation import by_bytes

# Three groups, each with low, medium and high choices.
u = [(0, 30, 37), (0, 16, 70), (0, 8, 10)]
fixed = 128
floor = fixed + 258 * len(u)
x = by_bytes(u, base=floor, budget=floor + 1036)
size = floor + 2 * x.cost
print(x.levels, x.value, size)  # (1, 2, 0) 100 1938
assert size == fixed + sum((258, 520, 1032)[i] for i in x.levels)
```

The 128-byte fixed part is invented for this example. In a real application count the complete header, raw arrays, tails, offsets, level selections and any required external data. The solver assumes fixed overhead independent of the choices. A selection-dependent index needs its own cost model.

`by_bytes` treats 258 B as the starting price of every group. The two upgrade prices relative to that floor are 262 B and 774 B. The returned cost uses **two-byte units** above the floor. The default enforces only a ceiling. Set `window=True` to additionally require that no more than 511 bytes go unused. An unattainable window raises `Infeasible`.

## Other common prices

```python
from fuguequant.allocation import solve, Infeasible

try:
    x = solve([(0, 5, 9), (0, 7, 9)], upper=6, lower=5, prices=(0, 3, 8))
    print(x.levels, x.value, x.cost)  # (1, 1) 12 6
except Infeasible:
    print("No reachable assignment")
```

- Pass three ordinary Python integers per row, including negative values where needed. For a loss use its negative. Choose any fixed-point convention before calling the solver.
- Prices must be the same ordered triple `(0, a, b)` for every group, with `0 < a < b`. `solve` returns the cost in those input units. For a cap omit `lower`. A bounded window must have width strictly smaller than `b` after clipping to the physical range.
- Utility must be additive. Runtime, interactions, model quality and tied storage are outside this contract. Merge physical aliases first. Recompute actual serialized length in the writer.

Run `python -m unittest tests.test_solver -v` to compare small synthetic instances with exhaustive enumeration.
