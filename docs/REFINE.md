# Same-length edits for scientific observables

[中文](REFINE.zh-CN.md) · [Offline example](../examples/refine_archive.py) · [File layout](FORMAT.md) · [Progressive fields and read-time constraints](ADVANCED.md)

A useful stored array can still carry a large error in a sum, an aperture measurement or a moment. The optional `fuguequant.refine` module edits an existing local archive. The application supplies the loss and decides whether a trade-off is acceptable. An unchanged reader needs only the resulting file.

The file budget includes the original directory, raw values, all packets and padding. Edited and original files have identical lengths. Targets, reports, gradients and application code stay outside the file. If additional files are required for use, account for them separately. Supplying observables is **targeted offline calibration**. No inference or solver speedup is implied. Ordinary `pack` and `dumps` have unchanged defaults.

## Try it with NumPy

Use a checkout or wheel containing this module. From a checkout, run the following in a fresh environment with Python 3.10 or newer and NumPy 1.26 or newer.

```sh
python -m pip install .
python examples/refine_archive.py --directory demo
python -m fuguequant.edit inspect demo/base.fq demo/packets.json
python -m fuguequant.edit fit demo/base.fq demo/packets.json demo/goals.npz demo/fit.fq
python -m fuguequant.edit audit demo/base.fq demo/packets.json demo/fit.fq
python -m fuguequant.edit scan demo/fit.fq demo/packets.json demo/goals.npz demo/scan.fq --max-words 32
python -m fuguequant.edit audit demo/fit.fq demo/packets.json demo/scan.fq --policy words
```

The example creates a field, an unchanged integer tensor, and three selected packets. Compare `unconstrained.fq` and `accepted.fq`. An otherwise beneficial proposal can violate the mass guard. Both the program and the CLI require new destinations. Omit `--directory` to use temporary files.

* `packets.json` maps tensor names to ordered lists of zero-based physical packet indices or `null` for every packet in that tensor. For example, `{"field":[1,2,3]}`. Order determines all subsequent vectors.
* `inspect` reports the packet dimension, actual FP16 gain, byte offsets, and visible lengths. `start` is a flat scalar offset inside a tensor. `pos` is a scalar offset in the concatenated selection. `offset` and `gain_offset` count bytes from the start of the file.
* `gains` takes a trusted numeric NPZ containing only `gains`, one nonnegative value per packet. It sets these values literally, with binary16 rounding. This command applies no quality gate. The example's `gains.npz` contains the starting values.
* `fit` and `scan` take a numeric NPZ with a flat `target` in selection order, optional nonnegative `weights`, optional `projections` of shape `(r,n)` and optional `totals` of shape `(r,)`. Loading Python objects is disabled. Rejected rounds still produce an exact copy of the input. Read the `round` result to distinguish acceptance.
* `audit` allows only gains by default. `--policy words` freezes gains. `--policy both` permits both. All commands accept `--sha256` for the source. Audit can also pin the revised file with `--output-sha256`. Always use a trusted digest when file identity matters.

## Select once and fit the gains jointly

```python
import numpy as np
from fuguequant import refine as rf

mask = {"field": [1, 2, 3]}
v = rf.select("demo/base.fq", mask)
print(v.gains, v.count, v.source_sha256)
with np.load("demo/goals.npz", allow_pickle=False) as data:
    loss = rf.Quadratic(**dict(data))
fit = rf.refit_gains(v, loss, passes=16)
print(fit.before, fit.trial, fit.after, fit.reason)
receipt = fit.selection.write("fit-only.fq", gains_only=True)
assert rf.verify_changes("demo/base.fq", "fit-only.fq", mask) == receipt
```

A selection can span tensors and rates. `v.take(mapping)` gathers full-shaped real arrays. Expand BF16 bit patterns using `fuguequant.bf16_float` first. `v.scatter(decoded_mapping, y)` returns fresh FP64 copies of the affected tensors with selected positions replaced. Use ordinary decoded values for the fixed background. The default readback used for scoring is FP32 promoted to FP64. A downstream cast, external transform or unit conversion belongs in your objective if it matters. The editor does not generate special instructions for the reader.

Let x be the target and y the selected readback. `Quadratic` minimizes

```text
sum_i w_i (y_i - x_i)^2 + ||P y - b||²
```

The default b is P x. If your rows act on the full field, subtract the contribution of unedited decoded positions from the desired full totals first. The example uses `b = P_selected y_old + P_full (x_full - y_full_old)`. For a penalty weight α, multiply both its row and total by √α. Set `weights=0` to use only projections. Zero-weight directions can be underdetermined.

With codes fixed, substitute one gain per packet. Let z be the unit-gain decode and G the matrix of packet directions with disjoint supports. The reduced Hessian up to a factor of two is `diag(Σ w z²) + (P G)ᵀ(P G)`. The implementation stores only the diagonal, right hand side and r-by-p projection factors for p packets. A coordinate step solves one bounded scalar problem and updates the global residual. The resulting proposal is rounded to FP16 and checked with fresh readbacks. Finite passes and rounding give no global optimum guarantee. For n selected values, fitting uses O(n(r+1) + passes·p(r+1)) operations, with no dense p-by-p or n-by-p matrix.

`v.with_gains(g)` constructs a literal proposal. `rf.try_gains(v, g, objective, guard=...)` checks an external solver's proposal jointly. A stored zero can be reactivated via `v.decode(unit_gain=True)`, which substitutes 1 before decoding instead of dividing by a stored gain. The permitted literal range is 0 through 65,504. A nonfinite or unrepresentable selected F16 readback fails closed.

## Generate legal local changes

```python
m = v.neighbors(0, 0)          # selection packet 0, word 0
print(m.gain, m.codes.shape, m.positions, m.delta.shape)
y = v.decode()
for batch in v.neighbor_batches(batch_words=8):
    for move in batch:
        scores = loss.scores(y, move)
        assert scores[0] == 0
```

For d16 and d32 the ordered list is the original index followed by a negative and a positive lift step per coordinate. If the index is h and the signed continuant coefficients are r, this gives `(h ± r_j) mod q` using full integers. Each index is 16 bytes in little-endian order. A batch has one d. `move.codes` has shape `(1+2d,16)`. `move.values` and `move.delta` are arrays of visible FP32 results promoted to FP64 and differences from row zero. `move.code(k)` returns bytes. `move.positions` indexes the selection. The internal signed inverse Walsh transform is included. The two d16 words in a 32-position window affect the same output interval. Recompute proposals after a change, even at the edge of a padded packet. For a joint proposal use `rf.try_moves(v, [(0,0,2),(0,1,1)], objective)`, which decodes the actual edits together. Never add overlapping deltas as if their rounded sum were exact.

For raw buffers, use `rf.lift_neighbors(words,d)` on 1 to 4,096 index words without gains, `rf.decode_packets(payload,d,unit_gain=True)` on complete packets, or `rf.neighbor_batches(payload,d,visible=n)` with the total visible length in the packet buffer. Raw starts are relative to that buffer. d64 and d128 support gain edits only. Raw arrays have no packet gains.

## Use a custom scientific objective

```python
def objective(y):
    return loss(y) + 0.01 * float((y @ y - target_mass)**2)

def score(current, move):
    # One vector per legal neighborhood. The score can be a surrogate.
    return loss.scores(current, move)

def guard(old, new):
    return abs(new @ new - target_mass) <= abs(old @ old - target_mass)

target_mass = float(loss.target @ loss.target)
step = rf.sweep(fit.selection, objective, score=score, guard=guard,
                order="both", max_words=64)
decision = rf.assess(v, step.selection, objective, guard=guard)
decision.selection.write("joint.fq")
```

The callback sees a read-only live view of the current selection. Copy it if retaining a snapshot. Return one finite, smaller-is-better score per candidate. The incumbent wins ties. With no hook, a `Quadratic` uses fast local differences including the cross-packet residual. Other objectives are evaluated on a fresh vector for every choice. For a known external linear map A, local differences in physical coordinates are `move.delta @ A[:,move.positions].T`. For nonlinear operations, proposal gradients are optional. The gate must evaluate the actual quantity on both decoded states.

A forward and reverse scan form one round. `max_words` counts visits, including revisits. `seconds` is a soft limit checked between visits. The final gate always runs. Under a time limit a partial proposal can be accepted only if the same conditions pass. For reproducible scans prefer a word budget. The optional guard runs only on a strict objective decrease. Callbacks should be deterministic and side-effect free. Exceptions and nonfinite scores abort the call. No file is written until explicitly requested. `assess` can reject several accepted surrogate steps together. Use the same original file and packet order. `Round.updates` counts provisional edits, whereas the file receipt lists actual net changes from the original.

## Verification boundary

File-backed selections verify the complete source and retain selected packets. The default limit is 8,388,608 selected positions. Dense projection rows can dominate RAM. Use small selections when possible. `write` copies the rest of the file in bounded chunks to an exclusive new destination and rechecks the source digest. `dumps` materializes the complete archive. Keep inputs stable throughout. The local interface does not download remote archives.

`verify_changes` compares the entire candidate with the original outside the allowed bytes, checks selected payload validity and rejects changes to unused words. It establishes the editing boundary. It cannot certify which optimizer produced the candidate or how it behaves on other observables. Files with progressive fields expose component tensors. If residual mixing, outlier restoration or read-time constraints affect the final field, include those transformations in an application-level acceptance check.

Run `python examples/check_refine.py --source PATH_TO_TRUSTED_V02` for deterministic, non-scientific fixtures. The optional `--baseline` argument points to a locally built v0.2 native library. Run `python examples/check_sdk.py --sdk PATH_TO_TRUSTED_SDK` for independent reader interchange.
