# CPU matrix products and progressive fields

[中文教程](ADVANCED.zh-CN.md) · [File layout](FORMAT.md) · [Offline example](../examples/advanced.py)

Use the wheel built from this checkout or install its sources. The v0.2 release can read the component arrays. The new Python methods require this checkout. The first example needs only NumPy and creates its files in a temporary directory.

```sh
python -m pip install .
python examples/advanced.py
```

See [SDK interoperability](VERIFY.md#exchange-archives-with-the-sdk) to compare two checkouts on the same arrays in separate interpreters.

## Reuse a matrix without storing its dense reconstruction

```python
import numpy as np
import fuguequant as fq

rng = np.random.default_rng(4)
weights = rng.normal(0, 0.1, (512, 256)).astype("f4")
v = rng.normal(size=256).astype("f4")
buf = fq.dumps({"W": weights}, roles={"W": 64})
with fq.Reader(buf) as r:
    y_once = r.matvec("W", v)
    matrix = r.bind("W")
print(matrix.shape, matrix.nbytes)
y_again = matrix @ v
np.testing.assert_allclose(y_again, y_once, atol=1e-5, rtol=1e-5)
```

* `matvec` streams validated tiles. `bind` copies and validates the selected packet bytes once. Keep the binding for repeated queries, even after closing the reader. `nbytes` counts retained payload, including shared boundary packets. Python objects, scratch buffers and the result are separate.
* Matrices may have mixed coding dimensions, partial rows or raw storage. For a three-dimensional stack pass `expert=0` to either reader method. For raw packet bytes of a single rate, use `fq.bind_packets(data, d, (rows, columns), backend=cpu)`. Supply whole packets including the padded tail.
* Input is a real vector of length `columns`. The result is FP32. Compare it to the product of **decoded** weights with a tolerance appropriate to your application. Accumulation order, query rotation and BLAS can change the last bits.

### Optional AVX2 backend

On little-endian x86-64 with AVX2, FMA and F16C, build from a trusted local checkout. Use a fresh output name. On Windows with Zig run

```powershell
python -m fuguequant.native fq_cpu.dll --cc zig
python examples/advanced.py --library ./fq_cpu.dll
```

On Linux with Clang replace `fq_cpu.dll` with `libfq.so` and `--cc zig` with `--cc clang`. Pass an explicit backend to both packing and reading when desired.

```python
from fuguequant.native import Native

cpu = Native("./fq_cpu.dll")
with fq.Reader(buf, backend=cpu) as r:
    fast = r.bind("W")
np.testing.assert_allclose(fast @ v, y_once, atol=1e-5, rtol=1e-5)
```

The native encoder records branch bits during long-code search. Small lookup tables reuse adjacent history during reconstruction. A separate fused entry point performs inverse Walsh and checks finite values. For aligned matrix runs the CPU transforms the query and consumes coded weights directly in that basis. For irregular boundaries the C kernel reconstructs at most one packet at a time. NumPy uses bounded tiles. Older ABI 101 libraries remain usable and fall back to the tiled Python matrix path. Check `cpu.fused`. No library path is read from a model.

### Read only the rows you need

Both `bind` and `matvec` accept a nonempty contiguous `rows=slice(start, stop)`. The CLI equivalent is `--rows START STOP`. For the [12.70 GB Qwen4 file](QWEN4.md) the first two rows of this expert share one 258-byte packet. After parsing the directory the binding below reads just that packet.

```python
name = "model.language_model.layers.0.mlp.experts.down_proj"
with fq.Reader("qwen4-35b-a3b-12.70GB.fq") as reader:
    pair = reader.bind(name, expert=0, rows=slice(0, 2))
assert pair.shape == (2, 512) and pair.nbytes == 258
print(pair @ np.ones(512, dtype="f4"))
```

For a live preview without the full archive run `python examples/qwen4_preview.py --matvec`. The example requests a single range from the pinned public revision and checks the length and SHA-256 before multiplying by two example queries. To work offline pass `--packet first.bin` with that exact packet or `--local PATH` with the matching archive.

## Change the encoder objective at fixed length

```python
def absolute(target, reconstruction):
    return np.abs(target - reconstruction)

priority = np.ones(256)
priority[:16] = 4
new = fq.dumps(
    {"W": weights}, roles={"W": 64},
    weights={"W": priority}, metric=absolute, adaptive=True,
)
assert len(new) == len(buf)
```

`pack`, `dumps` and `encode_group` keep existing choices by default. For a single group or field, pass weights directly. For an archive, map tensor names to finite nonnegative arrays broadcastable to each tensor. The default loss is squared error. A callback receives two FP64 copies of shape `(packets, visible_positions)` and returns a finite nonnegative cost for each position. Without weights it may return one cost per packet. The last short packet is scored separately. A deterministic row-local callback gives consistent results across chunk sizes. Every custom search starts with the usual packet, tests two nearby scales (0.875 and 1.125 times the base), and tries a least-squares refit of the stored gain. Each replacement has to lower the supplied cost after decoding. This is a finite search. It cannot guarantee a global minimum.

`adaptive=True` uses local energy to propose one additional scale. For visible BF16 positions in a packet let `n` be their count and each 32-position Walsh block have energy `e[j]` and visible count `n[j]`. Define

```text
C = n * sum(e[j]^2 / n[j]) / sum(e[j])^2
```

An all-zero packet uses zero. At d=64 on a full packet this reduces to `32 * sum(e[j]^2) / sum(e[j])^2`. A packet with `C < 1.25` keeps the ordinary search unless the caller also supplies a custom objective. The first search scale of the short codes, or gamma of the long codes, is multiplied by 1.25 for `1.25 ≤ C < 2`, 1.5 for `2 ≤ C < 4` and 2 above that. Adaptive mode also requires lower BF16 reconstruction SSE and no larger absolute deviation from the source norm, compared with the original packet. The gain and indices can change the archive hash. There is no new packet type, trained state or error table in the file. `pack` returns counts in `receipt["search"]`. A reconstruction objective does not establish task quality.

## Protect peaks and buy whole residual layers

```python
x = rng.uniform(0, 1, size=(71, 71))
x = (x + x.T) / 2
x[0, 0] = 500
options = dict(layers=(64, 64, 32), outliers=1, group_size=71)
plan = fq.plan_field(x, **options)
assert plan == fq.plan_field_shape(x.shape, x.dtype, **options)
limit = plan["prefixes"][1]["bytes"]
p = fq.encode_field(x, **options, cap=limit)
assert len(p) == limit
with fq.FieldReader(p) as f:
    print(f.verify())
    coarse = f.read(1)
    full = f.read()
    assert coarse[0, 0] == full[0, 0] == 500
    first_file = f.prefix(1)
    y = f.matvec(np.ones(71), layers=2)
```

* `layers` lists 1 to 32 dimensions chosen from 16, 32, 64 and 128. Layer 1 represents the field. Each following layer encodes the previous residual. `cap` and `field_cap` jointly select the longest feasible whole prefix. The planner fails below the first prefix. Unused space can be as large as the next layer. The per-upgrade bound for ordinary archives does not apply.
* `outliers=k` stores the k largest magnitudes exactly with ties settled by flat position. Alternatively pass a Boolean mask of the input shape. Protected positions are removed before scale fitting and restored at every prefix. `group_size` controls an additional shared maximum magnitude per contiguous group in C order for each layer. For one gain per row choose the column count. The final group may be short. With no group size, only the built-in FP16 packet gains are used.
* The field API accepts finite FP16, FP32, FP64 or BF16 (including `uint16` bit patterns). The working residual and decoded result are FP64. Position and group metadata are stored explicitly. Residual coding passes through BF16. Group normalization helps with extreme ranges. `pack_field` writes to a fresh file and returns its SHA-256. The planner accounts for raw metadata, indices, protected values and group gains separately in `raw_breakdown`, a subdivision of `split["raw"]`.
* An increment with no packet SSE improvement, or worse supplied error cost, gets a zero packet gain. Search scores the residual in field units with protected entries masked out. The additional adaptive BF16 guards operate on normalized packet values. Projection and nonlinear losses need separate downstream checks. Encoding uses a full FP64 residual plus group and tile scratch. Unprojected field matvec streams FP64 tiles.
* `f.prefix(k)` returns a self-contained archive. `f.write_prefix(path, k)` copies bounded chunks to a fresh file. Both rewrite the directory and reuse the coded bytes. Plain truncation would leave invalid offsets. Check `f.verify()` before copying untrusted data or pass a trusted `expected_sha256` when opening.

## Enforce physical conditions explicitly

```python
rules = [
    fq.physics.bounds(lower=0),
    fq.physics.symmetry(),
    fq.physics.conserve(x.sum()),
]
corrected = fq.decode_field(p, constraints=rules, atol=1e-9, max_iter=128)
print({rule.name: rule.violation(corrected) for rule in rules})
```

The application supplies targets on read. No executable functions are loaded from the file. For an integral use `conserve(total, axis=-1, weights=cell_widths)` with a quadrature array broadcastable to the field and a target per remaining index. For antisymmetry use `symmetry(sign=-1)`. A new condition pairs a projector with a separately evaluated residual.

```python
def zero_wall(a):
    a[:, 0] = 0
    return a

wall = fq.physics.Constraint("wall", zero_wall, lambda a: a[:, 0])
bounded = fq.physics.project(full, [wall, fq.physics.bounds(0, 1)])
```

Each sweep applies the projectors in order, restores fixed entries, and checks the largest absolute residual of every condition. Inconsistent constraints or lack of convergence raise an error. Specify tolerances in physical units. Reading a field with constraints pins the protected entries automatically. For a separate call to `physics.project`, pass a Boolean `fixed` mask if needed. To multiply a globally projected field, materialize the projected field first and use `corrected @ v` with a conforming vector. Field matvec applies only local gains and exact replacements.

## CLI equivalents

Prepare `matrix.npz` with key `W`, `importance.npz` with the same key, a square `field.npy` and conforming vectors. Each output path must be new.

```sh
fq pack matrix.npz model.fq --adaptive --weights importance.npz --metric absolute
fq matvec model.fq W v.npy product.npy
fq field-plan field.npy --layers 64 64 32 --group-size 64 --outliers 2
fq field-pack field.npy data.fq --layers 64 64 32 --group-size 64 --outliers 2
fq field-read data.fq layer1.npy --layers 1 --symmetric
fq field-prefix data.fq preview.fq --layers 2
fq field-matvec data.fq field-vector.npy result.npy --layers 2
```

For byte and field limits add `--bytes` and `--fields` to both field planning and packing. The CLI accepts a Boolean `--mask` NPY instead of a top-k count. Use `--library` to opt into the native backend for computation. Python exposes arbitrary cost and projection callbacks.

### Example with periodic velocity data

```python
velocity = rng.standard_normal((2, 31, 32))
flow = fq.encode_field(velocity, layers=(64, 32), group_size=32)
condition = fq.physics.divergence_free(spacing=(0.25, 0.5))
projected = fq.decode_field(flow, constraints=condition)
print(condition.violation(projected))
```

Use component-first arrays shaped `(2, nx, ny)` or `(3, nx, ny, nz)`, with periodic boundaries and uniform spacing along each spatial axis. The CLI accepts `field-read flow.fq velocity.npy --divergence-free 0.25 0.5`. The divergence uses backward differences. At each nonconstant frequency the code removes the projection onto the conjugate of the difference symbol and checks the result in physical space. This preserves the mean in the absence of other constraints or pins. The operation needs full-field FFT workspace. Other boundary conditions and stencils require their own projector.
