# FQ archive layout

[Quickstart](../README.md) · [Reference planner](../fuguequant/layout.py) · [Reference arithmetic](../fuguequant/_codec.py)

An archive consists of a 16-byte prefix, a fixed JSON directory and contiguous payloads. Integer fields and numeric arrays are little-endian. Flatten arrays in C order. An archive contains no Python object, executable component or per-file checksum. Keep a trusted SHA-256 separately.

## Directory

| Prefix | Meaning |
|---|---|
| `EPATM01\n` + uint64 body length | Standard anchor. The eighth byte is LF. |
| `EMB2` + uint32 step + uint64 body length | Standard profile at a different step |
| `QM41` + uint32 step + uint64 body length | Four-level profile for designated tables and grouped experts |
| `EPATG01\n` + uint64 body length | Read-only Nano anchor with a pinned directory |

The body is compact UTF-8 JSON with sorted object keys, no extra whitespace and three keys. `format` is 1. `settings` holds the exact codebooks. `arrays` lists records in strict name order for the standard and QM41 profiles. Nano preserves its pinned upstream grouping order. Within a record, the six entries are name, original dtype, shape, role, **anchor** offset relative to the payload and **anchor** length in bytes. These last two fields describe the default assignment, even when a different step is stored. A reader first reconstructs the actual assignment. QM41 uses ASCII-escaped non-ASCII names. Use [the packaged settings](../fuguequant/codebooks.json), excluding dimension 128 for three-level profiles.

Raw tensors have role 0. Count their full original width. Raw FP32, FP16, BF16, FP64, signed 8/16/32/64-bit integers, uint8 and booleans are supported. The Python API uses uint16 as a container for BF16 bit patterns. A coded tensor must be floating point. In the Nano directory the label `MX4` identifies the source expert stacks. Their output representation is BF16.

## Packet prices

Each codeword occupies 16 bytes. A packet ends with one nonnegative FP16 gain shared by its codewords. A field here counts one codeword, one gain, one raw scalar or one header byte.

| Dimension | Positions per packet | Words | Bytes | Fields | Bytes per 1,024 positions |
|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 1 | 18 | 2 | 144 |
| 64 | 1,024 | 16 | 258 | 17 | 258 |
| 32 | 256 | 8 | 130 | 9 | 520 |
| 16 | 256 | 16 | 258 | 17 | 1,032 |

For a run with `n` positions, pay `ceil(n / packet_positions) × packet_bytes`. The final incomplete packet is zero-extended for coding and cropped on decode. The encoder does not pad to a target file size.

The codec rounds inputs to BF16 before the signed 32-position Walsh transform. Dimensions 16 and 32 use modular indices and coordinate reconstruction. Dimensions 64 and 128 encode a path with a closed boundary in a 16-state trellis. The reference implementation defines bit order, invalid words, rounding and the exact inverse transform. A raw tensor bypasses the transform.

## Deterministic budgets

A leaf is an array, or an individual expert for a QM41 expert stack. The tail smaller than 1,024 positions stays at its anchor role. A full group starts at dimension 64, or 128 for a role-128 table. Each stage acts on the indicated role.

| Role | Change | Extra bytes per upgraded group |
|---:|---|---:|
| 16 | 64 → 32 | 262 |
| 16 | 32 → 16 | 512 |
| 32 | 64 → 32 | 262 |
| 64 | 64 → 32 | 262 |
| 128 | 128 → 64 | 114 |
| 128 | 64 → 32 | 262 |
| 32 | 32 → 16 | 512 |
| 64 | 32 → 16 | 512 |
| 128 | 32 → 16 | 512 |

Skip absent roles. At the default step all full groups and tails match their role. For each partially filled stage, split the ordered list of leaves recursively at its midpoint. If a node has `t` upgrades and left and right capacities `a` and `b`, give the left child `round(t a / (a+b))` with halves rounded upward. Give the remainder to the right child. Zero-capacity nodes get zero. Each leaf receives a prefix of its full groups. Reconstruct runs from highest to lowest precision followed by the tail.

When only a byte ceiling is specified and there is a next step, the chosen prefix leaves at most 511 bytes unused. Otherwise the next increase of at most 512 bytes would fit. This bound does not apply after saturation or when a field cap stops the path sooner. A ceiling below the minimum is rejected.

## Random access

```python
from fuguequant import Reader

with Reader("work/small.fq") as reader:
    print(reader.layout.receipt(step=reader.step)["split"])
    for run in reader.runs["layer.out.weight"]:
        print(run.pos, run.n, run.d, run.offset, run.size)
    print(reader.read("layer.out.weight", 1018, 16))
```

Offsets in a reconstructed run are absolute. To read a flat slice, intersect it with the runs, round outward to the touched packets and crop the decoded values. A slice can cross a rate or expert boundary. `Reader.read` does this without decoding the whole tensor.

## Optional field convention, version 1

[Progressive fields](ADVANCED.md) use existing packet codes, codebooks, the canonical directory and the **anchor** step. This convention represents a single real array with the following ordinary entries, stored in sorted name order. An original reader can read each component separately. Reconstruction of the combined field requires the rules below.

| Name | Storage and meaning |
|---|---|
| `field/v1/0/header` | Raw I64 vector with group size (0 disables), bytes per raw value (4 or 8), then one to 32 positive dimensions. |
| `field/v1/0/indices` | Optional raw, strictly ascending, zero-based flat indices in C order. I32 through 2³¹ positions, I64 above. |
| `field/v1/0/values` | Raw F32 or F64 values, one per index. Both sparse arrays are absent for an empty protected set. |
| `field/v1/1/NN/gain` | If group size is positive, raw positive F32 or F64 per group, including the partial tail. |
| `field/v1/1/NN/residual` | A coded BF16 tensor with the requested role. The role determines the dimension of this layer. |

Layer numbers NN are consecutive two-digit decimal numbers from 00 to at most 31. Let n be the product of the header dimensions. Use the standard profile unless any layer uses d=128, in which case use QM41. Under QM41, d=128 uses shape `(ceil(n/128), 128)` and d=64 uses `(1, ceil(n/1024), 1024)`. Other coded arrays carry the original dimensions. Discard the extension beyond n. A shorter prefix may change back to the standard profile. In that case only the directory changes and the retained payload bytes carry over unchanged.

Start from an FP64 array of zeros. In order, decode the first n values of each requested layer to FP32, promote to FP64 and add the product of each value with its layer's corresponding group gain (1 if absent). Overwrite all sparse positions with their exact values. A zero packet gain skips an increment at no reduction in stored cost. Constraints are caller-supplied postprocessing. They do not alter the archive. Prefix lengths include a fresh canonical header and all retained raw and coded arrays. A standalone prefix has its own SHA-256.
