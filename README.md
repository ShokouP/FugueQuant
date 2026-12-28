# ATG Compression · v0.1

**[Technical report](https://doi.org/10.5281/zenodo.25708317)** · [PDF](https://zenodo.org/records/25708317/files/ATG-Compression-v0.1.pdf) · Yian Wang, Guangzhou University

How much can a single byte change the best allocation? This example reproduces the four-tile calculation in Section 5 of *ATG Compression: Cyclic Weight Codes under Byte and Field Budgets*. It encodes 24 synthetic integers into a byte stream, reads it back and scores the reconstruction under two separate caps.

| Byte cap | Field cap | Selected modes | Bytes used | Fields used | Rounded loss ↓ |
|---:|---:|:---:|---:|---:|---:|
| 38 | 31 | H L M L | 38 | 31 | 2,059,862 |
| 37 | 31 | M L M L | 34 | 30 | 3,262,193 |
| 38 | 30 | M L M L | 34 | 30 | 3,262,193 |

Reducing either cap by one changes the first tile. The second tile stays at L even though M costs more, because M increases its error.

## Reproduce the example

Use Python 3.10 or later with the standard library. Run these commands from the repository directory. No network, weights or accelerator are needed.

```sh
python -B demo.py
python -B check.py
```

[demo.py](demo.py) prints the source tiles, candidate losses, selected bytes and exact reconstructed fractions. Compare the output with [expected.txt](expected.txt). [check.py](check.py) independently solves the tridiagonal systems over rational numbers and checks the allocation against exhaustive enumeration. With assertions enabled, the final two lines are

```text
PASS  561 codewords, 12 candidates, 81 layouts, 220 budget pairs
PASS  zero, ties, insufficient budgets, wrapping, padding, 8 malformed streams, snapshot
```

## What a packet stores

The example format `CY06` flattens a rectangular array of integers in row order, then groups entries into tiles of six. Each dimension must fit in a positive unsigned 16-bit integer. Input magnitudes must be below 32,768. Pad the final tile with zeros and score only original entries.

| Mode | Vector dimension | Diagonal | Modulus | IDs × bytes per ID | Packet bytes | Packet fields |
|:---:|---:|---:|---:|---:|---:|---:|
| L | 6 | 2 | 169 | 1 × 1 | 3 | 2 |
| M | 3 | 5 | 135 | 2 × 1 | 4 | 3 |
| H | 2 | 16 | 257 | 3 × 2 | 8 | 4 |

Each packet ends with one binary16 gain. Each ID and each gain counts as one field. The header contains the four ASCII bytes `CY06` and two unsigned 16-bit dimensions. Next come all one-byte modes (0, 1, 2), then all signed 16-bit exponents. Each header or control byte costs one field. Packets follow in groups L, M, H and in tile order within each group. All multibyte numbers use little endian. The four tiles therefore cost 20 bytes and 20 fields before their packets.

## Work through the first tile

For a tile, let the exponent be the bit length of its largest absolute entry. The zero tile has exponent zero. For each trial gain in 1, 2, 4, divide entries by the gain times two raised to this exponent. In each vector of dimension `d`, use a tridiagonal matrix `A` with diagonal `a`, upper diagonal +1 and lower diagonal −1. Using one-based indices, compute

```text
c[d+1] = 1, c[d+2] = 0
c[i] = a c[i+1] + c[i+2]                 for i = d down to 1
q = c[1], g[i] = c[i+1]
r[i] = (−1)^(i−1) g[i], u[i] = g[i] g[1]^(−1) mod q
ID = r · round(Ax) mod q
```

Here the inverse is modular. Round to the nearest integer with ties to even. Decode coordinate i by centering the residue of `ID × u[i]`, dividing by `q` and restoring the scale.

In mode H, the first tile `(1,0,0,0,0,0)` has exponent 1. At gain 1 its first pair becomes `x = (1/2,0)`. Rounding `Ax = (8,−1/2)` gives `(8,0)`. With `q = 257`, `r = (16,−1)` and `u = (1,−16) mod 257`, the ID is 128. The centered residues are 128 and 8, so the reconstructed pair is `(256/257,16/257)`. Both remaining pairs are zero. The packet is `80 00 00 00 00 00 00 3c`. Its relative squared error is `1/257`, which gives a rounded loss of 65,281.

## What the check establishes

For each tile and mode, select the gain with the least squared error after decoding. Include a zero packet and favor smaller gains on ties. Round `2^24 × squared error / source energy` to nearest with ties to even, assigning zero loss at zero energy. Sum the four losses.

A dynamic program keeps the best prefix for every exact pair of charges. Any suffix adds identical costs and loss to competing prefixes at that pair. Final ties favor fewer bytes, then fewer fields, then earlier modes in L, M, H order. This small solver checks the objective independently of the efficient ordered sweep in the report.

The optimum is over the candidate packets. At fixed gain and unit scale in H, the input `(−1/2,−1/2)` produces ID 137 with squared error `485/514`. ID 136 gives `1/514`. This wraparound example shows why direct rounding need not find the nearest codeword.

## Scope and attribution

The report uses [OpenAI’s arithmetic tensor geometry](https://github.com/openai/math/blob/2c4c41bc28c6b9ea621a8ca587988cfff55c269c/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf) to bound two alternative decoder interfaces under full-input assumptions in Sections 2–3. The vector encoder here illustrates Section 1. The report discusses its connections to earlier lattice quantization and tridiagonal arithmetic.

`CY06` is a teaching format with small moduli, an identity transform and one gain per tile. It cannot read the production U1 format. The check verifies the arithmetic of U1 packet sizes from the published dimensions. Model conversion, the closed-walk implementation, inference and passage-level experiments are outside this minimal release.

OpenAI Codex and its subagents assisted with implementation, checking and writing. The Zenodo report carries [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This release includes no separate software license.

## Citation

Wang, Y. (2026). *ATG Compression: Cyclic Weight Codes under Byte and Field Budgets* (Version 0.1). Zenodo. [10.5281/zenodo.25708317](https://doi.org/10.5281/zenodo.25708317).
