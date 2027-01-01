# How to check a scientific query

[Query guide](QUERIES.md) · [中文指南](QUERIES.zh-CN.md) · [Generated test field](../examples/grid_demo.py) · [Offline verifier](../examples/verify_demo.py)

## A finer grid can give a worse derivative

[![Relative errors of a discrete Laplacian on two synthetic grids at d16](assets/grid-errors.png)](assets/grid-errors.svg)

Recreate the example from the tagged source, with the matching wheel installed. The two commands use NumPy on CPU. The generator creates its own fields and refuses to overwrite an existing report.

```sh
python examples/grid_demo.py --output grid.json
python examples/verify_demo.py grid.json
```

The figure uses the same periodic analytic field at two resolutions. We held the coding tier fixed. The finer grid took more bytes. It also increased the factor multiplying local differences in a second derivative. Even if the field looks accurate, small reconstruction errors can dominate those differences.

| Grid at d16 | Complete file | Field error | Laplacian discretization | Laplacian change from coding | Query vs full decode |
|---|---:|---:|---:|---:|---:|
| 16 × 24 | 3,397 B | 0.659% | 2.14% | 5.98% | 0% |
| 32 × 48 | 4,526 B | 0.688% | 0.54% | 24.89% | 0% |

Let `a` denote the analytic derivative, `b` the stencil on the original grid, `c` the same stencil on the fully decoded grid, and `q` the query. The example checks the vector identity

```text
q - a = (b - a) + (c - b) + (q - c)
```

The chart compares the relative norms of the first two terms, dividing by the norm of `a` and of `b`, respectively. The third term checks the implementation against the decoded reference. These percentages cannot be added. For a physical calculation, choose a tolerance on the final observable in advance and include the discretization, data and unit errors in that decision.

## Python paths included in this release

We timed the same 15 Python modules supplied here, installed as an extension to v0.3.0 before packaging. The measurements below are local, descriptive results. The data files and the research timing harness are outside the source distribution. The offline examples exercise the interfaces with generated inputs. They do not reproduce the study timings.

* We used one CPU core, single-threaded numerical libraries and a warm operating-system file cache. Each call started from the file path and returned the computed answer. We interleaved methods, with two warm-ups and 13 timed rounds. For each task we took the median of the 13 ratios of reference time to candidate time, then the median across tasks. A ratio above one favours the candidate.
* In 303 comparisons over 153 files at d16, d32 and d64, `checked` gave identical results to `full` across indexed reads, matrix products, photometry, spectra and derivatives. The median time ratio was **1.632×**. Both read 24,928,827 bytes when each task was called once. The Python-tracked peak was higher in 294 of the 303 cases. These counts measure bytes returned by the reader and Python allocations. They do not measure disk traffic or process-wide peak memory.
* Under `selected`, 261 cases used direct access. The other 42 fell back to full decoding because of masks or nonfinite samples. The median against `full` was 2.013×, with five clear slowdowns. This comparison changes what is checked on each call. Only use the lighter policy on a previously validated immutable file.
* On 24 grid cases, requesting the gradient and Laplacian together cut the reader byte count in half. Against calling the two separate queries, the median ratio was 1.926× with `full`, 1.871× with `checked` and 1.867× with `selected`. Against a baseline already sharing the read, the corresponding ratios were 1.052×, 1.081× and 1.081×. Most of the observed saving came from sharing access.
* Only 48 of the 303 tasks had a separate original-data acceptance threshold in that comparison. Of those, 22 passed and 26 missed it. The remaining 255 were checked for agreement with the decoded reference. They carry no original-data pass claim.

We classified a clear speedup by a median ratio of at least 1.10 with the lower quartile above one. For a slowdown we applied the same rule after reversing the ratio. These are engineering criteria. Task counts include repeated tiers of the same inputs.

## Separate native experiment

The following results apply to an **unreleased CPU research prototype**. They do not measure the speed of this wheel or the optional C99 dot-product example. We used the same files within each comparison, with the timing procedure above and per-call times for repeated batches. The prototype was restricted to previously validated files.

We compared 56 tasks at three tiers, giving 168 cases. The results were bitwise equal to three full-decoding references in all 168. Against the original scientific quantities, **58 passed and 110 missed** their preassigned error requirements. A nonfinite error score counted as a failure. The table keeps both populations visible.

| Reference used in the same run | Median, all 168 | Median, 58 passing |
|---|---:|---:|
| Public v0.3.0 full reconstruction and calculation | 9.265× | 9.062× |
| Optimized full reconstruction and calculation | 3.374× | 3.035× |
| Earlier optimized packet implementation (R2) | 2.886× | 2.866× |

The earlier packet implementation used a different floating-point reduction order. It matched the full reference bitwise in 50 cases, including 16 passing cases. Relative to that implementation, the largest speedup was 7.520×. Three frame-mean calculations were slower, at 0.417×, 0.465× and 0.768×. An additional tenfold gain over R2 was not achieved. Restoring reference accumulation order sometimes requires extra reads or full materialization. The final prototype decoded all packets in 90 cases.

## Compatibility and scope

Use [the four-tier example](../examples/packet_queries.py) for the packet and budget interfaces. d128 is available in the applicable QM41 and progressive paths. The two-array scientific field profile accepts d16, d32 and d64. The [optional C99 helper](../native/science/README.md) takes up to eight real float32 probes through the existing ABI. It is supplied as source.

All examples use generated inputs. Model quality, GPU execution, network latency, cold-cache performance and physical validity outside the stated checks remain unmeasured here.
