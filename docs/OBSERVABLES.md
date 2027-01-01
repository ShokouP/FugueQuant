# Test a physical quantity after decoding

[Scientific profiles](SCIENCE-PROFILES.md) · [Edit API](REFINE.md) · [完整中文示例](#在读回后的网格上评估修订)

A file-size cap controls storage. For scientific arrays, decide which measurements the decoded field must preserve. This release includes two independent tools. The `fqsci` profiles store a selected field and essential metadata. The `fuguequant.refine` editor can change selected packets in a completed archive without increasing its size.

These examples generate their inputs locally. They need only NumPy and the installed package. Run them from the v0.3.0 source tree. They do not read a model, fetch data or use a GPU.

```sh
python examples/science_grid.py
python examples/science_refit.py
python examples/refine_archive.py
python -m unittest discover -s tests -p "test_observable_bridge.py" -v
```

## Two questions about the budget

**Will a representation fit?** [science_grid.py](../examples/science_grid.py) prepares a nonnegative grid twice. Both representations have the same upper limit, determined by the full plain file. The `wet` profile spends bytes on the support mask and stores only positive samples in the residual. Check `split`, the number of negative values, changes in positive support and the relative error. A plain reconstruction can have almost no error in its sum while introducing negative values. Other grids may cost more with a mask. Recompute the plan for every representation.

**Can an existing file improve at the same length?** [science_refit.py](../examples/science_refit.py) starts from a plain 32 by 32 grid with a smooth peak. It changes two packets while keeping the descriptor, header, other packets and total length fixed. This comparison uses equal actual lengths. The example reports both the chosen aperture error and the squared error over the whole grid. The latter can increase.

## Trace an edit

1. Make the target explicit. The observable sums the central pixels after estimating a background from a surrounding ring. The example gets its target from the uncompressed field. That target is used during encoding, so this operation is targeted calibration.
2. Use `fs.inspect` to separate the file ledger, descriptor and decoded residual. Select two physical packet numbers with `rf.select`. Outside the selection, keep the original decoded residual. Substituting the source values there would give an unattainable result.
3. Evaluate in physical units. `view.scatter` inserts a trial into the decoded residual. Cast it back to float32 and apply `fs.reconstruct`, including the per-block centering, scale and mean. This example uses the plain profile. An explicit structured profile may also need its inverse transform before scoring. Always check the delivered file with `fs.loads`.
4. Fit two gains jointly. The least-squares fit proposes a change to the gain of each packet. `rf.try_gains` checks the actual rounded FP16 gains with the codewords held fixed. `rf.verify_changes(..., policy="gains")` rejects changes to any other bytes.
5. Scan short words, including the current word. The demonstration evaluates every legal choice visited on the full reconstructed grid. The quadratic fit and the word search are proposals. A global check with `rf.assess` compares the combined result against the original. The aperture error cannot increase and the grid L2 error cannot increase by more than 2% in this example. An application's tolerance must come from its own requirements.
6. Read the actual bytes again. The independent comparison checks the allowed byte ranges, descriptor and file length, then evaluates the same physical conditions on the returned field. For a worked example of a full rollback, run [refine_archive.py](../examples/refine_archive.py).

The short-code neighborhood is available for d16 and d32. Gain edits also apply to the longer packet types. Each sweep is local. The output carries no claim of global optimality. The optional costs are incurred during offline editing. No solver speedup has been established.

## What to check beyond the example

- Compare both fixed-length edits and alternatives that merely share a cap. Count all information needed for reconstruction. A restored FITS, image or grid product has its own size.
- Record accuracy on secondary quantities, range violations, failed proposals and unrepresentable budgets. Preserving a total does not ensure positivity. Keeping a broadband spectrum close can still change a narrow band. For a sparse matrix, symmetry and a positive diagonal alone do not establish positive definiteness.
- Compare with lossless storage, scalar coding and domain-specific codecs. In our development checks other codecs met more of the engineering thresholds overall. The synthetic examples here demonstrate the API and do not establish a general compression advantage.

## 在读回后的网格上评估修订

安装后按本页开头的命令运行。三个例子都用自制数组。第一个例子用同一文件上限比较普通网格与单独保存正值位置的表示。两种表示的实付字节可以不同。第二个例子只允许改动普通文件的两个包，修改前后实长严格相等。第三个例子演示整轮回退。

`science_refit.py` 先用环形背景估计中心区域净和。它把候选残差放回完整数组，恢复块内均值和物理尺度，再用目标净和与全场误差决定是否接纳。该示例要求净和误差不增加，且全场 L2 误差最多上升 2%。这个标准只服务于示例。源场的目标参与了搜索，属于离线定向校准。应用应另查非负性、守恒、局部频带等必要条件。默认权重编码依旧不使用校准样本。

普通 FQ Reader 可以读到描述张量和残差张量。恢复坐标、单位、掩码与数据值请使用 `fqsci.loads`。科学适配器处理的是所选字段，输出格式的其他数据及元信息需要单独保存和计费。
