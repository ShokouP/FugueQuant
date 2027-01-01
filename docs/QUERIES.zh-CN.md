# FugueQuant 0.4 科学查询

[English](QUERIES.md) · [科学场的存储方式](SCIENCE-PROFILES.md) · [局部算子](STENCILS.md) · [C 点积接口](../native/science/README.md)

一幅图像可能有上百万个像素，最后要读的却只有几个孔径的净通量。光谱的线心、网格上几个点的导数，也常常只用到场的一部分。存储方式允许时，可以只解出这些位置所在的数据包。

判断结果能不能用，需要算两次误差。先看局部查询和**完整解码后做同一运算**是否一致，再看解码得到的物理量和**原始数据上的测量值**相差多少。第一步完全相同，第二步仍可能超差。

## 从一幅人造图像开始

安装本版 wheel 和 NumPy 即可运行。示例先在临时目录里写一个文件，完整读回一次，再对同一个文件做局部查询。读完之前不要改写文件。

```python
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from fqsci import Field, photometry, query, scaled

y, x = np.indices((96, 112))
image = 3 + 14 * np.exp(-((x - 41)**2 + (y - 43)**2) / 4.0)
field = Field(image.astype("float32"), {"unit": "ADU"})
with TemporaryDirectory() as folder:
    path = Path(folder) / "example.fq"
    path.write_bytes(scaled.dumps(field, 32))
    blob = path.read_bytes()
    digest = sha256(blob).hexdigest()
    decoded = scaled.loads(blob, expected_sha256=digest)
    indices = [9, 420, 9, 5001]
    sample = query.take(path, indices, validation="checked")
    np.testing.assert_array_equal(sample, decoded.values.ravel()[indices])
    options = dict(background=(7, 10), unit="ADU")
    reference = photometry.aperture(path, [(43, 41)], 4, **options)
    info = {}
    flux = photometry.aperture(path, [(43, 41)], 4,
                               validation="selected", report=info, **options)
    np.testing.assert_allclose(flux, reference, rtol=1e-12, atol=1e-12)
    print(len(blob), info, flux)
```

这里按像素中心选区，恰在圆周上的像素也算在内。背景扣除量等于背景环均值乘以孔径内的像素数。天球坐标变换、曝光定标和部分覆盖像素的面积权重由使用者处理。参与计算的样本无效时，结果会标为缺失。[光学示例](../examples/observables.py)还演示了怎样在不等间距的波长轴上测一条孤立谱线。

## 选择检查范围

| 参数 `validation` | 使用场合 | 读取和计算 |
|---|---|---|
| `"full"`，默认 | 初次读取、接收新文件、建立对照 | 读取整个文件，先核查变换尺度，再还原物理场。 |
| `"checked"` | 每次都需要检查整个文件 | 整读并计算摘要。支持的标准布局可在一遍中解析两个数组并解出全部包，其他有效布局走常规路径。 |
| `"selected"` | 已完整检查、随后保持不变的可信文件 | 条件允许时只读描述与所需数据包。遇到某些变换、掩码或受保护的缺失值时可能退回全场重建。 |

指定 `expected_sha256` 后，即使选用局部查询，也要整读文件核对摘要。摘要相同只能确认文件身份。局部查询可能看不到别处的无效值。传入 `report={}` 可以查看实际走了哪条路径以及原因。文件损坏或运算条件不满足时，接口可能抛出异常，请保留失败信息。

## 能计算哪些量

| 模块 | 操作 | 注意事项 |
|---|---|---|
| `fqsci.query` | `take` 按给定顺序取值，可重复 | CSR 索引指向已存储的数值。负数、布尔值和非整数位置不合法。 |
| `fqsci.photometry` | `aperture`、`line_redshift` | 坐标依次为行、列。光谱窗口与静止波长应使用相同单位。 |
| `fqsci.grid_queries`、`fqsci.combined` | `gradient_at`、`laplacian_at`、`gradient_laplacian_at` | 给定网格间距、轴序和边界条件。两种导数一起算时可以共用一次读取。 |
| `fqsci.products`、`fqsci.coalesced` | `matmul` 选行或全矩阵相乘 | 核对矩阵类型和右端项。[矩阵示例](../examples/matrix_queries.py)包含复数和可选的稀疏输入。 |
| `fqsci.windows`、`fqsci.stencils` | 对支持的存储平面预先绑定局部查询 | 重复使用时，建计划的开销和保留的压缩数据也要计入。 |
| `fqsci.scaled` | `prepare`、`dumps`、`loads` | 在编码、逆变换前核查过大或过小的差分尺度。输入前丢掉的单位信息无法事后恢复。 |

双数组科学场使用 d16、d32 和 d64。d128 适用于渐进式场或相应的 QM41 数据包。核算实际文件长度时，各层的尾部填充、目录、元数据、坐标、增益和原样存储的数值都要算上。

## 离线复验

安装 wheel 后，在解压的源码目录运行以下命令。

```sh
python examples/observables.py
python examples/grid_demo.py --output grid.json
python examples/verify_demo.py grid.json
python examples/verify_matrix_queries.py --numpy-only
python examples/packet_queries.py
```

安装 SciPy 后，可以给网格生成命令加上 `--with-scipy`，另取文件名，并给复验命令加上 `--rhs`。矩阵复验去掉 `--numpy-only` 后还会检查 CSR。示例不会覆盖已有的网格结果文件。

## 怎样看待速度和误差

[测试范围与结果](CHECKS-04.md)分别列出公开 Python 模块和研究原型的对照。可选 C99 辅助函数复用 ABI 1 解码器。安装包不含研究用的 Windows 原生算子及第三方实验数据。权重编码、预算、原有读取器和默认权重文件沿用上版规则。
