# B17 的训练与推断源码

本目录保留实验中所用源码的原文件字节。正式单扫描入口从一份 PCD 生成六份参考点云，调用冻结 E10 与短程 B 各四次，然后执行三步 MLS。入口通过散列校验运行时依赖。运行所需的权重、编译扩展和机器配置位于项目评测机。[推断命令和依赖范围](../../docs/reproduction.md#b17-单扫描推断)

| 文件 | 实现 |
| --- | --- |
| [short_b_single.py](short_b_single.py) · [short_native_worker.py](short_native_worker.py) · [public_worker.py](public_worker.py) | 锁定模型、原生候选点云、条件流与输出校验 |
| [spatial_fm/model.py](spatial_fm/model.py) · [frontier_fm/model.py](frontier_fm/model.py) | 空间速度场与欧拉积分 |
| [selector/selector.py](selector/selector.py) · [candidate_order.py](candidate_order.py) | 几何选择器和候选条件顺序 |
| [deformation.py](deformation.py) · [prepare_pair.py](prepare_pair.py) · [student_train.py](student_train.py) | 配准标签、成对数据准备和 A/B 训练 |
| [STUDENT-RECIPE.json](STUDENT-RECIPE.json) · [redistribute.py](redistribute.py) | 固定训练超参数与最终表面重分布 |

在本目录运行 `sha256sum -c SHA256SUMS` 校验源码快照。冻结 E10 seed 17 的权重 SHA-256 为 `313d403d2c601c7248e53f171405f0f9c8c704591ccf11f3ef2513674ccf087a`。短程 B seed 17 权重的 SHA-256 为 `cc9d246c3276704c4ccd66e6644da6e863077fe5680153dc0a66cbd54a4b3337`。
