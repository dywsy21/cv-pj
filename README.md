# 三维点云补全 · 计算机视觉作业九

从一份残缺扫描预测 **16,384 个三维点**。项目实现了 PCN 基线及局部几何门控，并训练了从已有补全出发、逐步修正点位置的条件流。最终单模型 **B17** 在 PCN 官方 1,200 件测试上取得 **CD-L1 × 1,000 = 6.017118，F@0.01 = 87.20052%**。

- [课程报告 PDF](docs/report.pdf) · [在线阅读 Markdown](docs/report.md)
- [模型架构说明](docs/pcn-model-architecture.md) · [已完成实验索引](docs/experiments.md) · [Flow Matching 实验数据](docs/evidence/flow-matching-experiments.json)
- [复现说明](docs/reproduction.md) · [分数、训练记录和证据索引](docs/evidence/README.md)
- [消融复现、权重和评测配置](docs/ablation.md)
- [PCN、ShapeNet、MVP 与 KITTI 的缺失协议](docs/completion-dataset-protocols.md) · [Hyper-PCN 与 Simba 在低分样本上的八次补全](docs/pcn-ambiguity-experiment.md) · [预测点云下载](https://github.com/dywsy21/cv-pj/releases/tag/pcn-ambiguity-2026-12-09)

![残缺扫描、B17 补全和完整真值的对照](docs/figures/completion-cases.png)

## 快速核对

```bash
python3 scripts/verify_course_scores.py
```

该命令用保留的逐物体分数复算正式短程对照的两种测试范围、八类宏平均与配对差。安装 NumPy、SciPy、Matplotlib 和中文无衬线字体后，可用 `python3 scripts/plot_course_report.py` 重画训练和测试数据图。案例与覆盖变化图用原测试和验证坐标渲染，完整坐标留在实验档案中。 [绘图与训练复现](docs/reproduction.md)

| 源码 | 用途 |
| --- | --- |
| [`pcn_experiment/`](pcn_experiment/) | PCD 读取、采样、PCN A/B/C、训练与基线评估 |
| [`pcn_flow/`](pcn_flow/) 和 [`pcn_refine/`](pcn_refine/) | 初版流匹配与有界条件流修正 |
| [`pcn_frontier/`](pcn_frontier/) | 几何融合、正式评估、缓存与发布工具 |
| [`reproduction/short_b/`](reproduction/short_b/) | B17 的模型、训练标签、MLS 与正式单扫描入口的源码快照 |

GitHub Release 提供基础 PCN 的 A/B/C 权重、B17 的 E10 和短程 A/B 权重，以及两次 Flow/Folding 训练的权重。评测入口和每件物体的分数随仓库提供。B17 的原生推断使用已部署六路候选和 CUDA 扩展的评测环境。[消融复现](docs/ablation.md) · [模型权重 Release](https://github.com/dywsy21/cv-pj/releases/tag/pcn-ablation-2026-12-08)
