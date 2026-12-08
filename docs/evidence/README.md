# 课程报告的数值证据

| 原件整理后的文件 | 内容 |
| --- | --- |
| [test-summary.csv](test-summary.csv) | 正式发布的公开轨、清洁轨和短程轨，共 23 个角色，各含官方 1,200 与严格 1,189 的类宏平均。F 按百分数，远区召回按 0–1 比例。 |
| [test-short-s17-per-object.csv](test-short-s17-per-object.csv) | 五个短程角色各 1,200 行。包含逐件测试成员、双向最近邻距离、精确率、召回率、F、观测贴合距离和远区召回。`Qstar` 指经同一 MLS 处理的共同起点。|
| [test-short-s17-by-category.csv](test-short-s17-by-category.csv) | 共同起点、短 A 与短 B 的八类绝对分数。|
| [test-short-s17-paired.json](test-short-s17-paired.json) | `B−Qstar` 和 `B−A` 的原始配对差、逐类统计和 10,000 次 bootstrap 区间。F 差按百分点。|
| [test-pcn-baselines.csv](test-pcn-baselines.csv) | PCN A/B/C 三个种子及零步公开权重的两种测试范围。|
| [flow-matching-experiments.json](flow-matching-experiments.json) | 早期噪声和有界条件流测试、六源速度场、直接回归对照，以及扩量训练、第二视角、原生解码器和推断噪声的验证或训练留出结果。含各原件相对路径和 SHA-256。|
| [fj-flow](fj-flow) | `new_branch` 两次训练的配方、损失、验证成绩和测试逐件分数。每次测试共用粗预测，对照两个 Folding 细化器。 |
| [短程 A/B](train-short-ab-s17.csv)、[E10](train-e10-s17.csv)、[PCN](train-pcn-s17.csv)、[清洁母干](train-clean-backbones.csv) | 报告图 1 使用短程 B 的 44 条训练记录。这里也保留短程 A、E10、基础 PCN 和清洁母干的训练数值。|
| [清洁母干验证](validation-clean-backbones.csv) · [入选与终点](validation-clean-selected.csv) | Hyper-PCN 和 SymmCompletion 的官方／严格验证时点。轮编号从 0 开始。|
| [短程三模型融合](validation-short-ensemble.json) | 官方验证 800 件和按几何组隔离的 670 件。这里的 F 沿用原件的 0–1 比例。|
| [正式和验证案例](qualitative-cases.json) | 三件案例的原物体键、两种预测的逐件分数和原始 NumPy 文件 SHA-256。|
| [重复完整点云](PCN-train-exclusions.json) · [无序坐标复核](pcn-canonical-coordinate-overlap.json) | 官方划分的交叠审计和严格评测排除项。|

表格由已完成的运行归档导出，数值列保留原精度。[源文件路径与 SHA-256](source-sha256.json) 保留相对于原工作区的定位信息。原始点云、逐件输出与完整日志在实验工作区。

从仓库根目录运行 `python3 scripts/verify_course_scores.py` 可核对两个范围的物体数、五个角色的类宏平均、逐件 F 的归约，以及 `B−Qstar` 和 `B−A` 的类别配对差。要从原始 XYZ 重新评分，请使用[几何评估器](../../pcn_frontier/evaluate.py)。
