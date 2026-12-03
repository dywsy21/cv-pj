# 作业九 · 基于深度学习的三维点云补全

从一个角度扫描物体，只能看到一部分表面，因此点云补全是有实际意义且重要的工作。我们在 PCN 数据集上复现了基础补全模型，再用 Flow Matching 调整预测点的位置，尽量补出缺失的结构。

## 点云数据处理

数据来自 ShapeNet，包含飞机、汽车、椅子、桌子等八类物体。训练集有 28,974 件，验证集有 800 件，测试集有 1,200 件。读取时按类别和物体编号配对残缺扫描与完整点云。验证和测试统一用数据集的第一个视角。

原始扫描的点数不固定。超过 2,048 点就无放回抽样，不足就保留原始点，再重复已有点补足。输入最终有 2,048 个三维点，完整真值和最终预测各有 16,384 个点。点的坐标和尺度沿用原始数据。下面的 `valid_mask` 用来区分实测点和重复补位。

```python
valid_count = min(len(cloud), PARTIAL_POINTS)
if len(cloud) > PARTIAL_POINTS:
    source = rng.choice(len(cloud), PARTIAL_POINTS, replace=False)
else:
    source = np.arange(len(cloud), dtype=np.int64)
repeats = rng.choice(source, PARTIAL_POINTS - valid_count, replace=True)
source_index = np.concatenate((source, repeats)).astype(np.int64, copy=False)
valid_mask = np.arange(PARTIAL_POINTS) < valid_count
return cloud[source_index], valid_mask, source_index
```

## 网络模型实现

基础 PCN 先估计大致轮廓，再补细节。最终模型 B17 从同一份扫描得到的几份补全预测里挑点，拼成一份初步补全。第一段流先调整整体形状，第二段在这个结果上再做短程修正，最后把过密的点沿表面分开。推断只需要一份残缺扫描。

可以把 Flow Matching 理解成给每个点预测一个移动速度。网络根据点当前的位置、所处时刻和扫描的几何信息给出速度。两段流各走四步欧拉积分，每一步把速度乘以步长，加到当前坐标上。

```python
position = prior
for step in range(steps):
    time = prior.new_full((len(prior),), step / steps)
    delta = (gain / steps) * model(position, time, prior, condition)
    if gain:
        position = position + delta
return position
```

## 损失函数与训练

训练基础 PCN 时，分别计算粗、细两份预测与完整真值的 Chamfer 距离，再把两项加起来。

短程修正要先解决一个问题。预测和真值里的点没有一一对应关系，怎么给每个预测点指定去处？我们先用非刚性配准把第一段流的输出向完整表面拉近，让相邻的点尽量一起移动。下面的代码按预测点离原始扫描的距离给位移加权。最近的实测点在 0.012 以内时，目标位移为零。超出这个范围后，权重再逐渐增大。

```python
distance, nearest = self.raw_tree.query(self.q)
self.raw_distance = distance
taper_u = np.clip((distance - FREEZE) / (TAPER_END - FREEZE), 0, 1)
self.gate = taper_u * taper_u * (3 - 2 * taper_u)
```

训练时，我们沿移动路径随机挑一个时刻，让网络预测当时的速度。路径中间加一点扰动，起点和终点保持不动。代码里的 `target` 一开始是配准给出的位移，加入扰动后变成当前时刻的目标速度。除了速度误差，训练还用 Chamfer 距离和可求导的 F 分数近似衡量终点，并约束相邻点的速度差。

```python
fraction = time[:, None, None]
position = start + fraction * target
position = position + 4 * fraction * (1 - fraction) * noise
target = target + 4 * (1 - 2 * fraction) * noise
velocity = model(position, time, prior, condition)
cfm_by_object = ((velocity - target) / LOCAL_SCALE).square().mean(dim=(1, 2))
```

短程修正使用 5,120 个训练物体，共训练两轮。图 1 记录了这一阶段的批次总损失。

![B17 短程修正的训练损失](figures/training-loss.svg)

*图 1. 浅色点是训练中记录的批次损失，实线是相邻 7 条记录的中位数。*

## 实验结果

CD-L1 分别计算预测到真值、真值到预测的平均最近距离，再对这两个数取平均。F@0.01 在两个方向上各统计距离小于 0.01 的命中比例，取准确率和覆盖率的调和平均。两项指标先按物体算，再在类内取平均，最后把八个类别等权平均。

```python
pred_tree = cKDTree(prediction)
pred_to_gt = nearest(cKDTree(complete), prediction)
gt_to_pred = nearest(pred_tree, complete)
pred_hit = int((pred_to_gt < F_RADIUS).sum())
gt_hit = int((gt_to_pred < F_RADIUS).sum())
precision, recall = pred_hit / len(prediction), gt_hit / len(complete)
cd = symmetric_mean(pred_to_gt, gt_to_pred)
```

在官方的 1,200 个测试物体上，B17 的 **CD-L1 × 1,000 为 6.0171，F@0.01 为 87.20%**。

## 结果可视化与案例分析

图 2 把测试成绩分到八个类别。飞机的平均距离最低，F 也最高。柜体和沙发的 F 较低，平均距离也偏大。

![B17 在官方测试集八个类别上的平均 CD-L1 和 F-score](figures/test-b17-by-category.svg)

*图 2. 每个点是一类的平均分。CD 越低越好，F 越高越好。*

![沙发、汽车和灯具的残缺扫描、B17 预测和完整真值](figures/completion-cases.png)

*图 3. 每行的三栏使用相同视角和尺度。真值栏的橙点离最近的预测点至少 0.01。*

图 3 里的沙发只扫到一侧，B17 补出了另一侧的大致轮廓，局部仍有缺口。汽车的主体基本成形，部分车身表面还偏离真值。验证集里的灯具保留了灯杆和底座，灯罩上却有一片真值点没有被覆盖。

## 模型新颖性与实验结论

短程流针对的是补全后仍偏离表面的点。为看清它能带来多少变化，我们固定起点和后处理，只切换短程修正。在同一批测试物体上，开启后 CD-L1 × 1,000 平均下降 0.01425，F@0.01 提高 0.184 个百分点。具体到单件，有 682 件两项都改善，317 件只改善一项。

![开启短程修正后在 1,200 个测试物体上的指标变化](figures/test-short-effect.svg)

*图 4. 每个物体只计一次。CD 下降和 F 上升分别算作改善，同分计作未改善。*

![沙发和汽车在开启短程修正前后的真值点覆盖](figures/flow-coverage.png)

*图 5. 前两列的橙点是未命中的真值点。最后一列的绿色表示新增命中，橙色表示失去命中。两组都用了相同的后处理。*

图 5 里沙发净增的命中比汽车多。汽车也多覆盖了一些真值点，双向平均距离却略有上升。F 按阈值统计命中，CD 会算入每个点的最近距离，因此两项指标可能往不同方向变化。

开发验证中也看到类似的取舍。把短程修正都限制为一次网络前向时，直接回归位移的 CD 较低，条件流能覆盖更多离扫描较远的表面。

## 参考文献

1. Yuan 等. PCN: Point Completion Network. 3DV, 2018.
2. Lipman 等. Flow Matching for Generative Modeling. ICLR, 2023.
