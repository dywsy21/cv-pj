# B17 怎样从一次扫描补全一把椅子

假设一把椅子的后腿被座面挡住。模型拿到一份残缺的 XYZ 点云，先根据可见部分估计整把椅子的形状，再逐步调整表面上每个点的位置。项目在 PCN 官方测试集上评测的这个版本叫 **B17**。B 指用配准监督训练的短程速度场，17 是训练用的随机种子。[单扫描推断入口](reproduction.md#b17-单扫描推断)

## 一张扫描怎样变成 16,384 个点

1. **四个冻结权重的补全网络先估计形状。** Hyper-PCN 处理原始扫描，还处理沿 X、Z 和同时沿 X、Z 镜像的三个副本。系统把镜像预测转回原坐标。SymmCompletion、CRA-PCN 和 Simba 各处理原扫描一次，共得到七份预测。一个训练好的几何选择器利用其中四份预测和实测点，为每个输出点选一个候选位置，拼成含 16,384 个点的粗补全 `Q`。后续速度场还能参考另外五份点云，即 SymmCompletion、Hyper-PCN 的三份镜像预测和 Simba 的输出。[候选来源](../reproduction/short_b/candidate_order.py#L11) · [选择器和六份点云的组装](../reproduction/short_b/selector/selector.py#L258)
2. **两个速度场接力移动同一批点。** 第一级 `E10` 从 `Q` 出发，走四步欧拉积分，得到中间结果 `Q*`。第二级短程 `B` 接过 `Q*`，再走四步，作小范围修正。每走一步，网络都算出每个点的三维速度，并用它更新该点的 XYZ 坐标。[两级速度场的实际调用](../reproduction/short_b/short_b_single.py#L110)
3. **最后整理表面上的点间距。** 系统用移动最小二乘法（MLS）拟合局部曲面。在能可靠拟合的位置，它把挤在一起的点沿表面稍微推开。经过三轮调整，输出仍是原扫描坐标系中的 16,384 个 XYZ 点。[表面处理实现](../reproduction/short_b/redistribute.py#L141)

## 速度场怎样知道点该往哪里走

两个速度场结构相同，各用一套权重。每一级都接收原扫描、本级的起始点云和五份参考点云。流网络给原扫描留出 2,048 个输入位置，扫描点数不足时用掩码标出填充位置。三维卷积读取一个 64×64×64 的体素网格，二维卷积读取 XY、XZ、YZ 三个 96×96 的投影。对每个点，一个小型多层感知机结合这些空间特征、邻域几何、点的当前位置和当前积分时间，计算三维速度。对椅子后腿上的点来说，速度决定它这一步往哪个方向走、走多远。[空间速度网络](../reproduction/short_b/spatial_fm/model.py#L165)

## 条件流匹配怎样训练

训练短程 `B` 时，同一把椅子的完整点云已知。粗补全和完整点云各有自己的点序。系统先做平滑的非刚性配准，让 `Q*` 靠近完整表面，同时保护靠近实测扫描的点。由此，`Q*` 中的每个点就有了自己的目标位移。训练程序沿移动路径随机取一个时刻，让网络预测该时刻的目标速度。这就是这里用的**条件流匹配（conditional flow matching）**。条件是扫描和由它生成的点云。推断时只需输入一张新扫描。[配准监督的构造](../reproduction/short_b/deformation.py)

短程 `B` 在 5,120 个训练形状上训练两轮。损失同时衡量速度预测误差、终点与完整点云的双向 Chamfer 距离，以及阈值 0.01 附近的精确率和召回率。平滑项约束相邻点的速度差，让邻近表面上的点能一起移动。[训练配方](../reproduction/short_b/STUDENT-RECIPE.json)

## 第二级实际改善了多少

在同一批 1,200 个官方测试物体上，两组都用相同的三轮 MLS。CD-L1×1,000 衡量预测点云和真实点云之间的双向最近邻距离，越低越好。F@0.01 综合衡量该距离阈值下的预测准确率和真实表面覆盖率，越高越好。[正式测试配对结果](evidence/test-summary.csv)

| 配置 | CD-L1 × 1,000 ↓ | F@0.01 ↑ |
| --- | ---: | ---: |
| E10 + MLS | 6.031367 | 87.01657% |
| E10 + 短程 B + MLS | **6.017118** | **87.20052%** |

验证集上表现最好的版本使用训练种子 17、29、43 的三套完整模型。每套模型都处理同一份扫描，最后按对应点对三套预测的 XYZ 坐标取平均。上表中的正式测试成绩来自 B17。另有一项双视角实验，只在训练时加入同一物体的第二张实测扫描，推断仍然用一张。[三模型融合方式](evidence/validation-short-ensemble.json) · [验证集实验记录](experiments.md)

## How B17 completes a chair

Four networks use one scan to estimate the full shape of a chair. A selector picks a position for each of the 16,384 points. The first velocity field moves the points in four steps. The second field adjusts them in four more steps. Both fields use the original scan as a guide. A final step spreads nearby points along the surface. During training, the complete shape gives the model a target for each point.
