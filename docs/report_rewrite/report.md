---
title: "三维点云补全：从条件流修正到观测几何与结构可辨识性研究"
author: "计算机视觉 · 作业九课程报告与拓展研究"
date: "2026 年 12 月"
using_title: true
using_table_of_content: true
---

\newpage

# 引言与工作总览 {-}

实际三维传感器受限于单视角遮挡与有限视场，采集到的物体点云往往存在大面积结构缺失。**三维点云补全（3D Point Cloud Completion）** 要求模型以一份残缺点云 $X \in \mathbb{R}^{N \times 3}$ 为输入，在尽可能忠实保留已观测几何的前提下，预测出完整的稠密三维表面 $\hat{Y} \in \mathbb{R}^{M \times 3}$（本课程任务取 $N = 2048$、$M = 16384$）。

本报告由相互衔接的两部分构成：

- **上篇（课程核心任务，严格对照作业九六大评分细则）**：完整呈现我们在 PCN 数据集上的端到端工程与算法演进——从 264,766 份 PCD 文件的数据校验与固定点数采样出发，依次实现标准 PCN 基线、距离自适应高斯局部门控（PCN-C）、噪声起点 Flow+Folding 探索、冻结起点上的有界条件流，直至最终单模型 **B17**（多主干几何选择器 + 两级有界条件流 $E_{10}$/短程 $B$ + 三轮 MLS 重分布）。在 PCN 官方 1,200 件测试集上，B17 取得 **CD-L1 × 1,000 = 6.0171、F@0.01 = 87.20%**，相较经典 PCN 基线（10.4930 / 65.68%）及当前代表性公开模型（Hyper-PCN 6.21 / 85.75%）均有显著提升。
- **下篇（拓展研究工作）**：在深入剖析 B17 的成败案例（如大面积遮挡灯罩漏覆盖、CD 与 F 指标反向变动）后，我们发现传统补全基准将残缺扫描抽象为单一“点数”并以单一真值全局平均打分的范式存在根本盲区。为此，我们建立了基于**前向观测算子 $\Phi_\pi$** 与**相容解纤维 $\mathcal{F}_{\varepsilon,k}$** 的统一理论框架与精确连续几何验证器，系统揭示了观测协议特化、面积稀释、排行榜参考答案敏感性与未校验多样性四大失真，探索了观测端遮挡优化与推断端**体素扩散 + 解码期硬射线雕刻（Hard Ray Carving）**，并进一步沉淀出标准化四赛道基准 **ObsComp-3D v1.0**（41,465 条标定观测记录）。

\vspace{1.0em}
\noindent\rule{\linewidth}{0.8pt}
\begin{center}
\vspace{-0.2em}
{\Large\bfseries 上篇：基于深度学习的三维点云补全（课程核心任务）}
\vspace{-0.2em}
\end{center}
\noindent\rule{\linewidth}{0.8pt}
\addcontentsline{toc}{section}{\textbf{上篇：基于深度学习的三维点云补全（课程核心任务）}}

# 点云数据处理与无泄漏划分

本任务采用 **PCN Point Completion Dataset**（Yuan 等，2018），源于 ShapeNet 三维网格库，涵盖飞机（airplane）、柜体（cabinet）、汽车（car）、椅子（chair）、灯具（lamp）、沙发（sofa）、桌子（table）与船只（watercraft）共 8 个常见类别。每个训练样本包含 8 个随机视角的深度反投影残缺点云及 1 份在完整网格上均匀采样的 16,384 点真值，验证集与测试集默认采用视角 00 进行单扫描评测。

## 全库核验与重复真值审计

在直接读取原始文件前，我们依据官方 `PCN.json` 对全库 **264,766 份 PCD 文件** 完成了结构校验、坐标有限性检查与真值哈希比对。审计在官方 28,974 训练 / 800 验证 / 1,200 测试划分中发现 **14 对跨训练与留出划分的重复真值**（涉及验证集 3 件与测试集 11 件）。为同时满足官方可比性与零泄漏严谨性，后续所有核心实验均同步保留两套测试口径：**官方测试集（Official，1,200 件，每类 150 件）** 与剔除跨划分重复样本后的 **严格测试集（Strict，1,189 件）**；从零训练的清洁基线均使用剔除重复后的 28,960 件纯训练集（表 \ref{tab:pcn_split}）。

\begin{table}[htbp]
\centering
\caption{PCN 点云补全数据集划分与严格去重口径}
\label{tab:pcn_split}
\small
\renewcommand{\arraystretch}{1.15}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrrl}
\toprule
划分 & 物体总数 & 视角数/件 & 输入点数 $N$ & 真值点数 $M$ & 说明 \\
\midrule
训练集（Train） & 28,974 & 8 & 2,048 & 16,384 & 清洁自训轨排除 14 重复项，余 28,960 件 \\
验证集（Val） & 800 & 1 & 2,048 & 16,384 & 严格无重子集 797 件，用于择权与超参验证 \\
测试集（Test） & 1,200 & 1 & 2,048 & 16,384 & 8 类各 150 件；严格去重子集 1,189 件 \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}

## 固定点数采样与有效点掩码

原始深度反投影扫描的有效点数并不固定（从数百点到三千余点不等）。若对不足 2,048 点的扫描直接补零，会在坐标原点引入虚假点簇并污染局部邻域特征；因此我们在保留原始规范坐标与尺度的前提下，对超过 2,048 点的扫描做**无放回随机采样**，对不足 2,048 点的扫描保留全部实测点再**有放回重复采样**补齐，同时显式维护布尔掩码 `valid_mask` 以区分真实观测与重复补位（供后续局部近邻检索屏蔽重复点）：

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

# 网络模型实现：从 PCN 局部门控到两级条件流 B17

我们的模型研发遵循清晰的问题驱动路径：首先完整复现并改进经典 PCN 编码-折叠架构；随后针对单步解码难以兼顾全局合理性与局部贴合度的问题，探索了从噪声出发的流匹配生成，并最终确立了**以已有补全为起点的两级有界条件流修正框架（B17）**。

## 基础 PCN 与距离自适应局部门控（PCN-A / B / C）

标准 **PCN（Variant A）** 采用双层 PointNet 编码器提取 1,024 维全局特征 $g$：全连接分支预测 1,024 个粗锚点 $Y_{\text{coarse}} \in \mathbb{R}^{1024 \times 3}$；细化分支以每个粗锚点为中心展开 $4 \times 4$ 二维规则网格（步长覆盖 $[-0.05, 0.05]^2$），拼接全局特征与锚点坐标预测局部偏移，最终折叠输出 $1024 \times 16 = 16384$ 个稠密点。

然而，标准折叠解码器仅依赖全局池化向量 $g$，导致可见区域的精细几何在压缩过程中流失。为此，我们在共享完全相同主干权重初始化的前提下设计了两个递增变体：

- **PCN-B（无门控局部特征注入）**：对每个粗锚点 $c_i$，仅在 `valid_mask=True` 的实测输入中检索 $K=8$ 个最近邻点，将相对偏移与底层逐点特征编码并最大池化为局部描述子 $l_i$，投影后叠加至折叠隐层。
- **PCN-C（距离自适应高斯局部门控）**：当粗锚点落在大面积遮挡的未知区域时，强行注入远处实测点的局部特征反而会引入错位噪声。PCN-C 根据锚点到最近有效观测点的平方距离 $d_{\min,i}^2$ 计算高斯衰减门控 $g_i = \exp(-d_{\min,i}^2 / 2\sigma^2)$（取 $\sigma = 0.05$），使可见区域充分利用高保真局部特征，而远区平滑回退至全局形状先验：

```python
# PCN-B / PCN-C 局部近邻描述子与高斯距离门控（pcn_experiment/model.py）
encoded = self.local_mlp(torch.cat((offsets, features), dim=-1))
local = encoded.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(dim=2)
if self.variant == "C":
    nearest_squared = offsets[:, :, 0].square().sum(dim=-1, keepdim=True)
    gate = torch.exp(-nearest_squared / (2 * GATE_RADIUS**2))
    local = local * gate.to(local.dtype)
```

## 噪声起点生成探索（Flow + Folding）

在改进 PCN 之余，我们也从零实现了端到端生成式路线：以高斯噪声为起点，借助 PoinTr 风格的条件编码器驱动 **20 步 Heun 积分流匹配** 生成粗点云，再接 Folding 细化器上采样至 16,384 点（并分别对比真值预训练细化与粗预测微调细化）。尽管将训练集从 5,120 件（版本 96eb5dc）扩展至全量 28,960 件（版本 51b5bfb）使测试 CD-L1 从 24.58 大幅降至 16.50、F@0.01 从 30.66% 升至 42.47%，但从纯随机噪声跨越大尺度传输仍显著劣于从已有确定性补全出发的有界流修正。这一实证直接确立了我们后续的核心范式：**将条件流用于几何起点的渐进式有界精修，而非盲目替代粗结构估计**。

## 最终架构：多主干几何选择与两级有界条件流（B17）

在冻结基础 PCN 起点上验证了四步有界条件流可带来 **−1.548 CD / +6.67 pp F** 的大幅收益后，我们将这一机制扩展至多路现代主干之上，构建了完整的单扫描推断系统 **B17**（见图 \ref{fig:arch_b17}）：

\begin{figure}[htbp]
\centering
\includegraphics[width=0.95\textwidth]{figures/fig_arch_b17.pdf}
\caption{B17 单扫描三维点云补全流水线与条件速度场结构}
\label{fig:arch_b17}
\end{figure}

1. **多主干候选生成与学习式几何选择器（$X \to Q$）**：推断阶段仅输入一份残缺扫描 $X \in \mathbb{R}^{2048 \times 3}$。系统在内部将 $X$ 及其沿 $X$、$Z$ 与 $XZ$ 镜像的副本送入冻结权重的 Hyper-PCN，并并行调用 SymmCompletion、CRA-PCN 与 Simba，共生成 7 份候选预测（镜像预测均转回原坐标系）。学习式几何选择器综合其中 4 份互补预测与实测扫描，逐点挑选最优位置拼装为 16,384 点初始补全 $Q$，同时将另外 5 份候选与原扫描共同组成共享几何条件。
2. **两级空间条件速度场接力积分（$Q \xrightarrow{E_{10}} Q^* \xrightarrow{B_{17}} \hat{Y}$）**：两级网络共享相同的多尺度空间编码架构——将原扫描、当前点云与 5 份参考候选体素化为 $64^3$ 网格经 3D 卷积提取体特征，同时在 $XY$、$XZ$、$YZ$ 三个正交平面构建 $96^2$ 投影经 2D 卷积提取多视图特征，再由逐点 MLP 结合当前坐标 $p_t$、邻域几何与时间步 $t \in [0, 1]$ 预测三维速度 $v_\theta(p_t, t \mid \mathcal{C})$。第一级广视训练速度场 **$E_{10}$** 从 $Q$ 出发执行 4 步欧拉积分得到中继表面 $Q^*$；第二级短程配准速度场 **$B_{17}$** 接力 $Q^*$ 再执行 4 步局部精修：

```python
# 两级空间条件流的 4 步欧拉积分（reproduction/short_b/short_b_single.py）
position = prior
for step in range(steps):
    time = prior.new_full((len(prior),), step / steps)
    delta = (gain / steps) * model(position, time, prior, condition)
    if gain:
        position = position + delta
return position
```

3. **移动最小二乘（MLS）表面重分布**：流积分结束后，采用三轮局部移动最小二乘（Moving Least Squares）拟合切平面，将局部聚集过密的点沿拟合曲面轻微推开，在不偏离真实几何的前提下显著改善点分布均匀性与精确率-召回率平衡，最终输出原坐标系下的 16,384 个三维点。

# 损失函数与模型训练

## 基础 PCN 的粗细联合 Chamfer 损失

训练基础 PCN-A / B / C 时，采用非平方双向 Chamfer Distance（CD-L1）同时监督 1,024 点粗输出与 16,384 点精细输出：

$$\mathcal{L}_{\text{PCN}} = \mathrm{CD}_{L1}(Y_{\text{coarse}}, Y) + \alpha\,\mathrm{CD}_{L1}(Y_{\text{fine}}, Y)$$

其中对任意点集 $P, Q$，双向距离定义为

$$\mathrm{CD}_{L1}(P, Q) = \frac{1}{2}\left(\frac{1}{|P|}\sum_{p \in P}\min_{q \in Q}\|p - q\|_2 + \frac{1}{|Q|}\sum_{q \in Q}\min_{p \in P}\|q - p\|_2\right).$$

三组变体使用相同随机种子（17 / 29 / 43）在 28,960 件无重训练集上各训练 10 个 epoch（36,220 步），共享底层初始化以确保对照公平。

## 近区冻结非刚性配准与短程条件流联合目标

条件流匹配（Lipman 等，2023）的核心难点在于：起点点云 $Q^*$ 与完整真值 $Y$ 都是无序点集，缺乏天然的一一对应关系。若直接采用独立最近邻构造位移标签，相邻点易产生交叉跳跃，导致速度场剧烈振荡。

为此，**短程流 $B$** 在训练前先对 $Q^*$ 与完整真值 $Y$ 执行**平滑非刚性配准**，强制邻近表面点协同变形，同时加入**实测近区保护门控**——凡距实测输入最近距离 $d \le 0.012$ 的点目标位移严格冻结为零，在 $[0.012, \tau_{\text{end}}]$ 区间内按三次 Hermite 曲线平滑抬升权重，防止网络破坏已有实测表面：

```python
# 实测近区保护门控（reproduction/short_b/deformation.py）
distance, nearest = self.raw_tree.query(self.q)
self.raw_distance = distance
taper_u = np.clip((distance - FREEZE) / (TAPER_END - FREEZE), 0, 1)
self.gate = taper_u * taper_u * (3 - 2 * taper_u)
```

获得配准目标位移 $\Delta^*$ 后，训练期沿路径随机采样时刻 $t \sim \mathcal{U}(0, 1)$ 并叠加端点为零的布朗桥扰动 $4t(1-t)\xi$（$\xi \sim \mathcal{N}(0, \sigma_{\text{bridge}}^2 I)$，$\sigma_{\text{bridge}} = 6\times 10^{-4}$），对应瞬时目标速度为 $u_t = \Delta^* + 4(1 - 2t)\xi$：

```python
# 带布朗桥扰动的条件流速度监督
fraction = time[:, None, None]
position = start + fraction * target + 4 * fraction * (1 - fraction) * noise
target_vel = target + 4 * (1 - 2 * fraction) * noise
velocity = model(position, time, prior, condition)
cfm_by_object = ((velocity - target_vel) / LOCAL_SCALE).square().mean(dim=(1, 2))
```

完整训练目标联合四项物理约束：

$$\mathcal{L}_{\text{short}} = \mathcal{L}_{\text{CFM}} + \lambda_{\text{cd}}\,\mathrm{CD}_{L1}(\hat{Y}_1, Y) + \lambda_{F}\,(1 - \tilde{F}_{0.01}(\hat{Y}_1, Y)) + \lambda_{\text{sm}}\,\mathcal{L}_{\text{smooth}}(v)$$

其中 $\lambda_{\text{cd}} = 2.0$、$\lambda_{F} = 0.75$（可微温度 $T=0.0016$）、$\lambda_{\text{sm}} = 0.014$（约束局部邻域速度一致性）。短程修正从广视 $E_{10}$ 权重出发并将速度输出头零初始化（保证初始状态精确复现 $Q^*$），在 5,120 件训练物体上以 AdamW（余弦学习率 $8.5\times10^{-5}\to 8.5\times10^{-6}$、权重衰减 0.01、梯度裁剪 1.0、BF16 精度）训练 2 轮共 1,280 步。

## 训练损失变化分析

图 \ref{fig:training_curves} 并列展示了基础 PCN 与 B17 短程条件流的训练收敛过程。左图可见，三个 PCN 变体在 10 轮训练中精细层 CD-L1 均稳步下降，而带有距离高斯门控的 **PCN-C** 从第 5 轮起持续拉开与 PCN-A/B 的差距，末轮降至 11.06（对比 PCN-A 11.79、PCN-B 11.53）。中图直接印证了非刚性配准的数学优势：使用朴素逐点位移标签的**短程 A** 初始 CFM 速度回归损失高达 21.5（$\times 10^3$），需数百步才能降至 4.5 左右；而采用平滑非刚性配准的**短程 B** 从训练第一步起即处于低能量流形（约 4.0 并平稳收敛至 3.0 以下），速度场方差显著更低。右图给出了 B17 短程流在 1,280 步内的联合批次总损失及 7 步中位平滑曲线（因各批次物体类别与遮挡难度差异存在自然波动，中位曲线保持稳定收敛）。

\begin{figure}[htbp]
\centering
\includegraphics[width=0.96\textwidth]{figures/fig_training_curves.pdf}
\caption{基础 PCN 变体与 B17 短程条件流的训练损失收敛过程}
\label{fig:training_curves}
\end{figure}

# 指标计算与定量评测结果

## 评测指标实现与复算校验

依照任务规范，我们对每件测试物体在 16,384 点完整真值上严格计算 **CD-L1（× 1,000，越低越好）** 与 **F-score@0.01（阈值 $r = 0.01$ 严格不等式，百分比，越高越好）**，先按物体计算，再在 8 个类别内分别取均值，最后对 8 类等权宏平均（同时由独立复算脚本 \texttt{verify\_course\_scores.py} 在 1,200 官方与 1,189 严格两套口径上以 $10^{-9}$ 容差逐件校验通过）：

```python
# 精确双向 CD-L1 与严格 F-score@0.01 计算（pcn_frontier/evaluate.py）
pred_to_gt = cKDTree(complete).query(prediction, k=1)[0]
gt_to_pred = cKDTree(prediction).query(complete, k=1)[0]
precision = float((pred_to_gt < 0.01).mean())
recall = float((gt_to_pred < 0.01).mean())
denom = precision + recall
f_score = 200.0 * precision * recall / denom if denom > 0.0 else 0.0
cd_l1_x1000 = 500.0 * (float(pred_to_gt.mean()) + float(gt_to_pred.mean()))
```

## 全阶段定量性能对比

表 \ref{tab:pcn_progression} 汇总了从基础 PCN 复现到最终单模型 B17 的完整定量评测结果（所有官方测试成绩均基于相同 1,200 件测试集与原坐标系；同时标明仅在 1,189 严格子集测得的有界流早期消融）。

\begin{table}[htbp]
\centering
\caption{PCN 测试集全阶段模型定量性能对比}
\label{tab:pcn_progression}
\footnotesize
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.14}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lllrr}
\toprule
模型 / 实验阶段 & 训练与结构说明 & 测试范围 & CD-L1 $\times 10^3\downarrow$ & F@0.01 (\%)$\uparrow$ \\
\midrule
PCN-A（3 种子均值） & 标准 PCN 编码-折叠基线（10 轮） & Official 1,200 & 11.4009 & 60.24 \\
PCN-B（3 种子均值） & 注入 8 近邻局部特征（无门控） & Official 1,200 & 11.2388 & 60.40 \\
PCN-C（3 种子均值） & \textbf{距离自适应高斯局部门控}（$\sigma{=}0.05$） & Official 1,200 & 11.0053 & 61.58 \\
PCN（qinglew 官方权重） & 经典 PCN 充分收敛基线 & Official 1,200 & 10.4930 & 65.68 \\
\midrule
Flow + Folding（96eb5dc） & 噪声起点 20 步 Heun 流（5,120 件） & Official 1,200 & 24.5846 & 30.66 \\
Flow + Folding（51b5bfb） & PoinTr 风格条件编码 + 流（28,960 件） & Official 1,200 & 16.4991 & 42.47 \\
冻结 PCN + 均匀噪声流 & 8 步无界流（对照） & Strict 1,189 & 19.5745 & 34.86 \\
冻结 PCN + 一步回归 & 直接位移回归（1 NFE） & Strict 1,189 & 16.1016 & 44.11 \\
冻结 PCN + 纯速度有界流 & 4 步有界流（去除终点损失） & Strict 1,189 & 10.0690 & 67.82 \\
\textbf{冻结 PCN + 完整有界流} & \textbf{4 步有界条件流 + 终点监督} & Strict 1,189 & \textbf{8.9318} & \textbf{72.41} \\
\midrule
CRA-PCN（公开权重） & 跨分辨率 Transformer 基线 & Official 1,200 & 6.41 & 84.22 \\
SymmCompletion（公开权重） & 对称先验引导基线 & Official 1,200 & 6.29 & 85.26 \\
Simba（公开权重） & 变换扩散补全基线 & Official 1,200 & 6.34 & 85.31 \\
Hyper-PCN（公开权重） & 超图高阶关联基线 & Official 1,200 & 6.21 & 85.75 \\
\midrule
清洁自训轨（Prior $\to$ Flow） & 28,960 无重从零自训两源空间场（s17） & Official 1,200 & 6.2987 $\to$ \textbf{6.1973} & 85.35 $\to$ \textbf{85.94} \\
公开轨初始起点 $Q$ + MLS & 几何选择器合成起点（零速度对照） & Official 1,200 & 6.1541 & 86.15 \\
一级广视流 $E_{10}$ + MLS & 第一级 4 步条件流输出 $Q^*$ & Official 1,200 & 6.0314 & 87.02 \\
两级流短程 A + MLS & $E_{10}$ + 逐点位移短程流 A & Official 1,200 & 6.0210 & 87.20 \\
\textbf{最终单模型 B17（$E_{10}$+短程 B+MLS）} & \textbf{非刚性配准监督短程流 B} & Official 1,200 & \textbf{6.0171} & \textbf{87.20} \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}

从表 \ref{tab:pcn_progression} 与图 \ref{fig:pcn_prog_cat} 左栏可以清晰看到整条技术路线的递进增益：在经典 PCN 上引入距离门控使三类指标全种子稳定提升；在冻结 PCN 起点上叠加 4 步有界条件流，无需改动主干即让 CD-L1 骤降 1.55、F@0.01 跃升 6.67 个百分点；在完全从零自训的清洁双主干轨道上，条件流同样将成绩从 6.2987 / 85.35% 推进至 6.1973 / 85.94%；最终多源两级条件流 **B17** 在官方 1,200 测试集上达到 **6.0171 / 87.20%**（严格 1,189 口径为 **6.0046 / 87.28%**），同时远区召回率（$d_{\text{obs}} > 0.03$）达到 78.80%。

## 八类别细分成绩分析

表 \ref{tab:b17_categories} 与图 \ref{fig:pcn_prog_cat} 右栏给出 B17 在八个 ShapeNet 类别上的细分表现。规则对称且局部结构紧凑的**飞机**（CD 3.34、F 97.04%）、**桌子**（5.39、92.47%）与**灯具**（4.65、92.36%）恢复精度最高；而内部空腔复杂、大面积遮挡后背板/坐垫形态多样的**柜体**（8.27、78.18%）与**沙发**（7.87、79.49%）误差最大，远区召回率分别仅为 66.93% 与 69.36%，成为全库主要瓶颈。

\begin{table}[htbp]
\centering
\caption{最终单模型 B17 在 PCN 官方测试集八个类别上的细分成绩}
\label{tab:b17_categories}
\small
\setlength{\tabcolsep}{7pt}
\renewcommand{\arraystretch}{1.14}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrrr}
\toprule
物体类别 & 测试数 & CD-L1 $\times 10^3\downarrow$ & F@0.01 (\%)$\uparrow$ & 输入保真 CD$\downarrow$ & 远区召回 Far-R (\%)$\uparrow$ \\
\midrule
飞机（Airplane） & 150 & 3.3418 & 97.04 & 1.7186 & 94.73 \\
灯具（Lamp） & 150 & 4.6500 & 92.36 & 2.0708 & 81.69 \\
船只（Watercraft） & 150 & 5.2795 & 88.98 & 1.8220 & 81.62 \\
桌子（Table） & 150 & 5.3931 & 92.47 & 2.5683 & 86.86 \\
椅子（Chair） & 150 & 6.2427 & 87.03 & 2.3137 & 75.68 \\
汽车（Car） & 150 & 7.0850 & 82.05 & 5.9917 & 73.54 \\
沙发（Sofa） & 150 & 7.8707 & 79.49 & 2.3781 & 69.36 \\
柜体（Cabinet） & 150 & 8.2740 & 78.18 & 3.5274 & 66.93 \\
\midrule
\textbf{八类宏平均（B17）} & \textbf{1,200} & \textbf{6.0171} & \textbf{87.20} & \textbf{2.7988} & \textbf{78.80} \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.96\textwidth]{figures/fig_pcn_progression_categories.pdf}
\caption{全阶段模型在 PCN 测试集上的性能演进与 B17 八类别测试成绩分布}
\label{fig:pcn_prog_cat}
\end{figure}

# 结果可视化与典型成败案例分析

为了超越汇总均值直观检验几何恢复质量，我们从归档预测中选取三个代表性案例——测试集沙发（双指标改善组）、测试集汽车（F 升 CD 略升权衡组）以及验证集灯具（典型失败案例），在统一相机视角与规范尺度下对比残缺输入、B17 补全与完整真值（图 \ref{fig:completion_cases}），并用醒目的橙红色标出与最近预测点距离 $\ge 0.01$ 的未命中真值点。

\begin{figure}[htbp]
\centering
\includegraphics[width=0.90\textwidth]{figures/completion-cases.png}
\caption{沙发、汽车与灯具的残缺扫描、B17 补全结果与完整真值未命中区域对照}
\label{fig:completion_cases}
\end{figure}

- **典型成功与恢复案例（测试集沙发，图 \ref{fig:completion_cases} 上行）**：单视角扫描仅捕获沙发一侧平面，大面积靠背与对侧扶手完全不可见。B17 不仅完整重建出另一侧对称结构与底座轮廓，而且短程修正进一步将 F@0.01 从 66.64% 提升至 **68.20%**、远区召回从 46.75% 提升至 **49.36%**，双向 CD-L1 同步下降（9.656 → 9.630）。图 \ref{fig:flow_coverage} 上行显示，短程流在沙发缺失侧面带来了 **932 个新增命中点**（净增 +317 点）。
- **指标张力案例（测试集汽车，图 \ref{fig:completion_cases} 中行）**：输入稀疏覆盖车身局部，B17 准确重建出车轮、引擎盖与整体厢体（F@0.01 达 **80.57%**）。如图 \ref{fig:flow_coverage} 下行所示，开启短程修正后命中点净增 +97（新增 442、失去 345），F@0.01 与远区召回同步上升（80.33% → 80.57%，67.99% → 69.15%），但局部车身表面偏移令全局平均 CD-L1 略升 0.020（7.364 → 7.384）。这说明 F-score 聚焦于阈值 0.01 内的局部表面命中，而 CD-L1 对远离真值的尾部离群点更敏感，两项指标在个体层面天然存在局部权衡。
- **典型失败案例（验证集灯具，图 \ref{fig:completion_cases} 下行）**：残缺扫描仅观测到纤细灯杆与灯罩边缘一角。B17 忠实保住了灯杆与底座，但在大面积被遮挡的灯罩区域出现系统性几何偏移，导致灯罩表面出现成片未命中区域（F@0.01 仅 **51.50%**，远区召回低至 **19.76%**）。这暴露出一个深层现象：当关键功能部件被严重遮挡时，仅靠单视角点云先验无法唯一确定隐藏曲面的尺寸与形态——这一观察也直接催生了下篇的拓展机制研究。

\begin{figure}[htbp]
\centering
\includegraphics[width=0.90\textwidth]{figures/flow-coverage.png}
\caption{沙发与汽车在关闭和开启短程修正前后的真值表面命中变化可视化}
\label{fig:flow_coverage}
\end{figure}

# 模型新颖性与系统消融结论

回顾课程任务本身，我们的创新思考集中体现在以下三个经受严格对照验证的设计上：

1. **可见区与远区解耦的距离高斯局部门控（PCN-C）**：不同于无差别拼接局部特征的常规改进，我们显式利用锚点到有效实测点的距离衰减权重，解决了遮挡远区局部特征误导问题。三个随机种子均一致优于无门控 PCN-B（严格测试均值 $\Delta\mathrm{CD} = -0.2301$，$\Delta F = +1.179$ pp）。
2. **有界条件流范式与近区保护非刚性配准监督（B17）**：通过在严格锁定相同起点 $Q^*$ 与相同三轮 MLS 后处理的条件下单独切换短程流 B，我们对 1,200 件官方测试集做了严格配对 Bootstrap 检验（图 \ref{fig:short_flow_ablation}）。结果显示，短程流 B 在**全部 8 个类别上均实现 CD 下降与 F 提升**，宏平均改善为 **$\Delta\mathrm{CD} = -0.01425$**（95% CI $[-0.0188, -0.0095]$）与 **$\Delta F = +0.184$ pp**（95% CI $[+0.163, +0.205]$）；逐件统计中，**682 件（56.8%）双指标同步改善**，另有 317 件（26.4%）改善其中一项，显著优于朴素逐点位移监督（短程 A）与关流零速度基线。此外，验证集上将三颗独立种子（17/29/43）模型按对应点做坐标均值融合可进一步达到 6.0812 / 86.97%。
3. **诚实的负面假设排查与边界认识**：在开发验证阶段，我们同样系统测试了诸多直觉诱人却缺乏稳定收益的设想——包括一步直接回归 vs. 多步条件流在等前向次数下的权衡（一步直接回归 CD 略低，多步条件流在 F 与远区召回更优）、DINOv2 图像特征注入（预训练臂 6.1682 与随机特征臂 6.1679 无显著差异）、真实第二视角训练监督、正负配对反义噪声与零噪声起点（四步零噪声已接近八次求值的反义配对均值），以及点数量配额重分配等。正是这些细致的对照让我们意识到：**当单模型在 PCN 排行榜上已经卷到小数点后两位（6.03 → 6.017）时，继续堆砌网络技巧的边际收益正在迅速见顶；真正制约领域前进的，是传统评测协议与问题定义本身的根本缺陷。**

\begin{figure}[htbp]
\centering
\includegraphics[width=0.96\textwidth]{figures/fig_short_flow_ablation.pdf}
\caption{短程流 B 相对共同起点在八个类别上的配对增益置信区间与逐件改善分布}
\label{fig:short_flow_ablation}
\end{figure}

\FloatBarrier
\clearpage

\noindent\rule{\linewidth}{0.8pt}
\begin{center}
\vspace{-0.2em}
{\Large\bfseries 下篇：拓展研究——三维点云补全中的观测信息、结构歧义与评价机制}
\vspace{-0.2em}
\end{center}
\noindent\rule{\linewidth}{0.8pt}
\addcontentsline{toc}{section}{\textbf{下篇：拓展研究——三维点云补全中的观测信息、结构歧义与评价机制}}

\vspace{0.6em}
上篇中“验证集灯罩严重漏覆盖”与“排行榜差距缩小至亚百分点级别”两个现象，促使我们退后一步提出三个更根本的科学问题：

1. **输入点数能否真实反映补全难度？** 传统基准常将残缺点云固定在 $N=2048$，但点落在哪里比有多少点更关键。
2. **全局几何距离能否反映关键结构的恢复情况？** 当一个重要部件仅占很小面积时，全局 F-score 会掩盖结构性错误，而多解歧义是否会使微弱的排行榜领先发生翻转？
3. **多模态生成模型输出的样本差异，是否真的代表恢复了不同的合法结构？** 现有广泛使用的 Pair-TMD 多样性指标是否会被无效噪声或物理违规点所蒙蔽？

围绕这三个问题，我们将点云补全重新表述为带物理观测约束的逆问题，构建了统一理论形式化与精确连续几何验证器，开展了系统的实证诊断与双向干预实验，并进一步打造了标准化新基准 **ObsComp-3D v1.0**。

# 重新审视点云补全：前向观测算子与可辨识性框架

## 点数不等于观测信息，观测不仅告诉我们哪里有物体

将点云补全写为三阶段逆问题链路：

$$w \in \mathcal{W} \xrightarrow[\text{1. 观测}]{\Phi_\pi} (X, \mathcal{O}) \xrightarrow[\text{2. 逆推断}]{\hat{f}_\theta} \{\hat{Y}_k\}_{k=1}^K \xrightarrow[\text{3. 评测}]{M(\cdot;\, Y, \mathcal{O}, \mathcal{W})} \text{Score}.$$

其中世界状态 $w \in \mathcal{W}$ 具有完整表面 $Y(w)$ 与结构属性标签 $h(w)$；**前向观测算子 $\Phi_\pi$** 在采集协议 $\pi$ 下产生残缺点云 $X$ 以及可选的标定首发深度射线集合 $\mathcal{O} = \{(u_i, z_i)\}_{i=1}^N$。

\begin{figure}[htbp]
\centering
\includegraphics[width=0.94\textwidth]{figures/fig1_teaser.pdf}
\caption{观测几何决定结构唯一性、面积稀释效应与预训练模型多模态零覆盖}
\label{fig:teaser}
\end{figure}

即使两个输入拥有完全相同的点数 $N=2048$，若一份密集覆盖正面、另一份稀疏分布于全表面，前者的推断难度远高于后者（图 \ref{fig:teaser} 左）。因此，我们引入基于实测距离 $d_{\text{obs}}(y) = d(y, X)$ 的两个几何量描述**已观测表面支持度（Observed Surface Support）**：

- **表面覆盖率（$\mathrm{Cov}_{0.02}$）**：完整表面上距离输入小于 0.02 的点所占比例；
- **最大空洞比例（$L_{\max}$）**：未覆盖区域 $U_{0.02}$ 在目标 8 近邻图中的最大连通分量占比，用于区分集中大块缺失与分散稀疏缺失；
- **远区召回率（Far Recall）**：专门统计完整表面上远离实测输入区域（$D_{0.03} = \{y \in Y : d_{\text{obs}}(y) > 0.03\}$）的恢复率，剥离对可见点的“近邻复制”，直击未知几何推断能力。

更重要的是，深度相机不仅告诉我们“哪里有物体”，还提供了**自由空间约束**：若一条标定射线在正向前向深度 $z_i$ 处首次击中不透明表面，那么在测量容差 $\varepsilon$ 之外，比 $z_i - \varepsilon$ 更靠近相机的空间必然为空。任何落入已知自由空间的生成点都构成**自由空间违规（Free-Space Violation，FSV）**。

## 相容解纤维与四类结构可辨识状态

结合候选物体族 $\mathcal{W}$、标定射线 $\mathcal{O}$ 与图像瓦片划分 $\mathcal{U}$，记 $B(w) \subseteq \mathcal{U}$ 为候选世界 $w$ 与观测深度发生冲突（漏击中或偏差超 $\varepsilon$）的瓦片集合。在允许最多 $k$ 个坏瓦片的鲁棒预算下，定义**相容解纤维（Admissible Fiber）**：

$$\mathcal{F}_{\varepsilon,k}(T) = \bigl\{ w \in \mathcal{W} : |B(w) \cap T| \le k \bigr\}, \qquad \mathcal{A}(T) = h(\mathcal{F}_{\varepsilon,k}(T)).$$

根据合法结构属性集合 $\mathcal{A}(\mathcal{U})$ 的基数，每份观测天然落入四类明确的可辨识状态（图 \ref{fig:framework} 与表 \ref{tab:identifiability_states}）：

\begin{figure}[htbp]
\centering
\includegraphics[width=0.94\textwidth]{figures/fig2_framework.pdf}
\caption{统一前向观测算子、已观测支持度、相容解纤维与双向干预框架}
\label{fig:framework}
\end{figure}

\begin{table}[htbp]
\centering
\caption{基于相容解纤维基数的四类结构可辨识状态与对应评测指标}
\label{tab:identifiability_states}
\small
\setlength{\tabcolsep}{6pt}
\renewcommand{\arraystretch}{1.16}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{llll}
\toprule
可辨识状态 & 判定条件 & 核心评测指标 & 物理含义 \\
\midrule
\textbf{唯一（Unique）} & $|\mathcal{A}(\mathcal{U})| = 1$ & 属性准确率、Far-R、CD/F、FSV & 观测唯一确定隐藏结构属性 $h(w)$ \\
\textbf{歧义（Ambiguous）} & $|\mathcal{A}(\mathcal{U})| \ge 2$ & 观测门槛通过率、FSV、\textbf{VSC@K} & 多种合法结构与当前扫描完全相容 \\
\textbf{空集（Empty）} & $|\mathcal{A}(\mathcal{U})| = 0$ & 空集判定率 & 噪声越界或真实物体超出候选族 $\mathcal{W}$ \\
\textbf{未评估（Unassessed）} & 缺失 $\mathcal{O}$、$\mathcal{W}$ 或 $h$ & 报告未标定比例 & 缺乏标定与先验，无法判定可辨识性 \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}

## 面向连续可动部件的精确连续几何验证器

对于抽屉、门板、可平移底座等具有连续自由度的物体，仅靠有限离散网格采样容易漏掉网格点之间的合法竞争结构，从而误判为“唯一”。我们将刚性宿主网格与仿射缩放平移运动 $v_j(q) = s(q) v_j^0 + b(q)$ 下的候选部件结合，通过对透视射线做线性错切并将重心坐标按 $s(q)$ 缩放，把“深度命中 $[z_i-\varepsilon, z_i+\varepsilon]$”与“强制无提前遮挡（$z < z_i - \varepsilon$ 处无不透明表面）”两个物理条件精确编译为关于连续参数 $q$ 的有理线性约束：正交投影下通过精确区间划分求解，透视投影下交由 SMT 求解器精确判定。在此基础上，我们通过整数多覆盖求解证明唯一性所需的**最小决定瓦片证书** $|T^*|$，并导出保守的**充分排除安全半径 $R \ge 0$**（保证竞争表面在 $R$ 扰动管内仍被排除）。

# 现有评价体系的三大实证失真

## 观测几何与跨协议特化

我们在 PCN 1,200 件官方测试物体上对六种代表性模型进行了观测几何剖解（表 \ref{tab:obs_geometry} 与图 \ref{fig:obs_protocol} 左）。数据显示，**输入点数与全局 F@0.01 的线性相关性几乎为零（$|r| < 0.024$）**，在部分类别内甚至正负翻转；而表面覆盖率 $\mathrm{Cov}_{0.02}$ 与最大空洞 $L_{\max}$ 与全局精度强相关（现代网络 $r(\mathrm{Cov}) \approx 0.69\text{--}0.75$），并在全部 48 个“模型 × 类别”分层中保持一致的远区召回正相关。即便在点数精确匹配的分组块内，高覆盖扫描仍比低覆盖扫描高出 **8–14 个百分点**，且现代网络超过 **83%** 的遗漏目标点集中在远离输入的未知表面。

\begin{table}[htbp]
\centering
\caption{PCN 官方 1,200 测试集上六类代表性模型的观测几何剖解}
\label{tab:obs_geometry}
\footnotesize
\setlength{\tabcolsep}{3.4pt}
\renewcommand{\arraystretch}{1.16}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrrrrrrrr}
\toprule
模型 & CD$\downarrow$ & F@0.01$\uparrow$ & Near-R & Far-R & Far-Miss & $r$(点数) & $r(\mathrm{Cov})$ & $r_{\text{far}}(\mathrm{Cov})$ & $r(L_{\max})$ & $\Delta F_{\text{cov}}$ (95\% CI) \\
\midrule
PCN & 11.02 & 63.85 & 75.89 & 64.30 & 63.1\% & $-0.008$ & $+0.324$ & $+0.404$ & $-0.274$ & $+8.17$ [6.42, 9.89] \\
PDR (2K) & 11.86 & 51.86 & 51.47 & 30.85 & 62.7\% & $+0.023$ & $+0.749$ & $+0.518$ & $-0.705$ & $+14.04$ [12.75, 15.30] \\
CRA-PCN & 6.41 & 84.22 & 93.22 & 72.53 & 84.6\% & $+0.012$ & $+0.722$ & $+0.528$ & $-0.689$ & $+9.49$ [8.53, 10.44] \\
SymmComp. & 6.29 & 85.26 & 93.58 & 74.27 & 84.7\% & $+0.009$ & $+0.708$ & $+0.523$ & $-0.675$ & $+8.89$ [7.92, 9.81] \\
Simba & 6.34 & 85.31 & 93.23 & 74.46 & 83.4\% & $+0.015$ & $+0.689$ & $+0.482$ & $-0.656$ & $+8.49$ [7.56, 9.40] \\
Hyper-PCN & \textbf{6.21} & \textbf{85.75} & \textbf{93.84} & \textbf{75.22} & 84.8\% & $+0.010$ & $+0.707$ & $+0.511$ & $-0.675$ & $+8.97$ [8.04, 9.90] \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}

进一步，我们在完全相同的 1,200 件测试 CAD 上切换观测算子（表 \ref{tab:cross_protocol} 与图 \ref{fig:obs_protocol} 中），无需改变任何几何实体，仅将单视角深度改为均匀采样即令现代网络得分暴涨约 9 pp，而加重裁剪比例则引起高达 15–23 pp 的剧烈波动。更为关键的是，我们在严格匹配点数下对 **PCN（$4\times4$ 矩阵）与 CRA-PCN（$2\times2$ 矩阵）开展三种子从零训练交叉迁移**（表 \ref{tab:scratch_transfer} 与图 \ref{fig:obs_protocol} 右）：互换深度扫描与 50% 裁剪训练协议后，两类架构均出现高度对称的跨协议反转，交叉交互幅值分别达 **37.1 ± 1.3 pp（PCN）** 与 **27.4 ± 4.0 pp（CRA-PCN）**，且混合协议训练能够同时追踪各单项专家。这有力证明：现有网络不仅学习物体三维先验，更深度特化于训练数据的采集协议。

\begin{table}[htbp]
\centering
\caption{相同 1,200 件测试 CAD 切换观测算子后的跨协议成绩变化（F@0.01，括号内为 CD-L1 $\times 10^3$）}
\label{tab:cross_protocol}
\footnotesize
\setlength{\tabcolsep}{4.8pt}
\renewcommand{\arraystretch}{1.15}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrrrr}
\toprule
模型（相同测试 CAD） & Depth & Crop-25 & Crop-50 & Crop-75 & Uniform & MVP（146 椅子） \\
\midrule
PCN & 63.85 (11.02) & 66.64 (10.21) & 57.79 (12.83) & 43.49 (19.29) & 69.63 (9.54) & 59.49 (11.89) \\
CRA-PCN & 84.22 (6.41) & 92.72 (5.05) & 87.89 (6.18) & 78.03 (8.64) & 93.81 (4.74) & 83.48 (6.82) \\
SymmCompletion & 85.26 (6.29) & 93.32 (5.00) & 88.44 (6.10) & 78.35 (8.78) & 94.62 (4.65) & 84.71 (6.64) \\
Simba & 85.30 (6.34) & 92.98 (5.06) & 88.44 (6.18) & 79.01 (8.97) & 94.18 (4.72) & 84.27 (6.83) \\
Hyper-PCN & 85.70 (6.21) & 93.47 (4.95) & 89.37 (6.00) & 81.02 (8.02) & 94.49 (4.66) & 85.20 (6.55) \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}

\begin{table}[htbp]
\centering
\caption{等点数条件下 PCN 与 CRA-PCN 从零训练的跨协议迁移矩阵（3 种子均值 $\pm$ SD，F@0.01）}
\label{tab:scratch_transfer}
\small
\setlength{\tabcolsep}{7pt}
\renewcommand{\arraystretch}{1.14}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrr}
\toprule
从零训练协议 & Depth 测试 & Crop-50 测试 & Uniform 测试 & MVP 测试 \\
\midrule
PCN Train-Depth & \textbf{51.97 $\pm$ 0.10} & 45.24 $\pm$ 1.15 & 56.18 $\pm$ 0.30 & \textbf{42.00 $\pm$ 0.42} \\
PCN Train-Crop50 & 29.85 $\pm$ 1.16 & \textbf{60.20 $\pm$ 0.71} & 36.95 $\pm$ 2.05 & 25.38 $\pm$ 1.73 \\
PCN Train-Uniform & 37.73 $\pm$ 0.57 & 25.50 $\pm$ 1.45 & \textbf{61.50 $\pm$ 0.26} & 37.15 $\pm$ 0.25 \\
PCN Train-Mixed & 50.91 $\pm$ 0.33 & 57.88 $\pm$ 0.33 & 57.79 $\pm$ 0.84 & 41.77 $\pm$ 0.26 \\
\midrule
CRA-PCN Train-Depth & \textbf{77.57 $\pm$ 0.32} & 81.53 $\pm$ 0.61 & --- & --- \\
CRA-PCN Train-Crop50 & 55.45 $\pm$ 0.09 & \textbf{86.78 $\pm$ 4.15} & --- & --- \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.95\textwidth]{figures/fig3_observation_protocol.pdf}
\caption{PCN 观测几何近远区召回、同物体跨协议曲线与从零训练对称迁移热力图}
\label{fig:obs_protocol}
\end{figure}

## 面积稀释上界与排行榜参考答案敏感性

设完整真值由公共主体 $C$ 与独占关键部件 $E_1$（占比 $p_1 = |E_1|/|Y_1|$）组成。可以严格证明，即使模型对 $E_1$ 的召回率仅为 $q$，全局 F-score 依然满足**面积稀释包络（Area-Dilution Envelope）**：

$$F_1(\hat{Y}, Y_1) \le \frac{2(1 - p_1 + p_1 q)}{2 - p_1 + p_1 q} \xrightarrow{q=0} \frac{2(1 - p_1)}{2 - p_1}.$$

在 $p_1$ 较小时，全局分数仅以遗漏面积一半的斜率下降——完全漏掉占比 10% 的关键部件仍可获得高达 94.7% 的全局 F-score。我们在 351 件 ShapeNetPart 对齐 CAD 上构造 1,080 次带缓冲区零召回部件删除实验（图 \ref{fig:blindness_rankings} 左）：全部 1,080 个样本严格落于理论包络之下（28 个紧贴上界，平均差距仅 0.52 pp），却有 **44.6%** 超过 85% 全局 F、**32.5%** 超过 90% 全局 F；在 PartNeXt 无缓冲椅子扶手编辑案例中，删去占网格面积 6.91% 的全部扶手（局部召回仅 1.86%），全局 F@0.01 仍高达 **96.50%**。此外，在 352 件对齐 CAD 上将全部 16K 模型统一稀疏化至 2K 点的密度对照证实，各现代模型间相对位次稳健（Hyper-PCN 73.18%、Simba 72.77%、SymmCompletion 72.68%、CRA-PCN 72.13%，均显著高于原生 2K PDR 的 67.79% 与 PCN 的 53.30%）。

当两个完整真值产生相同局部观测时，参考答案选择的不确定性还会直接波及排行榜。针对 111 对共享完全一致可见扫描的 PartNeXt 双生形状（5 组参考采样种子），我们计算了两两模型在全部合法共享真值分配下的**严格有限队列排名区间 $[\Delta_{\min}, \Delta_{\max}]$**（表 \ref{tab:rank_intervals} 与图 \ref{fig:blindness_rankings} 右）：切换合法目标令现代模型的单件分数平均绝对变化约 **7.39 pp**；在全部 15 组模型比较中，14 组跨代或大差距对的排名保持不变，但原本差距微弱的 **CRA-PCN 与 SymmCompletion 分差区间跨越零点（$[-0.67, +0.33]$ pp，13 对样本翻转）**。这表明：面对亚百分点级别的榜单领先，不审计隐藏结构歧义就无法确认胜负是否可靠。

\begin{table}[htbp]
\centering
\caption{111 对 PartNeXt 双生形状上的现代模型两两严格排名区间认证}
\label{tab:rank_intervals}
\small
\setlength{\tabcolsep}{7pt}
\renewcommand{\arraystretch}{1.14}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrl}
\toprule
现代模型两两比较（前者减后者） & 严格分差区间 $[\Delta_{\min}, \Delta_{\max}]$ (pp) & 稳定翻转数 (/111) & 排名认证结论 \\
\midrule
\textbf{CRA-PCN vs. SymmCompletion} & \textbf{$[-0.67,\; +0.33]$} & \textbf{13} & \textbf{可逆（跨零）} \\
CRA-PCN vs. Hyper-PCN & $[-2.07,\; -0.93]$ & 10 & 稳定不变 \\
CRA-PCN vs. Simba & $[+0.87,\; +2.21]$ & 13 & 稳定不变 \\
SymmCompletion vs. Hyper-PCN & $[-1.82,\; -0.85]$ & 11 & 稳定不变 \\
SymmCompletion vs. Simba & $[+1.07,\; +2.35]$ & 17 & 稳定不变 \\
Hyper-PCN vs. Simba & $[+2.45,\; +3.64]$ & 5 & 稳定不变 \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.92\textwidth]{figures/fig4_blindness_rankings.pdf}
\caption{ShapeNetPart 部件删除面积稀释包络与 PartNeXt 双生形状严格排名区间}
\label{fig:blindness_rankings}
\end{figure}

## 未校验多样性与预训练模型多模态覆盖缺失

多模态补全领域普遍以 $K$ 次生成点云间的成对平均 Chamfer 距离（Pair-TMD）度量多样性。但理论与实证共同表明，未校验的 Pair-TMD 混杂了四种性质截然不同的来源：（1）同一表面有限点数采样的 $\Theta(N_{\text{out}}^{-1})$ 随机离散；（2）违反射线与自由空间的域外胡乱发散；（3）同一结构类别下的几何微调；（4）真正跨结构的有效多模态覆盖。

为此，我们提出两阶段校验指标 **Verified Structural Coverage（VSC@8）**：每个生成结果必须先通过可见表面召回、精确率与体素自由空间违规（Vox-FSV）的物理门槛，再在整体、可见区、隐藏区及对所有竞争结构的成对判别区上唯一匹配某个合法参考结构 $h(w) \in \mathcal{A}(\mathcal{U})$，方可计入去重后的模式覆盖率（对 $M_i = 1$ 的唯一对照扫描，VSC@8 衡量存在性成功，并配对统计产生虚假替代结构的误报率）。

表 \ref{tab:vsc_audit} 与图 \ref{fig:masking_collapse} 右栏展示了确定性网络、扩散模型与全部六个官方 MPC 多模态检查点在 Hard PCN（73 件）、受控歧义集（Controlled，64 歧义 + 64 唯一对照）与 PartNeXt 歧义集（51 件）上的审计结果。

\begin{table}[htbp]
\centering
\caption{跨基准未校验 Pair-TMD 与物理校验多模态覆盖（VSC@8）审计}
\label{tab:vsc_audit}
\footnotesize
\setlength{\tabcolsep}{3.6pt}
\renewcommand{\arraystretch}{1.16}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{llrrrrrr}
\toprule
类型 & 方法 & Hard PCN F & TMD & Ctrl Raw/Pass & Ctrl VSC@8 & PNx Raw/FSV & PNx VSC@8 \\
\midrule
确定性 & CRA / Symm / Hyper & 56.8--59.0 & 0.000 & 1.56 / 8 & 0.00\% & 98.5--100 / 2.3--10.8 & 0.00\% \\
扩散 & Simba (DDIM) & 57.66 / 58.88 & 0.097 & 1.56 / 8 & 0.00\% & 100.0 / 1.86 & 0.00\% \\
扩散 & PDR (2K DDPM) & 21.67 / 23.53 & 0.659 & 44.06 / 490 & 0.00\% & 98.63 / 4.77 & 0.00\% \\
多模态 & MPC (3D-EPN / PartNet) & 5.04--5.48 & 2.89--5.45 & 5.3--7.8 / 0 & 0.00\% & 5.4--12.0 / 1.98--1.99 & 0.00\% \\
对照 & \textbf{Oracle 尺度对齐（四 16K）} & --- & --- & \textbf{99.9--100 / 512} & \textbf{0.00\%} & --- & --- \\
检索 & 匹配训练集检索 & 22.96 / 36.40 & 6.007 & 67.94 / 210 & \textbf{13.67\%} & 98.30 / $<$0.01 & \textbf{1.96\%} \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}

结果触目惊心：仅将单个 16K 真实点云随机拆分为 8 份 2K 子集，其 Pair-TMD（0.600）便已达到 2K PDR（0.659）的 **91%**；而六个官方 MPC 检查点虽然刷出高达 2.885–5.446 的 Pair-TMD，在两套歧义基准上的默认门槛 VSC@8 却全线归零。即便向四款 16K 预训练模型直接提供真实参考锚点的中心与对角线尺度（**Oracle-Scale 坐标对齐**），令全部 2,048 次预测实现 100% 观测门槛通过与 0.00% FSV，歧义扫描上的 VSC@8 仍全为 **0.00%**（仅在夹具对齐下 Hyper-PCN 偶发 1/512 = 0.20% 边缘命中；原生 PDR 则在唯一对照集上命中 43.75%，在全部歧义扫描上为 0%）。图 \ref{fig:qual_diag} 的真实归档三维案例直观展示了上述三类典型失效：光杆灯具在 96.4% 全局 F 下凭空补出近七成被射线排除的灯罩（上行）；Hyper-PCN 在 PartNeXt 双生扫描上把 36.07% 的点直接穿透投射到实测桌面之前的自由空间（中行）；原生 Simba 在跨类桌面扫描上整体下漂 0.088 导致观测完全脱节（下行）。

\begin{figure}[htbp]
\centering
\includegraphics[width=0.94\textwidth]{figures/fig5_masking_collapse.pdf}
\caption{等面积遮挡选择确定率提升与未校验 Pair-TMD 多样性审计}
\label{fig:masking_collapse}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.92\textwidth]{figures/figS1_qualitative.pdf}
\caption{三类真实归档三维诊断案例：灯罩幻觉、自由空间穿透违规与桌面平面漂移}
\label{fig:qual_diag}
\end{figure}

# 面向观测与推断的双向改进探索

顺着前向算子方程，我们分别在**观测采集端（$\pi$）**与**逆推断及解码端（$\hat{f}_\theta$）**开展了系统干预实验。

## 观测端：等面积遮挡选择与真实 RGB-D 传感器边界

在固定前景遮挡面积且不可见竞争物体的前提下，依据训练集冲突瓦片模板优先保留高区分度区域，可在 444 个合成 PartNeXt 双向条件下将结构确定率由随机遮挡的 **63.7%** 提升至 **80.0%**（+16.2 pp，图 \ref{fig:masking_collapse} 左），其中灯罩（+37.5 pp）、椅子底座（+20.8 pp）与桌子底座（+19.6 pp）增益最大。在 160 个精确连续正交验证案例中，模板选择认证 **157/160（98.1%）** 唯一且全部通过 $1/64$ 表面扰动管检验（中位求解 0.295 s）；精确透视 SMT 验证（中位耗时 0.0188 s）进一步证明，若省略提前遮挡检查，将有 14/79（近两成）唯一扫描被误判为歧义。

然而，向真实物理 RGB-D 传感器迁移的对照实验给出了重要警示（表 \ref{tab:real_rgbd}）：在 T-LESS 工业零件数据集上，分歧遮挡策略在位姿拟合 Fit A 下增加 103 次正确唯一判定（448 → 551），在独立重拟合 Fit B 下却反转为下降 28 次（488 → 460），在离散 26 位姿库上则完全打平（586 vs. 586）；在 RBO 关节物体数据集上，提升错误候选排除率的同时伴随着真实候选保留数下降与空集数上升，5 个物体的均值净增益仅为 +1.33 pp（95% CI $[-1.52, +4.75]$ 跨越零点）。因此，**合成环境下的遮挡优化收益不能不加检验地外推至带位姿与深度噪声的物理 RGB-D 扫描**。

\begin{table}[htbp]
\centering
\caption{合成遮挡优化策略向物理 RGB-D 传感器（T-LESS / RBO）迁移的对照结果}
\label{tab:real_rgbd}
\small
\setlength{\tabcolsep}{5.5pt}
\renewcommand{\arraystretch}{1.15}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrl}
\toprule
物理 RGB-D 实验项 & 随机/对照策略 & 模板/分歧策略 & 关键结论 \\
\midrule
T-LESS Fit A 正确唯一数（/1,728） & 448 & 551（$+103$） & 依赖特定位姿配准 \\
T-LESS Fit B 正确唯一数（/1,728） & 488 & 460（$-28$） & 独立位姿重拟合后符号反转 \\
T-LESS 26 位姿库正确唯一数（/1,728） & 586 & 586（$0$） & 离散位姿库上无差异 \\
RBO 正确唯一 / 错误排除（/6,552） & 955 / 6,022 & 1,169 / 6,512 & 五物体均值 $+1.33$ pp，95\% CI 跨零 \\
RBO 真值保留 / 空集数（/6,552） & 1,472 / 5,067 & 1,208 / 5,343 & 拒绝竞争者伴随真值误伤与空集升高 \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}

## 推断端：远区加权、多头坍缩与体素扩散 + 硬射线雕刻

1. **远区损失加权（FT-VisAware）**：在 Simba 的 Chamfer 召回损失中提高远离实测区域权重并跨三种子微调（图 \ref{fig:visaware}），相对官方发布权重在深度协议上的远区召回增幅均不足 **0.7 pp**（PCN-Depth +0.32 pp、MVP +0.43 pp、PartNeXt Depth +0.65 pp），在 Crop-50 上反降 0.20 pp，说明单纯调整点云重建损失权重难以根除观测偏置。

\begin{figure}[htbp]
\centering
\includegraphics[width=0.92\textwidth]{figures/figS2_visaware.pdf}
\caption{Simba 远区距离加权微调在五个评测协议与典型类别上的三种子配对偏移}
\label{fig:visaware}
\end{figure}

2. **多输出头微调与软射线损失的捷径坍缩**：将 Simba 改造为带隐藏区排斥项的八头多假设细化器（`Simba-MH`），虽拉大了 Pair-TMD（0.168 → 0.235），却令类内 VSC@8 在全部三个种子上彻底坍缩至 **0.00%**，同时损伤 PCN-240 精度（83.60% → 81.54%，图 \ref{fig:remedies} 左）。四臂单种子消融及 RTX 4090 同硬件复验表明，移除盲目排斥可恢复 PCN 精度，但即便解冻去噪主干，所有多头变体的类内恢复仍停留在 0%；进一步加入可微软射线惩罚（`MH+Ray`）反而诱发“缩减观测支持区”的优化捷径（Raw-Rec 由 80.95% 骤降至 64.04%，歧义 VSC@8 跌至 0.59%，16 选 8 重排亦无净总量收益）。

3. **从头训练域内生成模型与解码期硬射线雕刻（Hard Ray Carving）**：在 128 个独立受控训练族上从零训练 2K 点云 **cIMLE-scratch**（种子 67021）以及完全配对的三颗种子（67021–67023）16K 体素三维扩散模型 **Point-DDIM** 与 **Ray-DDIM**（后者仅多输入 3 个标定射线条件通道），并在解码期引入零泄漏的**硬射线雕刻（+Carve）**——严格仅读取公开标定射线，剔除所有落于实测前向深度 $z_i - \varepsilon$ 之前的违规点并从合法幸存点确定性重采样至 16,384 点（表 \ref{tab:carving} 与图 \ref{fig:remedies} 中/右）。

\begin{table}[htbp]
\centering
\caption{受控歧义与唯一对照测试集上的从头生成模型与解码期硬射线雕刻对比}
\label{tab:carving}
\footnotesize
\setlength{\tabcolsep}{4.2pt}
\renewcommand{\arraystretch}{1.16}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrrrr}
\toprule
方法（种子数） & 歧义 Pass\% & 歧义 VSC@8 & 跨类双类恢复 & 唯一 Vox-FSV & 唯一 VSC@8 & 无误报 FP-free \\
\midrule
cIMLE-scratch（1 种子） & 85.7\% & 21.48\% & 43.8\% & 29.50\% & 0.0\% & 0.0 / 64 \\
Point-DDIM（3 种子） & 100.0\% & \textbf{25.85 $\pm$ 1.37\%} & \textbf{59.4 $\pm$ 8.3\%} & 28.86\% & 0.0\% & 0.0 / 64 \\
Ray-DDIM（3 种子） & 100.0\% & 24.15 $\pm$ 1.30\% & 57.3 $\pm$ 3.6\% & 27.22\% & 0.5\% & 0.3 / 64 \\
Point-DDIM + Carve（3 种子） & 100.0\% & \textbf{25.85 $\pm$ 1.37\%} & \textbf{59.4 $\pm$ 8.3\%} & 1.79\% & \textbf{100.0\%} & 49.0 (76.6\%) \\
\textbf{Ray-DDIM + Carve（3 种子）} & \textbf{100.0\%} & \textbf{24.15 $\pm$ 1.30\%} & \textbf{57.3 $\pm$ 3.6\%} & \textbf{1.67\%} & \textbf{100.0\%} & \textbf{55.0 (85.9\%)} \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.95\textwidth]{figures/fig6_remedies.pdf}
\caption{推断端干预对比：Simba 多头消融、域内生成与硬射线雕刻及无误报率提升}
\label{fig:remedies}
\end{figure}

实验揭示出极其清晰的互补机制：**原生域内生成**首先打破了单模瓶颈，将歧义 VSC@8 解锁至 **21.5%–25.8%**，并在超过一半跨类扫描上同时覆盖多个类别；但无论是无射线条件还是软射线条件，在唯一对照扫描上几乎全部因自由空间违规而失败（唯一 VSC@8 接近 0%）。**解码期硬射线雕刻（+Carve）** 一举清除了全部 1.007 亿归档点上的实测射线点级违规（残留体素中心违规低于 2%），完整保留每一个已恢复的歧义模式（$\Delta\text{VSC}=0.00$ pp），并将唯一结构存在性恢复率拉升至 **100%**。更令人振奋的是，在硬雕刻保障物理可行性之后，软射线通道的价值充分显现：**Ray-DDIM + Carve** 将产生虚假替代结构的输入数从平均 15.0/64 降至 9.0/64（**误报减少 40%**，无误报率达 85.9%）。

# 延伸沉淀：新一代标定基准 ObsComp-3D v1.0 与全文总结

为彻底弥补前述研究中受控测试规模有限（仅 64 个桌面族）的不足，并将上述四项诊断原则转化为社区可直接复用的标准化基础设施，我们进一步构建并验证了 **ObsComp-3D v1.0**（Observation-Calibrated & Identifiability-Stratified 3D Completion Benchmark）。该基准对标 PCN / MVP / RealPC 的主流规模，包含 **41,465 条标定观测记录**（31,168 训练 / 1,728 验证 / 8,569 测试记录，对应 8,400 个盲测输入与 36,288 对有监督训练对），在 7 类主键哈希上实现**零跨划分泄漏**，并划分为四个正交赛道：

- **Track 1（Obs-Protocol，30,400 条）**：7,600 件无重 PCN 物体 × 四类等点数（$N=2048$）观测算子（Depth-1V / Depth-2V / Crop-50 / Depth-Noisy），实测证实同点数下 Depth-2V 相比 Depth-1V 将表面覆盖率抬升 +0.217（1,198/1,200 CAD 一致成立），并完成面元渲染相对精确三角网格射线投射的误差标定（MAE 0.00998、遮挡一致率 93.23%）；
- **Track 2（Part-Fiber，2,019 条）**：含 1,245 条细粒度部件标注测试扫描与扩容 7 倍的 **774 对**射线不可区分真实 CAD 孪生对（7,740 份参考点云），内置自动化的全模型配对排名稳定性认证；
- **Track 3（ID-Modes，8,701 条）**：将原单原型桌面扩展为**桌面/桌柜、座椅、灯具、储物柜四大模块化 3D 装配原型共 832 族**（图 \ref{fig:obscomp3d}，经 1.35 亿条精确射线校验实现 Oracle 100.0% VSC@8 与 0.0% FSV），并联合 PartNeXt / ReplicaCAD / GAPartNet 提供 **893 条**附带精确连续验证证书与安全半径 $R$ 的真实 CAD 记录；
- **Track 4（Real-RGBD，345 条）**：严格隔离封装 T-LESS（72 帧）与 RBO（273 关节状态）物理 RGB-D 扫描及 60,048 次历史试验复现。

配套 Python SDK（`obscomp3d`）集成了基于 Linux Landlock 内核隔离的零泄漏硬雕刻与盲测提交工具链，已通过本地 79 项、归档主机 81 项全量自动化测试及 102/102 SHA-256 校验（全量多范式基线大榜正在 8 卡 RTX 5880 Ada 上持续评测中）。

\begin{figure}[htbp]
\centering
\includegraphics[width=0.92\textwidth]{figures/obscomp3d_assemblies.png}
\caption{ObsComp-3D 四大模块化 3D 装配原型的多解相容网格与成对消歧视角示例}
\label{fig:obscomp3d}
\end{figure}

## 全文总结

从最初完成作业九的 PCN 复现与条件流精修，到最终建构出观测算子理论、连续几何验证器与标准化基准 **ObsComp-3D**，整个研究构成了一个从“工程提分”走向“反思任务本质”的完整闭环：

1. 在**经典单目标补全工程**上，距离自适应高斯局部门控（PCN-C）与基于非刚性配准的两级有界条件流（B17）在官方 PCN 1,200 测试集上取得了 **6.0171 CD-L1 / 87.20% F@0.01** 的扎实成绩，各项增益均通过严格零泄漏配对检验。
2. 在**方法论与评测机制**上，我们证明了“点数控制不能替代观测几何控制”、“全局平均分数必然受面积稀释与隐藏目标歧义影响”以及“未校验 Pair-TMD 不能证明有效多模态覆盖”，并明确划定了合成遮挡优化向物理 RGB-D 迁移的适用边界。
3. 在**物理一致性生成**上，我们证实了将**原生域内多模态扩散生成**与**解码期零泄漏硬射线雕刻**结合，能够在保护全部合法歧义模式的同时消除实测射线点级违规、实现 100% 唯一结构恢复并将虚假替代结构降低 40%，为后续三维点云补全算法与基准设计指明了清晰路径。

\FloatBarrier

# 参考文献 {-}

1. Yuan, W., Khot, T., Held, D., Mertz, C., and Hebert, M. PCN: Point Completion Network. \textit{International Conference on 3D Vision (3DV)}, pp. 728–737, 2018.
2. Yu, X., Rao, Y., Wang, Z., Liu, Z., Lu, J., and Zhou, J. PoinTr: Diverse Point Cloud Completion with Geometry-Aware Transformers. \textit{IEEE/CVF ICCV}, pp. 12498–12507, 2021.
3. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., and Le, M. Flow Matching for Generative Modeling. \textit{ICLR}, 2023.
4. Rong, Y., Zhou, H., Yuan, L., Mei, C., Wang, J., and Lu, T. CRA-PCN: Point Cloud Completion with Intra- and Inter-level Cross-Resolution Transformers. \textit{AAAI}, pp. 4676–4685, 2024.
5. Yan, H., Li, Z., Luo, K., Lu, L., and Tan, P. SymmCompletion: High-Fidelity and High-Consistency Point Cloud Completion with Symmetry Guidance. \textit{AAAI}, pp. 9094–9102, 2025.
6. Li, L., Tan, P., Li, S., Zou, C., and Gao, Y. Hyper-PCN: Hypergraph-Based Point Cloud Completion via High-Order Correlation Modeling. \textit{IEEE/CVF CVPR}, pp. 39121–39130, 2026.
7. Zhang, L., Zhao, Z., Zuo, Z., Gao, P., and Qin, J. Simba: Towards High-Fidelity and Geometrically-Consistent Point Cloud Completion via Transformation Diffusion. \textit{AAAI}, pp. 12636–12644, 2026.
8. Lyu, Z., Kong, Z., Xu, X., Pan, L., and Lin, D. A Conditional Point Diffusion-Refinement Paradigm for 3D Point Cloud Completion. \textit{ICLR}, pp. 6254–6277, 2022.
9. Wu, R., Chen, X., Zhuang, Y., and Chen, B. Multimodal Shape Completion via Conditional Generative Adversarial Networks. \textit{ECCV}, pp. 281–296, 2020.
10. Arora, H., Mishra, S., Peng, S., Li, K., and Mahdavi-Amiri, A. Multimodal Shape Completion via Implicit Maximum Likelihood Estimation. \textit{IEEE/CVF CVPRW}, pp. 2957–2966, 2022.
11. Yi, L., Kim, V. G., Ceylan, D., et al. A Scalable Active Framework for Region Annotation in 3D Shape Collections (ShapeNetPart). \textit{ACM Transactions on Graphics}, 35(6):210:1–210:12, 2016.
12. Wang, P., He, Y., Lv, X., et al. PartNeXt: A Next-Generation Dataset for Fine-Grained and Hierarchical 3D Part Understanding. \textit{NeurIPS (Datasets and Benchmarks Track)}, vol. 38, pp. 67569–67606, 2025.
13. Hodan, T., Haluza, P., Obdržálek, Š., Matas, J., Lourakis, M., and Zabulis, X. T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects. \textit{IEEE WACV}, pp. 880–888, 2017.
14. Martín-Martín, R., Eppner, C., and Brock, O. The RBO Dataset of Articulated Objects and Interactions. \textit{IJRR}, 38(9):1013–1019, 2019.
