# 单 Hyper-PCN 与 E10 空间流修正

一次原生 Hyper-PCN 前向返回 16,384 个粗补全点以及局部 token、点到 token 的对应关系和全局特征。单源 E10 用原扫描和粗补全构建双通道体素网格及三平面特征，并按点融合 Hyper 的 token 特征、相对位置及扫描邻域几何。四步显式欧拉积分移动这批点。训练使用冻结主干、随机时刻的短程速度监督、终点 CD 与软 F-score、局部平滑损失。

运行环境需要 B17 使用的 `frontier_hyper_native_factory`、原生算子及权重。`--hyper-spec` 是保存为 JSON 的 `native_hyper.spec` 对象，训练与预测使用同一文件。简化版速度场采用双通道输入与七维速度头，需要独立训练。

把训练集扫描与完整点云写入 JSON 列表，路径相对于清单目录。例如：

```json
[{"partial":"train/chair-view0.pcd","complete":"train/chair-complete.pcd"}]
```

```bash
python simple_completion.py train --hyper-spec hyper-spec.json --manifest train.json --epochs 6 --output hyper-e10.pt
python simple_completion.py predict --hyper-spec hyper-spec.json --partial scan.pcd --e10 hyper-e10.pt --output refined.npy
python simple_completion.py predict --hyper-spec hyper-spec.json --partial scan.pcd --output backbone.npy
```

最后两条命令可以在同一输入上对比开启与关闭修正的结果。使用验证集选择训练轮数，再在单独测试集评测。

## 从头训练两个阶段

在安装了下载版 Hyper-PCN 依赖和 CUDA 扩展的 Linux 环境运行。两阶段共用 Python 3.11（E10 使用 `hashlib.file_digest`）。PCN 根目录应包含 `train/{partial,complete}` 和 `val/{partial,complete}`。默认使用下载版随附的 `data/PCN/PCN.json`。如数据发布包有自己的划分，传入 `--split-file`。

```bash
python train_simplified_b17.py --data-root /datasets/PCN --output runs/simplified-b17
```

第一阶段调用下载版 `main.py` 随机初始化主干，沿用其三级 Chamfer-L1、随机视角及镜像增强、AdamW、20 轮 warm-up 和余弦调度。保留作者的 `max_epoch=420` 及其循环（epoch 编号 0 到 420）。默认两张可见 GPU、论文全局 batch 64，可用 `--gpus` 和 `--batch-size` 调整。验证使用 `val`，按 CDL1 选择 `ckpt-best.pth`。

第二阶段冻结该权重，每轮每个训练物体随机抽一个视角，在第一张可见 GPU 上以单物体更新训练 E10，默认 6 轮，可用 `--e10-epochs` 修改。下载版适配器使用最后一次上采样的 2,048 个父点、128 维解码特征、逐通道最大池化的全局特征以及每个父点的 8 个子点。四步推断与原简化版共用同一空间流，训练复用原 E10 速度、终点和平滑损失。`hyper-spec.json` 自动记录主干路径和散列。用以下命令加载两个阶段的权重：

```bash
python simple_completion.py predict --hyper-spec runs/simplified-b17/hyper-spec.json \
  --e10 runs/simplified-b17/hyper-e10.pt --partial scan.pcd --output refined.npy
```

## 之前的 PCN + 两步流实验

旧入口移至 `simple_pcn_flow.py`。旧修正头使用 PCN 的全局特征和 folding 网格，不能直接加载到 Hyper-PCN 上。

此版本复用 `pcn_refine`，不修改 B17 正式实验。它是新的部署选择，尚未获得 B17 同等精度的验证。

```text
残缺扫描 → 冻结 PCN A → 16384 个初始点
                         ↓
原扫描 + PCN 全局特征 + 局部几何 → 96 维共享 MLP 速度场
                         ↓ 两步欧拉积分
                    16384 个输出点
```

仅运行一次 PCN 和一个修正网络，无镜像增强、候选选择器、其他先验网络、体素/三平面 CNN、第二级修正或 MLS。条件特征每次推断计算一次，两步间共享。局部最近邻查询及曲面估计仍有开销；减少网络不等于已经测得加速。

速度场融合 1024 维 PCN 全局特征、18 维 patch 特征、13 维逐点几何、二维 folding 网格位置、当前位移和时间编码。网络学习自由方向与实测吸引/局部平面方向的系数，再限制速度幅度。训练使用 hybrid 目标：速度匹配 + 终点 Chamfer + 软 F-score。训练终点展开和默认推断均为两步。

## 训练与验证

需要安装项目原有 PyTorch/NumPy 等依赖，并准备公共 PCN `best_l1_cd.pth`、数据、划分与 overlap evidence。该先验受原管线 SHA-256 校验。B17 的空间流权重不适用于此 MLP，需要训练独立的 refinement run，或使用兼容的 `pcn_refine` 权重。

```bash
python simple_pcn_flow.py train \
  --data-root /path/to/data --split-file /path/to/splits.json \
  --overlap-evidence /path/to/overlap.json \
  --weights /path/to/best_l1_cd.pth --output /path/to/simple-run

python simple_pcn_flow.py evaluate \
  --data-root /path/to/data --split-file /path/to/splits.json \
  --overlap-evidence /path/to/overlap.json \
  --weights /path/to/best_l1_cd.pth --run /path/to/simple-run \
  --output /path/to/simple-val

python simple_pcn_flow.py predict \
  --weights /path/to/best_l1_cd.pth --run /path/to/simple-run \
  --partial /path/to/scan.pcd --output /path/to/completed.npy
```

`evaluate` 沿用原轻量管线的验证集入口，不声称已完成官方测试。子命令加 `--help` 查看参数。可显式传 `--nfe 1` 或 `--nfe 4` 做验证集消融；正式测试前固定步数。已有四步训练权重可以试两步，但必须重新验证质量。统一入口仅提供默认配置，不改变原网络与 checkpoint 格式。

对照实验应使用相同输入采样和设备，比较 PCN-only、两步轻量流、B17 的 CD/F-score、含先验的完整推断耗时与峰值显存。没有训练和计时结果前，不宣称精度保持或具体加速倍数。
