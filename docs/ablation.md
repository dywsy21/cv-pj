# PCN 消融复现

权重包和 `SHA256SUMS` 放在仓库的同一个 Release。训练配置、测试分数和评测入口随 `main` 提供。[下载权重](https://github.com/dywsy21/cv-pj/releases/tag/pcn-ablation-2026-12-08)

| 下载文件 | 内容 |
| --- | --- |
| `fj-flow-v2-full.tar.gz` | `51b5bfb` 的全量 Flow、真值预训练 Folding、粗预测微调 Folding，附源码和训练记录 |
| `fj-flow-v1-pilot.tar.gz` | `96eb5dc` 的 5,120 件训练对照，附同样的三份权重和源码 |
| `pcn-baselines-seed17.tar.zst` | 基础 PCN 的 A、B、C 三个 seed 17 验证集择权结果 |
| `b17-s17-weights.tar.gz` | B17 的冻结 E10、短程 A、短程 B 权重和原评测机配置 |

```bash
mkdir -p artifacts/ablation
gh release download pcn-ablation-2026-12-08 -R dywsy21/cv-pj --dir artifacts/ablation
(
  cd artifacts/ablation
  sha256sum -c SHA256SUMS
  tar -xzf fj-flow-v2-full.tar.gz
  tar -xzf fj-flow-v1-pilot.tar.gz
  tar --zstd -xf pcn-baselines-seed17.tar.zst
  tar -xzf b17-s17-weights.tar.gz
)
```

评测沿用固定的 PCN 名单和原始坐标。按数据准备说明放好 `data/PCN` 和 `data/PCN.json`，再把去重审计复制到数据目录。两项主指标是八类等权平均的 CD-L1 × 1,000 和阈值为 0.01 的 F-score。[数据准备](reproduction.md#数据准备)

```bash
cp docs/evidence/PCN-train-exclusions.json data/
```

## Flow 与 Folding

在支持 BF16 的 CUDA 环境中安装 PyTorch 后，再安装 NumPy、SciPy 和 Numba。测试使用视角 00，固定每件物体的初始噪声，执行 20 步 Heun 积分。三组结果共用粗预测，分别评估粗点云、真值预训练的细化器，以及用粗预测微调后的细化器。

```bash
python3 scripts/evaluate_fj_flow.py \
  --profile reproduction/fj_flow/eval-51b5bfb.json \
  --bundle artifacts/ablation/fj-flow-v2-full \
  --data data --output outputs/fj-v2-official
```

同一命令可指定 `--split val` 用官方验证集比较配置。`--roles gt-pretrained adapted` 选择需要的细化器，`--steps` 和 `--seed` 可做积分步数及噪声消融。相同数据可通过 `--prepared` 共用预处理目录。跑早期对照时，使用 `eval-96eb5dc.json` 和对应的 `fj-flow-v1-pilot` 目录。

| 训练 | 官方测试 CD-L1 × 1,000 | 官方测试 F-score |
| --- | ---: | ---: |
| `96eb5dc`，5,120 件，细化后 | 24.5846 | 30.66% |
| `51b5bfb`，28,960 件，细化后 | 16.4991 | 42.47% |

两个包都提供三组训练损失和权重指纹。完整验证、正式测试以及逐物体分数在主分支保留。[新版评测配置](../reproduction/fj_flow/eval-51b5bfb.json) · [早期评测配置](../reproduction/fj_flow/eval-96eb5dc.json) · [分数与训练记录](evidence/fj-flow)

## 基础 PCN 的 A、B、C

三个运行目录都能交给现有的 `predict_pcn.py` 或 `pcn_experiment evaluate`。用同一评测参数依次切换 `--run` 就能复跑局部模块和门控的对照。下例使用 CUDA 上的 Triton 最近邻。

```bash
for variant in A B C; do
  python3 -m pcn_experiment evaluate \
    --data-root data/PCN --split-file data/PCN.json \
    --overlap-evidence docs/evidence/PCN-train-exclusions.json \
    --run "artifacts/ablation/pcn-seed17/s17-$variant" \
    --output "outputs/pcn-s17-$variant" \
    --split test --device cuda --knn-backend triton --batch-size 16 --workers 6
done
```

[基础 PCN 各种子的已有分数](evidence/test-pcn-baselines.csv)

## B17 的短程消融

固定 E10、六路候选和三步 MLS。短程 A 使用逐点位移标签，短程 B 使用配准标签。`Qstar`、`A-off`、`B-off` 的最终坐标逐位相同，因此开关对照共用一个起点。现有逐物体结果含五组，可以直接复算 A/B 和短程开关的配对差。

```bash
python3 scripts/verify_course_scores.py
```

下载包内的 `installed-profiles` 保留了原评测机的模型和候选配置。用原始 PCD 重新生成预测需要安装 Hyper-PCN、SymmCompletion、CRA-PCN 和 Simba，CUDA 环境与权重位置见配置。在装好原运行时的 `eval` 上，从仓库根目录执行下列命令。`--inputs` 可代替 `--raw`，传入原评测流程使用的匿名扫描清单。

```bash
python3 scripts/run_b17_ablation.py --raw scan.pcd --output outputs/b17-ablation
```

五个子目录各保存一组补全坐标，文件名以输入 PCD 的 SHA-256 命名。评测配置包含数据划分、权重、积分参数和原分数。已有逐物体分数可以直接用于配对分析。对单件新的预测，可用几何评估器的 `object_metrics(prediction, complete, partial)` 按原口径计算。[评测配置](../reproduction/short_b/eval-s17.json) · [原生运行配置](../reproduction/short_b/native-command-s17.json) · [几何评估器](../pcn_frontier/evaluate.py) · [五组逐物体分数](evidence/test-short-s17-per-object.csv) · [配对差](evidence/test-short-s17-paired.json)
