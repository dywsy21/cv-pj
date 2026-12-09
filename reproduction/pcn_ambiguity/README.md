# Hyper-PCN 与 Simba 固定输入八次补全

结果和数据制作协议分别见[实验记录](../../docs/pcn-ambiguity-experiment.md)和[数据集比较](../../docs/completion-dataset-protocols.md)。[low-f-score.csv](../../docs/evidence/pcn-ambiguity/low-f-score.csv) 是两个模型各自最低 60 件的并集，每行给出物体 ID、视角、两个模型的分数和排名。`hyper_low`、`simba_low` 为 1 表示进入相应模型的末位 5%。[test-scores.csv](../../docs/evidence/pcn-ambiguity/test-scores.csv) 覆盖完整的 1,200 件。

## 读取生成结果

下载私有课程仓库对应 Release 中的预测包和同名校验文件，在下载目录运行以下命令。[PCN 低分样本 Release](https://github.com/dywsy21/cv-pj/releases/tag/pcn-ambiguity-2026-12-09)

```bash
sha256sum -c pcn-low-f-eight-draws.sha256
mkdir -p pcn-eight-draws
tar --zstd -xf pcn-low-f-eight-draws.tar.zst -C pcn-eight-draws
```

```python
from pathlib import Path
import numpy as np

cabinet = Path("pcn-eight-draws/predictions/02933112/9cec9c8b65ec9e4f4c62bee40dcdc539")
hyper = np.load(cabinet / "hyper-pcn.npy", allow_pickle=False)
simba = np.load(cabinet / "simba.npy", allow_pickle=False)
print(hyper.shape, simba.shape)  # (8, 16384, 3) for each model
first, eighth = simba[0], simba[7]
```

包内的 `draw-index.csv` 记录每份预测的位置、CUDA 种子和坐标 SHA-256。`run-provenance.json` 记录两份作者权重和执行版本。本地完整样本目录还保存 `partial_raw.npy`、实际输入 `input.npy`、完整参考 `gt.npy`。持有同一 PCN 归档时，可以在仓库根目录用 CPU 将下载的预测与这些数据重新配对，程序会逐件核对输入、GT 和 16 份预测的坐标散列。

```bash
PYTHONPATH=. python3 reproduction/pcn_ambiguity/restore_cases.py \
  pcn-eight-draws /path/to/PCN outputs/pcn-ambiguity/cases
python3 reproduction/pcn_ambiguity/analyze_draws.py \
  --cases outputs/pcn-ambiguity/cases --output outputs/pcn-ambiguity/metrics
```

## 从作者权重重新推理

`run_native.sh` 使用原评测机部署的 `candidate_cache.prepare` 和 `load_model`。Hyper-PCN 使用主 Python 与 Hyper-PCN 的 PointNet++/Chamfer 扩展，Simba 使用单独的 Python 3.10、Mamba 和 CUDA 扩展。移动部署时可设置 `PCN_DEPLOYMENT` 和 `PCN_MAIN_PYTHON`。原生适配代码、作者权重位置和依赖指纹已随项目归档。[原生运行包](https://github.com/dywsy21/cv-pj/releases/tag/pcn-ablation-2026-12-08) · [本次实际运行版本](../../docs/evidence/pcn-ambiguity/run-provenance.json)

下面的例子从已部署的 `eval` 的课程仓库根目录运行。脚本按完整清单顺序支持 `--shards N --shard i`。本次每个模型分为两片，各模型的筛选和八次生成沿用相同分片，单个前向的 batch size 始终为 1。

```bash
DATA_ROOT=/home/behavior/pcn-cv-pj-20261125/data/PCN
STUDY_RUN="$PWD/outputs/pcn-ambiguity"
STUDY_CODE="$PWD/reproduction/pcn_ambiguity"
MAIN_PY=/home/behavior/vla-experiments/platform/.venv/bin/python
for model in hyper-pcn simba; do
  bash "$STUDY_CODE/run_native.sh" screen "$model" 0 --data "$DATA_ROOT" --output "$STUDY_RUN"
done
PYTHONPATH=. "$MAIN_PY" "$STUDY_CODE/score_select.py" \
  --data "$DATA_ROOT" --source "$STUDY_RUN" --output "$STUDY_RUN/evidence"
for model in hyper-pcn simba; do
  bash "$STUDY_CODE/run_native.sh" sample "$model" 0 --data "$DATA_ROOT" --output "$STUDY_RUN" \
    --selection "$STUDY_RUN/evidence/low-f-score.csv"
done
python3 "$STUDY_CODE/analyze_draws.py" --selection "$STUDY_RUN/evidence/low-f-score.csv" \
  --cases "$STUDY_RUN/cases" --output "$STUDY_RUN/evidence"
```

类别匹配对照沿用筛选阶段的坐标作首抽回放。两个输入集合互斥，分别保存生成文件与运行记录。

```bash
python3 "$STUDY_CODE/match_controls.py" "$STUDY_RUN/evidence/test-scores.csv" \
  "$STUDY_RUN/evidence/control-roster.csv"
mkdir -p "$STUDY_RUN/control"
ln -s ../screen "$STUDY_RUN/control/screen"
for model in hyper-pcn simba; do
  bash "$STUDY_CODE/run_native.sh" sample "$model" 0 --data "$DATA_ROOT" --output "$STUDY_RUN/control" \
    --selection "$STUDY_RUN/evidence/control-roster.csv"
done
python3 "$STUDY_CODE/analyze_draws.py" --control --selection "$STUDY_RUN/evidence/control-roster.csv" \
  --cases "$STUDY_RUN/control/cases" --output "$STUDY_RUN/evidence/draw-control"
python3 "$STUDY_CODE/compare_cohorts.py" "$STUDY_RUN/evidence"
```

观测覆盖的测量使用 CPU。`PCN.json` 和 `PCN-train-exclusions.json` 位于 `PCN/` 的父目录。绘图与统计使用原始坐标，观察同一物体时固定相机和尺度。

```bash
PYTHONPATH=. "$MAIN_PY" "$STUDY_CODE/audit_inputs.py" measure --data "$DATA_ROOT" \
  --manifest "$DATA_ROOT/../PCN.json" --exclusions "$DATA_ROOT/../PCN-train-exclusions.json" \
  --workers 8 --output-dir "$STUDY_RUN/evidence"
python3 "$STUDY_CODE/audit_inputs.py" summarize --output-dir "$STUDY_RUN/evidence" \
  --scores "$STUDY_RUN/evidence/test-scores.csv" --figure "$STUDY_RUN/figures/pcn-visibility-support.png"
python3 "$STUDY_CODE/plot_draws.py" --cases "$STUDY_RUN/cases" \
  --evidence "$STUDY_RUN/evidence" --output "$STUDY_RUN/figures"
python3 "$STUDY_CODE/package_draws.py" "$STUDY_RUN" "$STUDY_RUN/evidence/low-f-score.csv" \
  "$STUDY_RUN/pcn-low-f-eight-draws.tar.zst"
```
