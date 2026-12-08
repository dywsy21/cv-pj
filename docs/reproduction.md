# 复现报告、训练与推断

已有权重和评测配置按基础 PCN、B17 短程消融和 Flow/Folding 三组提供。[下载和评测命令](ablation.md)

## 核对成绩与绘图

从仓库根目录执行以下命令。重绘需要 Python 3.11 或以上、NumPy、SciPy、Matplotlib 和 `FandolHei` 或 `Noto Sans CJK SC` 等中文字体。训练曲线、八类成绩和逐件配对结果均输出为 SVG。

```bash
python3 scripts/verify_course_scores.py
python3 scripts/plot_course_report.py
```

如果原工作区中还保留签名的案例数组，用 `--archive-root /你的/实验工作区` 重画补全案例和短程修正的覆盖变化图。该路径下应有 `artifacts/pcn-frontier/ops`。脚本检查扫描、预测和真值数组的 SHA-256，再渲染 300 dpi 图像。[案例文件索引](evidence/qualitative-cases.json)

在已配置 `pandoc` alias 的 WSL 中安装 PyMuPDF 后，用同一 Markdown 生成 PDF。脚本把 SVG 转为矢量 PDF，再从交互式 Zsh 调用 `pandoc` alias，沿用其 XeLaTeX、中文字体和版式配置。

```bash
python3 scripts/build_course_pdf.py
```

## 数据准备

从 [REVNET 的 PCN 下载说明](https://github.com/nizhf/REVNET#pcn) 取得 `ShapeNetCompletion`，解包至 `data/PCN`。报告使用的 ZIP SHA-256 是 `3e2d6df7d5bbf2c556005f2040b9f57d525942890a8eded62d387b6bd0c7b8c3`，固定版 `PCN.json` 的 SHA-256 是 `ead83212d420fcee5fc461603e76bb88131f3faadeb6132e8657cfa04386c9d2`。

```bash
mkdir -p data
curl -fL 'https://raw.githubusercontent.com/yuxumin/PoinTr/4603257ed3db9e7dad349b712e1b2fe0da207015/data/PCN/PCN.json' -o data/PCN.json

python3 -m pcn_experiment data-check \
  --data-root data/PCN --split-file data/PCN.json \
  --overlap-evidence docs/evidence/PCN-train-exclusions.json
```

目录布局为 `PCN/划分/partial/类别 ID/物体 ID/00.pcd` 和 `PCN/划分/complete/类别 ID/物体 ID.pcd`。完整训练还使用 `01.pcd` 至 `07.pcd`。严格测试的排除项 [PCN-train-exclusions.json](evidence/PCN-train-exclusions.json) 随仓库提供。

## 基础 PCN 的训练与预测

从 [qinglew 原仓库](https://github.com/qinglew/PCN-PyTorch/tree/3b3d1ce97d926d9f08fdc60b08954238fa0816d7) 取得 `best_l1_cd.pth`。原文件的 SHA-256 为 `1ca77c1f9326d1445fbbadac5232f7a4c23513d2ea4e49bd7cde3f3cba32351a`。训练命令使用 PyTorch 和支持 BF16 的 CUDA 设备，原实验最近邻后端为 Triton。

```bash
python3 -m pcn_experiment check-knn --device cuda --knn-backend triton

python3 -m pcn_experiment train \
  --data-root data/PCN --split-file data/PCN.json \
  --overlap-evidence docs/evidence/PCN-train-exclusions.json \
  --regime full --variant C --seed 17 --batch-size 8 --eval-batch-size 16 \
  --steps 36220 --precision bfloat16 --knn-backend triton --workers 6 \
  --lr 3e-5 --validate-every 3622 --save-every 3622 --log-every 50 \
  --init-pcn-pytorch weights/best_l1_cd.pth --output runs/s17-C

python3 -m pcn_experiment evaluate \
  --data-root data/PCN --split-file data/PCN.json \
  --overlap-evidence docs/evidence/PCN-train-exclusions.json \
  --run runs/s17-C --split test --device cuda --knn-backend triton \
  --batch-size 16 --workers 6
```

将 `--variant` 改为 A、B 或 C，使用种子 17、29 或 43，并为每一组指定独立输出目录，即可重跑九组基础实验。要用训练后择权的 PCN 在一份 PCD 上推断，可在 CPU 执行以下命令。

```bash
python3 predict_pcn.py --run runs/s17-C --device cpu \
  --partial /你的/输入.pcd --output outputs/pcn-completion.npy
```

公开 PCN 权重也有直接推断入口 `scripts/pcn_public_reference.py`。前两代条件流分别通过 `python3 -m pcn_flow --help` 和 `python3 -m pcn_refine --help` 访问。

## B17 单扫描推断

B17 的固定部署已安装在项目的 SSH 主机 `eval`。使用具有 PCN 坐标和尺度的一份原始 PCD，选择新输出目录。若机器分配了其他 GPU，将设备 UUID 作为第三个参数传入。

```bash
ssh eval
/home/behavior/pcn-cv-pj-20261125/frontier-20261126.SR7SLnoa/ops/short-b-single-v1/complete-b.sh \
  '/你的/输入.pcd' '/你的/新输出目录'
```

`completion.npy` 是原扫描坐标系内的 `float32` 数组，形状为 `(16384, 3)`。`receipt.json` 记录输入、模型权重和输出指纹。12 月 2 日在空缓存条件下复跑一份 963 点的训练扫描，八次速度求值和三步 MLS 后的数组与同卡旧收据逐位相同。[模型、配准及部署源码](../reproduction/short_b/README.md) · [原运行收据指纹](evidence/source-sha256.json)

在另一台机器复现 B17 需要已固定的 Hyper-PCN、SymmCompletion、CRA-PCN、Simba 运行时与权重，以及几何选择器、E10、短程模型的配置和权重。Release 提供本项目的 E10 和短程 A/B 权重。原生提供器及 CUDA 扩展由固定评测环境提供。[冻结源码及训练配方](../reproduction/short_b/README.md) · [评测配置](../reproduction/short_b/eval-s17.json)
