# 《图像分析与机器学习》期末研究报告与复现代码

2026–2027 学年第一学期《图像分析与机器学习》（IAML）期末研究报告型考核仓库。

> 注：遵循考核规范，本仓库不包含原始大型数据集（`data/`）与模型权重/检查点（`outputs/`、`checkpoints/`）；所有实验脚本均固定随机种子并支持完整复现。

## 题目清单与进度

- **Task 1（`task1_cls_robustness/`）**：CNN（`ResNet-18`）与 Vision Transformer（`ViT-Small/16`，纯 ImageNet-1k 预训练 `vit_small_patch16_224.augreg_in1k`）在 Imagenette-320px 上的分类性能、硬件效率、空间扰动鲁棒性与可解释性对比 — **代码已就绪并完成端到端冒烟验证**
- **Task 2**：自监督视觉特征学习：重构方法与对比方法实验对比（STL-10 & 异常检测） — 待开始
- **Task 3**：主流目标检测方法（Faster R-CNN、YOLO、DETR）综合实验与误差分析（VOC / COCO） — 待开始
- **Task 4**：图像语义分割与人体关键点估计实验研究（COCO 2017 子集） — 待开始

## 环境配置

已验证本机 GPU 环境：
- **GPU**：NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 12.8 Driver, BF16 支持)
- **Python**：3.12.7（隔离虚拟环境 `.venv`）
- **核心库**：`torch==2.14.1+cu126`、`torchvision==0.29.1+cu126`、`timm==1.0.32`、`fvcore==0.1.5.post20221221`、`scikit-learn`、`scipy`、`pandas`、`tqdm`

复现安装步骤（推荐使用 `uv`）：

```powershell
# 1. 创建 Python 3.12 虚拟环境
uv venv --python 3.12 .venv

# 2. 安装 CUDA 12.6 版 PyTorch（国内可使用南京大学镜像）
uv pip install --python .venv\Scripts\python.exe --index-url https://mirror.nju.edu.cn/pytorch/whl/cu126/ torch torchvision

# 3. 安装其余依赖
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

> 若从 HuggingFace 下载 `timm` 预训练权重较慢，可先设置环境变量 `HF_ENDPOINT=https://hf-mirror.com`。

## 随机种子说明

- 全局统一默认随机种子：`seed = 42`（通过 `shared/seed.py` 同步固定 `PYTHONHASHSEED`、`random`、`numpy`、`torch`、`torch.cuda` 以及 `DataLoader` worker 与 `Generator`）。
- **Task 1 分层小样本划分**：使用 `StratifiedShuffleSplit(train_size=0.2, random_state=42)` 从 Imagenette-320px 训练集（9,469 张）按类别分层抽取 20%（1,893 张），并显式校验与验证集（3,925 张）零文件重叠。固定索引文件已保存在 `task1_cls_robustness/splits/imagenette_20pct_seed42.json`。
- **空间扰动确定性**：`robustness.py` 对每张验证图按 `(seed, sample_idx, salt)` 独立派生局部随机数，保证 CNN 与 ViT 评测时看到完全相同的遮挡/打乱/平移图像。

---

## Task 1 运行方式

### 1. 准备数据集与固定 20% 划分
```powershell
.\.venv\Scripts\python.exe task1_cls_robustness\scripts\prepare_data.py
```

### 2. 一键运行全部实验（8 组主实验 + 2 组 20% 正则化消融 + 基准 + 鲁棒性 + 可解释性）
```powershell
# Windows (支持断点续跑 --skip-existing)
.\task1_cls_robustness\scripts\run_all.ps1

# 或直接调用 Python 编排脚本
.\.venv\Scripts\python.exe task1_cls_robustness\scripts\run_experiments.py --skip-existing
```

常用子命令：
```powershell
# 仅跑单个训练配置（例如 ResNet-18 20% 预训练微调）
.\.venv\Scripts\python.exe -m task1_cls_robustness.src.train --model resnet18 --data-fraction 20pct --init-mode finetune

# 仅跑指定实验子集（如先跑 4 组微调）
.\.venv\Scripts\python.exe task1_cls_robustness\scripts\run_experiments.py --skip-existing --only resnet18_20pct_finetune vit_small_20pct_finetune resnet18_100pct_finetune vit_small_100pct_finetune --skip-robustness --skip-explain

# 单独重跑效率基准 / 鲁棒性 / 可解释性
.\.venv\Scripts\python.exe -m task1_cls_robustness.src.benchmark
.\.venv\Scripts\python.exe -m task1_cls_robustness.src.robustness
.\.venv\Scripts\python.exe -m task1_cls_robustness.src.explain

# 快速端到端冒烟验证（输出至 outputs/task1/smoke_*，不覆盖正式结果）
.\.venv\Scripts\python.exe task1_cls_robustness\scripts\run_experiments.py --smoke-test
```

### 3. Task 1 结构化产出清单（供后续独立绘图与 LaTeX 报告制作使用）

- **训练曲线与汇总**（轻量级，可入 Git）：
  - `task1_cls_robustness/results/runs/<run_name>/config.json`（完整超参、模型/数据/硬件元信息）
  - `task1_cls_robustness/results/runs/<run_name>/history.csv`（逐 epoch 的 lr、train/val loss & acc、耗时、峰值显存）
  - `task1_cls_robustness/results/runs/<run_name>/summary.json`（最佳 val Top-1/Top-5、clean train Top-1、generalization gap 等）
  - `task1_cls_robustness/results/all_runs_summary.{json,csv}`（所有实验总汇总表）
- **硬件效率基准**：`task1_cls_robustness/results/benchmark.json`（Params、fvcore MACs / 2×FLOPs、FP32 & BF16 下 BS=1/32/64 延迟与吞吐、推理与训练峰值显存）
- **空间扰动鲁棒性**：
  - `task1_cls_robustness/results/robustness.json`（随机/中心/14×14分散遮挡 10%–60%、2×2/4×4/8×8/14×14 分块打乱、±15°–±90° 旋转、10%–30% 平移）
  - `outputs/task1/robustness/perturbation_examples.npz`（扰动样例原图，供绘图展示）
- **可解释性数据**：
  - `task1_cls_robustness/results/explain_summary.json`（混淆矩阵、各类精度、正误一致性统计、500 样本空间熵与高亮覆盖率、8 张代表性样本预测详情）
  - `outputs/task1/explain/explain_maps.npz`（8 张代表样本的 `rgb_uint8`、`cnn_gradcam_pred`、`cnn_gradcam_true`、`vit_rollout`、`vit_last_cls`、`vit_last_per_head`）
- **模型权重**（已由 `.gitignore` 忽略，不入库）：`outputs/task1/checkpoints/<run_name>/{best.pt,last.pt}`

## 研究报告

最终 LaTeX 编译生成的 PDF 报告（`学号_姓名_IAML 期末报告.pdf`）将在 4 道题全部实验完成后统一制作并发布于本仓库（或 GitHub Release）。
