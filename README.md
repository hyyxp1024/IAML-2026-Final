# 《图像分析与机器学习》期末研究报告与复现代码

2026–2027 学年第一学期《图像分析与机器学习》（IAML）期末研究报告型考核仓库。

> 说明：遵循考核规范，本仓库不包含原始大型数据集（`data/`）与模型权重/检查点（`outputs/`、`checkpoints/`）；全部实验脚本固定随机种子并导出结构化 JSON / CSV / NPZ 数据，供后续绘图与 LaTeX 报告统一使用。

## 题目清单与进度

| 题目 | 目录 | 核心内容 | 状态 |
| :--- | :--- | :--- | :--- |
| **Task 1** | `task1_cls_robustness/` | Imagenette-320px 上 `ResNet-18` vs 纯 IN1k `ViT-Small/16` 分类、正则化消融、硬件效率、空间扰动鲁棒性与可解释性 | 代码完成，实验已跑完 |
| **Task 2** | `task2_ssl_anomaly/` | STL-10 无标签预训练（VAE / AE / SimCLR 含增强与温度消融 / SimSiam + 开源 MAE / DINO 对照）、10/50/500-shot Linear Probing & k-NN、t-SNE 与坍塌度量、异常检测 ROC/AUROC | 代码完成，离线 GPU 冒烟通过 |
| **Task 3** | `task3_object_detection/` | PASCAL VOC 2007 上 `Faster R-CNN (ResNet50-FPN-v2)`、`YOLOv8s`、`DETR (ResNet-50)` 统一 COCOeval、硬件基准、NMS IoU×置信度网格扫描、DETR Object Queries 分析与四类错误统计 | 代码完成，离线 GPU 冒烟通过 |
| **Task 4** | `task4_seg_keypoint/` | COCO 2017 人物子集（2,000 训练 / 500 验证）上 U-Net / DeepLabV3 空洞率消融 + DenseCRF / SegFormer-B0 / 零样本 SAM 三类提示；17 关键点热力图 vs 直接回归 + 水平翻转配对交换 + Bone Loss；GPU FP16 与 ONNX INT8 静态量化 | 代码完成，离线 GPU 冒烟通过 |

---

## 环境配置

已验证本机 GPU 环境：
- **GPU**：NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 12.8 Driver, BF16 支持)
- **Python**：3.12.7（隔离虚拟环境 `.venv`）
- **核心库**：`torch==2.14.1+cu126`、`torchvision==0.29.1+cu126`、`timm==1.0.32`、`fvcore`、`ultralytics`、`transformers`、`pycocotools`、`onnx`、`onnxruntime`、`scikit-learn`、`scipy`、`pandas`

复现安装步骤（推荐使用 `uv`）：

```powershell
# 1. 创建 Python 3.12 虚拟环境
uv venv --python 3.12 .venv

# 2. 安装 CUDA 12.6 版 PyTorch（国内可使用南京大学镜像）
uv pip install --python .venv\Scripts\python.exe --index-url https://mirror.nju.edu.cn/pytorch/whl/cu126/ torch torchvision

# 3. 安装其余依赖
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

> 若从 HuggingFace 下载 `timm` / `transformers` 预训练权重较慢，Linux `run_all.sh` 会自动探测 `huggingface.co` 连通性，不可达时自动切换 `HF_ENDPOINT=https://hf-mirror.com`（亦可手动指定 `HF_ENDPOINT`）。

### Google Colab（Tesla T4）一键运行指引（推荐）

仓库已针对 **Colab + NVIDIA Tesla T4（15 GB VRAM, 2 vCPU）** 完成专门适配：
- `shared/amp_utils.py` 严格检测硬件原生 BF16（`compute capability >= 8.0`），避免 PyTorch 2.3+ 在 T4 (`sm_75`) 上误触发慢速软件模拟 BF16，强制启用 T4 原生 **FP16 Tensor Core + `GradScaler`**；
- DataLoader `num_workers` 与 ONNX Runtime CPU 线程数按宿主 CPU 核心数自动缩放（Colab 2 核自动设为 `2`）；
- Task 3 的 Faster R-CNN 与 DETR 支持 **epoch 级自动断点续训**（`resume_state.pt`），DETR 骨干/Transformer 走安全 FP16 混合精度、分类/回归头与 Hungarian Matcher 保持 FP32；
- Task 4 的零样本 SAM 改为每张图仅编码一次 `image_embeddings` 并开启 FP16 autocast（延迟仍按 `encoder_ms + decoder_ms` 公平计入）。

直接在 Colab 打开 [`colab_runner.ipynb`](https://colab.research.google.com/github/hyyxp1024/IAML-2026-Final/blob/main/colab_runner.ipynb) 即可按顺序执行（自动挂载 Google Drive 持久化 `outputs/` 与结果，数据集放本地 SSD 保证高速读取；若断连重跑对应单元格即可无缝续训）。

> 注意：在 Colab 中**不要**执行 `pip install -r requirements.txt`（避免覆盖预装的 CUDA PyTorch），只需增量安装缺失包：
> ```bash
> pip install -q ultralytics fvcore onnx onnxruntime onnxscript pycocotools
> ```

### 通用云端 Linux GPU 一键运行指引（Task 2 / 3 / 4）

> Task 1 全部结果已在 `task1_cls_robustness/results/` 中完成，云端只需跑 **Task 2 / 3 / 4**，无需重跑 Task 1。

```bash
git clone https://github.com/hyyxp1024/IAML-2026-Final.git
cd IAML-2026-Final
# 若云端容器已预装 CUDA PyTorch>=2.5，推荐仅增量安装缺失依赖：
pip install -q ultralytics fvcore onnx onnxruntime onnxscript pycocotools timm transformers

# 依次运行 Task 2 / 3 / 4（支持断点续跑 --skip-existing）
./task2_ssl_anomaly/scripts/run_all.sh
./task3_object_detection/scripts/run_all.sh
./task4_seg_keypoint/scripts/run_all.sh

# 跑完后：轻量 JSON/CSV/splits 可直接 git commit & push；
# 如需带回画图用轻量 .npz（不含模型权重），可单独打包：
tar -czf plot_npz_task234.tar.gz outputs/task2/*/*.npz outputs/task3/*/*.npz outputs/task4/*/*.npz
```

## 随机种子与数据划分说明

- 全局统一默认随机种子：`seed = 42`（通过 `shared/seed.py` 固定 `PYTHONHASHSEED`、`random`、`numpy`、`torch`、`torch.cuda` 及 `DataLoader` worker）。
- **Task 1**：`StratifiedShuffleSplit(train_size=0.2, random_state=42)` 从 Imagenette-320px 训练集（9,469 张）分层抽取 20%（1,893 张），固定清单位于 `task1_cls_robustness/splits/imagenette_20pct_seed42.json`；另提供 `src/audit_overlap.py` 对官方 val 中 3,791 张 ImageNet-1k 训练集重叠图与 134 张未见 `ILSVRC2012_val_*` 图做分层审计。
- **Task 2**：默认从 STL-10 无标签集（100,000 张）固定抽样 30,000 张（支持 `--unlabeled-size` 调整），PCA 基线同样仅在无标签子集拟合；从有标签训练集构建嵌套式每类 10 / 50 / 500 张分层划分保存至 `task2_ssl_anomaly/splits/`，监督从头基线严格仅在最后一轮单次评测 test，VAE 异常检测 Z-score 仅使用正常类训练集统计量。
- **Task 3**：从 PASCAL VOC 2007 官方 `trainval`（5,011 张）按最稀有类别分层固定切出 90% `train` / 10% `val`（`task3_object_detection/splits/voc2007_train_val_seed42.json`），YOLOv8s、Faster R-CNN、DETR 三者统一按 `val` mAP 选模，官方 `test`（4,952 张）仅在最终统一评测一次。
- **Task 4**：从 COCO 2017 `instances_*.json` 与 `person_keypoints_*.json` 筛选不含 crowd 人物、且至少包含 1 个有效掩码 + 面积 ≥ 1024 px² + 至少 8 个可见关键点人物的图像（`seed=42` 抽取 2,000 训练 + 500 验证），清单 `task4_seg_keypoint/splits/coco_person_2000_500_seed42.json` 严格区分 `kp_persons`（单人关键点任务）与 `seg_persons`（同图全部非 crowd 人物，供语义分割 GT 与 SAM 提示对齐使用）。

---

## 各题一键运行命令与产出接口

### Task 1（图像分类性能与鲁棒性）
```powershell
.\task1_cls_robustness\scripts\run_all.ps1
```
- 轻量结果（`task1_cls_robustness/results/`）：`all_runs_summary.{json,csv}`、`runs/<name>/{config.json,history.csv,summary.json}`、`benchmark.json`、`robustness.json`、`explain_summary.json`、`overlap_audit.json`
- 绘图数组（`outputs/task1/`）：`explain/explain_maps.npz`、`robustness/perturbation_examples.npz`

### Task 2（自监督学习与异常检测）
```powershell
.\task2_ssl_anomaly\scripts\run_all.ps1
# 如需调整无标签数量或跳过开源 MAE/DINO 对照：
.\.venv\Scripts\python.exe task2_ssl_anomaly\scripts\prepare_data.py --unlabeled-size 30000
.\.venv\Scripts\python.exe task2_ssl_anomaly\scripts\run_experiments.py --skip-existing
```
- 轻量结果（`task2_ssl_anomaly/results/`）：`pretrain/<run>/{config.json,history.csv,summary.json}`、`downstream_results.json`、`downstream_{frozen,supervised}.csv`、`feature_analysis.json`、`anomaly_results.json`
- 绘图数组（`outputs/task2/`）：`features/tsne_embeddings.npz`、`anomaly/recon_examples.npz`
- 可选 MVTec AD：`--mvtec-dir <path/to/mvtec/bottle>`（默认使用 STL-10 第 0 类 `airplane` 作为正常类、其余 9 类作为异常类）

### Task 3（目标检测综合实验与误差分析）
```powershell
.\task3_object_detection\scripts\run_all.ps1
# 也可按模型分步跑（支持 --only yolov8s / faster_rcnn / detr）：
.\.venv\Scripts\python.exe task3_object_detection\scripts\run_experiments.py --skip-existing --only yolov8s --skip-eval --skip-analysis
```
- 轻量结果（`task3_object_detection/results/`）：`train/<model>/{history.csv,summary.json}`、`eval_summary.json`、`benchmark.json`、`nms_sweep.json`、`detr_query_analysis.json`、`error_analysis.json`、`qualitative_cases.json`
- 绘图数组（`outputs/task3/`）：`detr_queries/query_stats.npz`、`qualitative/scene_cases.npz`

### Task 4（语义分割、人体关键点与模型量化）
```powershell
.\task4_seg_keypoint\scripts\run_all.ps1
# 也可按子任务分步运行（--skip-seg / --skip-sam / --skip-keypoint / --skip-quantize）：
.\.venv\Scripts\python.exe task4_seg_keypoint\scripts\run_experiments.py --skip-existing --skip-sam --skip-keypoint --skip-quantize
```
- 轻量结果（`task4_seg_keypoint/results/`）：`seg/seg_results.json`、`seg/sam_results.json`、`seg/<run>/{history.csv,summary.json}`、`keypoint/keypoint_results.json`、`keypoint/<run>/{history.csv,summary.json}`、`quantization_results.json`
- 绘图数组（`outputs/task4/`）：`seg/seg_examples.npz`、`seg/sam_examples.npz`、`keypoint/kp_examples.npz`

---

## 研究报告

最终 LaTeX 编译生成的 PDF 报告（`学号_姓名_IAML 期末报告.pdf`）将在 4 道题全部实验完成后由独立流程生成并发布。
