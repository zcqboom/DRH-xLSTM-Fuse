# DRH-xLSTM-Fuse
<div align="center">
    <h3>
        Official implementation of Dual-Relation Hypergraph-Guided xLSTM and Adaptive Wavelet-Domain Refinement for Multi-Focus Image Fusion
    </h3>
</div>
<br>

> This repository contains open-source code for journal peer review. Please do not plagiarize or copy, and adhere to academic ethical standards.
>
> 本仓库为期刊同行评审提供的开源代码。请勿抄袭或复制，并遵守学术道德规范。

**Status: Under Review（在投）**

---

## 🔧 Installation & Requirements

### Environment
This experiment was conducted entirely on the **RTX 3090** GPU. (本实验均在 RTX 3090 GPU 上进行)

-   **OS**: Windows
-   **CUDA** == 12.8
-   **PyTorch** == 2.9.1+cu128
-   **Python** == 3.10 

### Requirements
```txt
einops==0.8.2
networkx==3.4.2
numpy==2.5.5
opencv_contrib_python==4.13.0.92
opencv_python==4.12.0.88
scikit-image==0.0        
thop==0.1.1.post2209072238
timm==1.0.31
torch==2.9.1+cu128
torchmetrics==1.9.0
torchvision==0.24.1+cu128
tqdm==4.65.2
ultralytics_thop==2.2.4
```

**Install dependencies（安装依赖）:**
```shell
pip install -r requirements.txt
```

---

## 📦 Dataset Preparation（数据集准备）

训练数据由 **PASCAL VOC 2012** 合成，合成脚本为 `dataset_generation/MakeUpDatasets.py`。

*(The training data is synthesized from **PASCAL VOC 2012** using `dataset_generation/MakeUpDatasets.py`.)*

### Step 1: 下载并解压 VOC2012

官方下载地址（Official download link）：

- `http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar`

在**项目根目录**执行（Run at the **project root**）：

```shell
wget http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
tar -xvf VOCtrainval_11-May-2012.tar
```

解压后目录结构（Directory structure after extraction）：

```text
${PROJECT_ROOT}
└── VOCdevkit/
    └── VOC2012/
        ├── JPEGImages/
        ├── SegmentationObject/
        └── ...
```

### Step 2: 生成多聚焦数据集

在项目根目录执行（Run from the project root）：

```shell
python dataset_generation/MakeUpDatasets.py
```

默认处理全部图像，输出到 `MFFdatasets/`：

```text
${PROJECT_ROOT}
└── MFFdatasets/
    ├── train/
    │   ├── sourceA/
    │   ├── sourceB/
    │   ├── decisionmap/
    │   └── groundtruth/
    └── validate/
        ├── sourceA/
        ├── sourceB/
        ├── decisionmap/
        └── groundtruth/
```

生成的 `MFFdatasets` 供 `train.py` 与 `dataLoader.py` 直接读取。

*(The generated `MFFdatasets` is directly consumed by `train.py` and `dataLoader.py`.)*

> 说明：脚本中 `data_root = 'VOCdevkit/VOC2012'` 为相对路径，因此必须在项目根目录运行；`--sp`/`--ep` 可选，`--ep 0`（默认）表示处理全部图像。
> *(Note: the script uses the relative path `data_root = 'VOCdevkit/VOC2012'`, so it must be run from the project root; `--sp`/`--ep` are optional, and `--ep 0` (default) means process all images.)*

---

## 📁 File Tree (文件结构)

```text
${PROJECT_ROOT}
    ├── Datasets/Eval                  # 评估与测试数据集存放目录 (Dataset directory for evaluation)
    ├── dataset_generation             # 训练数据集生成脚本 (Scripts for generating training datasets)
    │   └── MakeUpDatasets.py          # 由 VOC2012 合成多聚焦训练数据 (Synthesize multi-focus training data from VOC2012)
    ├── model_performance_analysis     # 模型性能分析脚本 (Model performance analysis scripts)
    │   ├── hypergraph_runtime_benchmark.py
    │   └── plot_runtime_improved.py
    ├── pre-trained weights            # 预训练权重 (Pre-trained weights)
    │   └── best_network_be.pth        # 最终模型权重 (Final model weights)
    ├── MFFdatasets                    # 合成得到的多聚焦训练/验证数据 (Generated multi-focus train/validate data)
    ├── Results                        # 融合结果输出目录 (Output directory for fusion results)
    ├── readme_figs                    # MD相关图片 (The folder contains the figures for the README document)
    ├── utils                          # 工具函数与辅助代码 (Utility functions and helper scripts)
    ├── VOCdevkit                      # 原始 VOC2012 数据集解压目录 (Raw VOC2012 dataset)
    ├── xlstm_test                     # 模型测试相关代码 (Testing scripts and configurations)
    ├── LICENSE                        # 开源协议 (License file)
    ├── README.md                      # 说明文档 (Readme documentation)
    ├── XLSTM.py                       # 核心模型组件代码 (Core model components)
    ├── dataLoader.py                  # 数据加载与预处理 (Data loading and preprocessing)
    ├── dwt_function.py                # 离散小波变换相关函数 (Discrete Wavelet Transform functions)
    ├── eval.py                        # 图像融合主逻辑 (Main logic for image fusion)
    ├── fusionMD.py                    # 核心模型组件代码 (Core model components)
    ├── network.py                     # 整体网络结构定义 (Overall network architecture definition)
    ├── r1.py                          # 核心模型组件代码 (Core model components)
    └── train.py                       # 网络训练脚本 (Script for network training)
```

---

## 🚀 Usage（使用方式）

- 训练数据需先按 [📦 Dataset Preparation](#-dataset-preparation数据集准备) 由 VOC2012 合成得到，再运行 `train.py`。
  *(Training data must be synthesized from VOC2012 following [📦 Dataset Preparation](#-dataset-preparation数据集准备) before running `train.py`.)*

- `Datasets/Eval` 文件夹中用于存放测试用的多聚焦数据集（如 Lytro、MFFW、MFI-WHU 等）。
  *(The `Datasets/Eval` folder is used to store the multi-focus test datasets.)*

- `Results` 文件夹用于保存模型输出的融合结果图像。
  *(The `Results` folder is used to save the fused result images output by the model.)*

- `pre-trained weights/best_network_be.pth` 为最终模型权重，供 `eval.py` 与性能分析脚本加载。
  *(The final model weights are located at `pre-trained weights/best_network_be.pth`, used by `eval.py` and the performance analysis scripts.)*

- `train.py` 用于训练网络模型。
  *(Use `train.py` to train the network model.)*

- `eval.py` 用于加载训练好的权重，对不同测试数据集进行推理和融合测试。
  *(Use `eval.py` to load trained weights and perform inference and fusion testing on different test datasets.)*

```shell
# 生成训练数据集（默认全部生成）(Dataset generation, all images by default)
python dataset_generation/MakeUpDatasets.py

# 训练示例 (Training example)
python train.py

# 推理测试示例 (Inference example)
python eval.py
```

---

## ⏱️ Model Performance Analysis（模型性能分析）

`model_performance_analysis/` 目录提供可复现的效率评测脚本：

- `hypergraph_runtime_benchmark.py`：对推理过程进行阶段级运行时间统计（超图构建、图遍历、其余神经网络推理、重建），并在不同输入分辨率下测量运行时间随超图规模的变化，同时记录 FLOPs 与显存占用。
- `plot_runtime_improved.py`：读取基准测试输出，绘制论文中的效率分析图。

*(The `model_performance_analysis/` folder provides reproducible efficiency evaluation scripts: `hypergraph_runtime_benchmark.py` for stage-wise runtime profiling and scaling tests, and `plot_runtime_improved.py` for rendering the efficiency figures used in the paper.)*

### 运行基准测试（Run the benchmark）

在项目根目录执行（Run from the project root）：

```shell
python model_performance_analysis/hypergraph_runtime_benchmark.py \
    --weights "pre-trained weights/best_network_be.pth" \
    --data-root Datasets/Eval \
    --dataset-names Lytro \
    --output-dir runtime_results \
    --scaling
```

- `--dataset-names` 可指定多个数据集（如 `Lytro MFFW MFI`）。
- `--max-pairs` 可用于快速测试。
- `--scaling` 启用输入分辨率缩放测试，测量运行时间随超图规模的变化。
- 详细参数可通过 `--help` 查看。

### 绘制效率分析图（Plot the efficiency figure）

```shell
python model_performance_analysis/plot_runtime_improved.py \
    --table runtime_results_v2/runtime_summary.csv \
    --scaling runtime_results_v2/scaling_summary.csv \
    --metadata runtime_results_v2/experiment_metadata.json \
    --out reviewer_runtime_improved
```

输出 `reviewer_runtime_improved.png` 与 `reviewer_runtime_improved.pdf`。

---

## 🖼️ Network Architecture

<div align="center">
  <img alt="Network" src="readme_figs/1.jpg" style="width: 100%; height: auto;" />
  <img alt="Network" src="readme_figs/2.jpg" style="width: 100%; height: auto;" />
</div>

---

## 📊 Results

<div align="center">
  <img alt="Result 1" src="readme_figs/7.jpg" style="width: 100%; height: auto;" />
  <br>
  <img alt="Result 2" src="readme_figs/8.jpg" style="width: 100%; height: auto;" />
</div>
