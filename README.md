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

本项目的训练数据由 **PASCAL VOC 2012** 合成而来，生成脚本位于 `dataset_generation/MakeUpDatasets.py`。
训练数据的生成分为两步：**① 下载并解压 VOC2012** → **② 运行脚本合成多聚焦图像对**。

*(The training data of this project is synthesized from **PASCAL VOC 2012**. The generation script is located at `dataset_generation/MakeUpDatasets.py`. The pipeline consists of two steps: ① download and extract VOC2012 → ② run the script to synthesize multi-focus image pairs.)*

### Step 1: 下载 PASCAL VOC 2012

官方下载地址（Official download links）：

- 训练/验证集（Training/Validation set, 约 2 GB）：
  `http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar`
- 测试集（Test set, 可选 / optional）：
  `http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOC2012test.tar`

> 说明：合成多聚焦训练数据**仅需 `VOCtrainval_11-May-2012.tar`**，测试集可不下。
> *(Note: only `VOCtrainval_11-May-2012.tar` is required to synthesize the training data.)*

解压后请保证目录结构如下（The directory structure after extraction should be）：

```text
${PROJECT_ROOT}
└── Datasets/
    └── VOCdevkit/
        └── VOC2012/
            ├── Annotations/
            ├── ImageSets/
            ├── JPEGImages/     # 合成训练数据所使用的原图 (source images)
            ├── SegmentationClass/
            ├── SegmentationObject/
            └── ...
```

常用下载/解压命令（Linux / macOS 示例，Windows 可直接用浏览器下载并解压）：

```shell
mkdir -p Datasets/VOCdevkit
cd Datasets/VOCdevkit
wget http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
tar -xvf VOCtrainval_11-May-2012.tar
cd ../..
```

> 若官方站点访问缓慢，也可从 Kaggle / 各大镜像站获取同版本的 `VOC2012`，只要保证解压后 `Datasets/VOCdevkit/VOC2012/JPEGImages` 等子目录完整即可。
> *(If the official site is slow, any mirror providing the same VOC2012 release works, as long as `Datasets/VOCdevkit/VOC2012/JPEGImages` and the other subfolders are complete.)*

### Step 2: 生成多聚焦训练数据集

确认 VOC2012 已放置到上述路径后，运行合成脚本：

*(After VOC2012 is placed as described above, run the synthesis script:)*

```shell
python dataset_generation/MakeUpDatasets.py
```

脚本会从 `Datasets/VOCdevkit/VOC2012/JPEGImages` 中读取原始图像，按多聚焦成像特性合成为**源图像对（source A / source B）+ 全聚焦参考图（ground-truth）**，并写入训练数据目录。生成的训练数据供 `train.py` 与 `dataLoader.py` 直接读取。

*(The script reads raw images from `Datasets/VOCdevkit/VOC2012/JPEGImages`, synthesizes multi-focus **source image pairs (A / B) + all-in-focus ground truth**, and writes them into the training data directory, which is directly consumed by `train.py` and `dataLoader.py`.)*

> 若脚本内的输入/输出路径与你本地目录不一致，请修改脚本顶部的路径配置（如 `VOC_ROOT`、`OUT_DIR` 等）。
> *(If the input/output paths inside the script differ from your local layout, adjust the path configuration at the top of the script, e.g. `VOC_ROOT`, `OUT_DIR`.)*

---

## 📁 File Tree (文件结构)

```text
${PROJECT_ROOT}
    ├── Datasets/Eval          # 评估与测试数据集存放目录 (Dataset directory for evaluation)
    ├── Datasets/VOCdevkit     # 原始 VOC2012 数据集解压目录 (Raw VOC2012 dataset)
    ├── dataset_generation     # 训练数据集生成脚本 (Scripts for generating training datasets)
    │   └── MakeUpDatasets.py  # 由 VOC2012 合成多聚焦训练数据 (Synthesize multi-focus training data from VOC2012)
    ├── Results                # 融合结果输出目录 (Output directory for fusion results)
    ├── readme_figs            # MD相关图片 (The folder contains the figures for the README document)
    ├── utils                  # 工具函数与辅助代码 (Utility functions and helper scripts)
    ├── xlstm_test             # 模型测试相关代码 (Testing scripts and configurations)
    ├── LICENSE                # 开源协议 (License file)
    ├── README.md              # 说明文档 (Readme documentation)
    ├── XLSTM.py               # 核心模型组件代码 (Core model components)
    ├── dataLoader.py          # 数据加载与预处理 (Data loading and preprocessing)
    ├── dwt_function.py        # 离散小波变换相关函数 (Discrete Wavelet Transform functions)
    ├── eval.py                # 图像融合主逻辑 (Main logic for image fusion)
    ├── fusionMD.py            # 核心模型组件代码 (Core model components)
    ├── network.py             # 整体网络结构定义 (Overall network architecture definition)
    ├── r1.py                  # 核心模型组件代码 (Core model components)
    └── train.py               # 网络训练脚本 (Script for network training)
```

---

## 🚀 Usage（使用方式）

- 训练数据需先按 [📦 Dataset Preparation](#-dataset-preparation数据集准备) 由 VOC2012 合成得到，再运行 `train.py`。
  *(Training data must be synthesized from VOC2012 following [📦 Dataset Preparation](#-dataset-preparation数据集准备) before running `train.py`.)*

- `Datasets/Eval` 文件夹中用于存放测试用的多聚焦数据集（如 Lytro、MFFW、MFI-WHU 等）。
  *(The `Datasets/Eval` folder is used to store the multi-focus test datasets.)*

- `Results` 文件夹用于保存模型输出的融合结果图像。
  *(The `Results` folder is used to save the fused result images output by the model.)*

- `train.py` 用于训练网络模型。
  *(Use `train.py` to train the network model.)*

- `eval.py` 用于加载训练好的权重，对不同测试数据集进行推理和融合测试。
  *(Use `eval.py` to load trained weights and perform inference and fusion testing on different test datasets.)*

```shell
# 生成训练数据集示例 (Dataset generation example)
python dataset_generation/MakeUpDatasets.py

# 训练示例 (Training example)
python train.py

# 推理测试示例 (Inference example)
python eval.py

```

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
