<div align="center">

# 🔧 research

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11--3.12-blue.svg)](https://www.python.org/downloads/)

</div>

## 📖 简介

`research` 是面向多模态科研的配置驱动训练框架：通过 Hydra 组合数据、模型、任务与训练配置，完成训练、评估、预测和断点续训，并以统一数据契约与缓存机制保证实验可复现、可扩展。

## 📌 特性

- ✅ 通过 Hydra 配置切换数据集、模型、任务与训练器，无需改代码即可组织实验
- ✅ 覆盖 ETT、Weather 与 TSDBench 10 个时间序列预测任务，内置官方数据来源与切分规则
- ✅ 统一多模态数据契约与数据集融合接口，便于扩展图像、文本、表格等模态
- ✅ 离线预处理缓存支持 manifest/digest 校验与原子写入，数据配置不变时直接复用
- ✅ 支持训练、评估、预测及基于 `last` checkpoint 的完整断点续训
- ✅ 基于 Accelerate 的训练循环支持混合精度、多卡与 DataLoader 并行
- ✅ 配置、数据集、模型与任务通过 schema 与注册表解耦，便于持续新增实现

## 📁 项目结构

```text
.github/
└── workflows/code-check.yml
configs/
├── config.yaml
├── data/time_series/
│   ├── ett.yaml
│   ├── weather.yaml
│   └── tsdbench/
├── model/patchtst.yaml
├── task/forecasting.yaml
└── trainer/default.yaml
schemas/
src/
├── config/
├── core/
├── data/
│   ├── adapters/
│   ├── datasets/
│   ├── preparation/
│   ├── readers/
│   └── sources/
├── metrics/
├── models/
├── tasks/
└── training/
CLAUDE.md
LICENSE
pyproject.toml
requirements.txt
run.py
uv.lock
```

## 🔧 环境配置

### 前置要求

- Python 3.11–3.12
- [uv](https://docs.astral.sh/uv/)
- 首次使用相关数据集时需联网下载原始数据
- 可选：NVIDIA GPU 与 CUDA 环境用于 GPU 训练

### 安装

```bash
uv sync
```

## 🚀 快速开始

### 训练

```bash
uv run python run.py mode=train model=patchtst data=time_series/ett exp_name=patchtst_ett96
```

首次运行会自动准备原始数据与预处理缓存，后续运行复用缓存。

### 评估

```bash
uv run python run.py mode=eval \
  load_checkpoint_path=outputs/patchtst_ett96/<timestamp>/train/checkpoints/<ckpt>_best.pt \
  data=time_series/ett \
  exp_name=patchtst_ett96_eval
```

### 预测

```bash
uv run python run.py mode=predict \
  load_checkpoint_path=outputs/patchtst_ett96/<timestamp>/train/checkpoints/<ckpt>_best.pt \
  data=time_series/ett \
  exp_name=patchtst_ett96_predict
```

### 断点续训

```bash
uv run python run.py mode=train \
  load_checkpoint_path=outputs/patchtst_ett96/<timestamp>/train/checkpoints/<ckpt>_last.pt \
  data=time_series/ett \
  exp_name=patchtst_ett96_resume
```

### 自定义配置

实验参数通过编辑 YAML 配置完成：

- 默认数据集、模型与任务组合：修改 [configs/config.yaml](configs/config.yaml) 的 `defaults`（如将 `data` 改为 `time_series/weather` 或 `time_series/tsdbench/m5`）
- 数据窗口、归一化、batch/worker 与采样：编辑对应 [configs/data/time_series/](configs/data/time_series/) 下的 YAML（TSDBench 任务在 `configs/data/time_series/tsdbench/`）
- 模型结构：编辑 [configs/model/patchtst.yaml](configs/model/patchtst.yaml)
- 任务损失与指标：编辑 [configs/task/forecasting.yaml](configs/task/forecasting.yaml)
- 训练轮数、早停与混合精度：编辑 [configs/trainer/default.yaml](configs/trainer/default.yaml)

修改后直接运行：

```bash
uv run python run.py mode=train exp_name=patchtst_weather
```

运行日志、checkpoint 与预测结果位于 `outputs/<exp_name>/<timestamp>/`。
