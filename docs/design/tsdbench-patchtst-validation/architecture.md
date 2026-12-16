# 架构设计

## 模块边界

```text
src/datasets/tsdbench/
├── __init__.py      注册 TSDBenchDataSource
├── prepare.py       下载 HF/镜像原始文件 → 归一化矩阵缓存 + meta.json
└── datasource.py    TSDBenchDataSource + 窗口 Dataset
```

数据流：HF TSDBench → `prepare.py` → `data/TSDBench/cache/<dataset>/<task>/values.npy + meta.json` → `TSDBenchDataSource` → 现有 `ForecastingTask` / `PatchTST` / `BaseTrainer`。

## 数据模型

缓存目录字段：

| 文件 | 内容 |
| --- | --- |
| `values.npy` | float32 归一化矩阵，形状 `[n_nodes, n_times]` |
| `meta.json` | dataset/task、`seq_len`、`pred_len`、`n_nodes`、`n_times`、各 split 有效位置与计数、全局均值/标准差 |

DataSource 输出标准 batch：每项为一条节点序列窗口 `x [lookback, 1]`、`y [horizon, 1]`，collate 后为 `[B, L, 1]`，直接复用现有 PatchTST（`n_vars=1`）与训练循环。

## 关键设计

- PatchTST 通道独立：节点序列等价于独立样本，训练 batch 以“节点序列窗口”为样本单位。
- 大训练集（数百万窗口）通过 `max_train_samples` 做有放回随机采样定义每个 epoch，避免单 epoch 遍历千万窗口；验证/测试仍覆盖全部有效窗口。
- 并行：M2 两张 GPU 各绑定一条任务队列，数据准备阶段多线程并发下载/转换。
