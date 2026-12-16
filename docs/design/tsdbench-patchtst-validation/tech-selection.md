# 技术选型

| 需求 | 候选 | 结论 | 放弃理由 |
| --- | --- | --- | --- |
| 数据读取 | 直接复用 TSDBench 官方 `dataloader.py` | 否 | 会加载图/静态多模态与大文件，且需要把每个数据集目录拷贝成协议结构 |
| 数据读取 | 自研轻量读取 + 单任务缓存 | 是 | 仅需目标时间序列，缓存后启动快、内存可控 |
| HDF5/Parquet | `tables` + `pyarrow` | 是 | pandas.read_hdf / read_parquet 的必要后端 |
| 下载 | `huggingface_hub` / curl | curl | 远端 HF 直连超时，使用 `hf-mirror.com` + curl 重试/断点续传更稳 |
| 训练 | 现有 PatchTST、ForecastingTask、BaseTrainer | 是 | 已与官方实现对齐，无需另起训练代码 |
