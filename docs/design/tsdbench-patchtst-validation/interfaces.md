# 接口设计

## 配置接口

- 新增 `TSDBenchConfig(DataConfig)`：`name: Literal["tsdbench"]`、`dataset: str`、`task: str`、`max_train_samples: int = 0`，继承 `batch_size`、`num_workers`。
- `configs/data/tsdbench.yaml` 提供默认配置组，通过 CLI 覆盖 `data.dataset`、`data.task`、`data.max_train_samples`。
- 配置 schema 增加对应字段；`checkpoint_filename` 使用 `dataset`/`task` 作为数据标识。

## 数据准备接口

`uv run python -m src.datasets.tsdbench.prepare --tasks all --workers 3 [--data-dir ./data] [--endpoint https://hf-mirror.com]`

- `--tasks`：`all` 或逗号分隔的 paper 名 / dataset 名。
- 输出：`<data_dir>/TSDBench/cache/<dataset>/<task>/values.npy` 与 `meta.json`；原始文件下载到 `<data_dir>/TSDBench/raw/`。

## DataSource 接口

- 构造时读取缓存并校验存在，设置 `DataMeta(n_vars=1, seq_len=L, pred_len=H, n_x_mark=0, n_y_mark=0, scaler=...)`。
- `build_splits()` 返回 train/val/test 三个 `Dataset`；样本字典含 `x`、`x_mark`、`y`、`y_mark`。
- `inverse_transform()` 用缓存中的全局均值和标准差还原。
- 错误语义：缓存缺失抛 `FileNotFoundError` 并提示先运行 prepare。
