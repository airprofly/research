# Research

配置驱动的研究框架：通过 Hydra 配置切换数据源、模型与任务，完成训练、评估与预测；首版复现 PatchTST 时间序列预测模型。

## 目录结构

```text
run.py               统一入口（mode=train / eval / predict）
configs/             配置包：config.py、config.yaml、logger_config.py、data/ model/ task/ trainer/
src/                 业务代码
├── core/            注册表、seed
├── datasets/        DataSource 契约与时间序列数据源
├── models/          BaseModel、layers 公共组件、forecasting/patchtst
├── tasks/           Task 契约与 forecasting 任务
├── training/        BaseTrainer、优化器工厂、检查点、早停
└── metrics/         MSE / MAE
```

## 快速开始

```bash
uv sync
uv run python run.py mode=train model=patchtst data=ett exp_name=patchtst_ett96
```

评估与预测：

```bash
uv run python run.py mode=eval load_checkpoint_path=outputs/patchtst_ett96/<timestamp>/checkpoints/<ckpt_name>_best.pt data=ett
uv run python run.py mode=predict load_checkpoint_path=outputs/patchtst_ett96/<timestamp>/checkpoints/<ckpt_name>_best.pt data=ett
```

运行产物位于 `outputs/<exp_name>/<YYYY-MM-DD_HH-mm-ss>/`，包含配置快照、日志、检查点与预测结果。
