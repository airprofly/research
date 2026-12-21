# CLAUDE.md

本文件是本项目的指导文档：提供 AI 操作本项目所需的背景、架构等相关信息，帮助建立整体理解，并列出必须遵守的规范。

## 背景

面向多模态科研的实验训练框架：通过 Hydra 配置驱动数据获取、预处理缓存、Dataset 构建、模型、任务与训练流程，让研究员以声明式配置组合实验，统一完成训练、评估、预测与断点续训。

核心目标：

- **可复现**：固定配置、缓存摘要、随机种子与完整 checkpoint 状态，保证实验可追溯与可恢复
- **可扩展**：数据模态、数据集适配器、模型与任务通过统一契约和注册表接入，新增实现不侵入训练主流程
- **多模态优先**：以 `ModalityKind`、`ModalitySample`、`MultimodalBatch`、`DataSpec` 与 `FusionDataset` 为通用数据契约

## Build, Test & Compile

Python 环境统一使用 uv（项目要求 Python 3.11–3.12）：

```bash
uv sync
uv run python run.py mode=train model=patchtst data=time_series/ett exp_name=patchtst_ett96
uv run python run.py mode=eval load_checkpoint_path=outputs/.../train/checkpoints/<ckpt>_best.pt data=time_series/ett
uv run python run.py mode=predict load_checkpoint_path=outputs/.../train/checkpoints/<ckpt>_best.pt data=time_series/ett
```

断点续训使用 `last` checkpoint（含模型、优化器、调度器、早停、历史指标、AMP scaler 与 RNG 状态；`best` 仅用于推理）：

```bash
uv run python run.py mode=train load_checkpoint_path=outputs/.../train/checkpoints/<ckpt>_last.pt data=time_series/ett exp_name=<resume_exp>
```

静态检查与最小验证（当前无自动化测试套件）：

```bash
uvx ruff check src/ run.py
uvx ruff format --check src/ run.py
uvx pyright --pythonpath .venv/bin/python src/ run.py
# 小样本训练冒烟可通过 Hydra 覆盖窗口配置，例如 trainer.epochs=1 data.window.max_train_samples=32
```

## Architecture

### 入口与配置

- [run.py](run.py)：统一入口，按 `mode` 执行 `fit` / `evaluate` / `_run_predict`；`load_checkpoint_path` 在 `eval`/`predict` 加载模型权重，在 `train` 作为完整状态续训起点
- 运行产物默认按 `outputs/<exp_name>/<timestamp>/<mode>/` 归档，checkpoint 与预测分别位于该运行目录的 `train/checkpoints/` 与 `predict/`
- [configs/config.yaml](configs/config.yaml)：Hydra 根配置与默认组（`data` / `model` / `task` / `trainer`）
- `configs/data/time_series/`：按数据集拆分的实验配置；TSDBench 每个任务独立配置在 `configs/data/time_series/tsdbench/`
- [src/config/](src/config/)：`Config` 聚合配置、数据/模型/任务 dataclass 与解析器、Hydra 加载与日志初始化
- `schemas/*.schema.json`：各配置分组的 JSON Schema，同步维护字段与类型

### 多模态契约

- [src/data/specs.py](src/data/specs.py)：`ModalityKind`、`ModalitySpec`、`DataSpec` 描述各模态输入/目标形状契约，模型只消费 `DataSpec` 不感知具体数据集
- [src/data/samples.py](src/data/samples.py)：`ModalitySample`（单样本）与 `MultimodalBatch`（批次），`collate_samples` 将样本堆叠为按模态索引的批次
- [src/data/base.py](src/data/base.py)：`DataSource` 统一产出 `DatasetSplits` 并提供 `inverse_transform`
- [src/data/datasets/fusion.py](src/data/datasets/fusion.py)：`FusionDataset` 按 `sample_id` 对齐多个模态数据集

### 数据管线（时间序列实现）

数据流：

```text
Source.ensure -> Reader.read -> TimeSeriesPreprocessor.prepare
-> PreparedStore.ensure(load/build/save) -> DataSource.build_splits
-> WindowDataset/FusionDataset -> collate_samples -> MultimodalBatch
```

- [src/data/sources/](src/data/sources/)：`HttpSource`、`HuggingFaceSource`（`FILES` / `DATASETS` 模式）、`source_factory.py`
- [src/data/readers/](src/data/readers/)：`FieldMapping`、`ReaderConfig`、`RawSeriesPanel`；CSV/Parquet/HDF5/HF dataset 读取集中在 [tabular.py](src/data/readers/tabular.py)，`reader_factory.py` 按 `ReaderKind` 分发
- [src/data/preparation/](src/data/preparation/)：
  - 切分规则：`RatioSplitSpec`（Weather）、`FixedSplitSpec`（ETT）、`ExplicitSplitSpec`（TSDBench `splits.csv`）
  - `TimeSeriesPreprocessor`：校验面板、解析切分位置、仅训练集拟合归一化、生成时间特征与 `TimeSeriesSpec`
  - `PreparedStore` 泛型缓存抽象 + `TimeSeriesPreparedStore`，manifest 校验 `schema_version` / `config_digest`，原子替换缓存并保留 `raw/`
- [src/data/adapters/](src/data/adapters/)：`TimeSeriesDataSource` 通用适配器；[ett.py](src/data/adapters/ett.py)、[weather.py](src/data/adapters/weather.py)、[tsdbench.py](src/data/adapters/tsdbench.py) 持有数据集固定事实（source、reader、列映射、官方切分、频率、channel mode）；实验 YAML 只保留窗口、归一化、采样等可调参数
- [src/data/datasets/window.py](src/data/datasets/window.py)：`WindowDataset` 与共享 `WindowTensors`（`ChannelMode.SINGLE` 时使用连续 `[N, T]` 布局）；[fusion.py](src/data/datasets/fusion.py) 按 `sample_id` 对齐多模态数据集

### 模型、任务与训练

- [src/models/](src/models/)：`BaseModel.forward` 契约、`MODEL_REGISTRY` / `build_model`、[PatchTST](src/models/forecasting/patchtst/model.py) 与共享 layers（patching、RevIN、Transformer、prediction head）
- [src/tasks/](src/tasks/)：`Task` 契约（`training_step` / `evaluation_step` / `predict`）、[forecasting.py](src/tasks/forecasting.py)（标准化空间 MSE/MAE，训练阶段只返回 loss 指标）、损失与指标共用 [src/metrics/](src/metrics/) 注册表
- [src/training/](src/training/)：
  - `BaseTrainer` 基于 Accelerate，管理 DataLoader、优化器/调度器、早停、checkpoint 与指标累加
  - [checkpoint.py](src/training/checkpoint.py)：`CheckpointMetadata` / `TrainingState` / `LoadedCheckpoint`，`CHECKPOINT_FORMAT_VERSION = 2`
  - [metric_accumulator.py](src/training/metric_accumulator.py)：设备端张量加权累加，epoch 结束才同步
- [src/core/registry.py](src/core/registry.py)：通用类注册表；模型/任务/数据适配器注册表由各包 `__init__.py` 显式导入实现模块，不使用包扫描
- [src/core/seed.py](src/core/seed.py)：全局随机种子与 RNG 状态捕获/恢复

## 规范

> 编写代码遵循 [style:code-style](~/.claude/commands/style/code-style.md)、日志与输出遵循 [style:log-style](~/.claude/commands/style/log-style.md) 完整流程执行——二者对所有语言通用，不得跳过任何步骤；Python 代码另按 [python:python-style](~/.claude/commands/python/python-style.md) 完整流程执行

> 需要提交时按 [git:git-add_commit_push](~/.claude/commands/git/git-add_commit_push.md) 完整流程执行——仅在用户明确要求时执行，不自动提交

> 修改数据读取、预处理缓存或 Dataset 时按 [python:datasets](~/.claude/commands/python/datasets.md) 完整流程执行

> 远端跑训练/推理时按 [ssh:remote-run-sop](~/.claude/commands/ssh/remote-run-sop.md) 完整流程执行；多主机任务池使用 `~/.claude/commands/ssh/scripts/run_task_pool.py`，支持 `--host SSH_TARGET=WORKDIR`、`--host-ready`、`--state-file` 断点续跑与远端日志

> 撰写文档时按 [style:doc-style](~/.claude/commands/style/doc-style.md)、[style:markdown-style](~/.claude/commands/style/markdown-style.md) 完整流程执行

- **多模态扩展**：新增模态遵循 `ModalityKind` / `ModalitySpec` / `ModalitySample` / `MultimodalBatch` / `DataSpec` 契约，提供对应 `DataSource` 与形状描述，并在对应 registry 显式注册；数据加载与预处理细节封装在该模态的管线实现内，不修改 Trainer、Task 与模型通用接口
- **架构演进**：新增模型、数据集、模态或任务必须通过既有扩展点接入（模型接口、Task 契约、DataSource/Adapter、Registry、数据管线），保持依赖单向与职责边界清晰，不在 Trainer 或调用侧叠加特例；出现重复模式时优先收口共享契约，避免模型和数据集增长后阅读与维护成本失控

## 偏好

- **核心原则：架构低耦合优先**：设计以高内聚、低耦合、职责边界清晰为第一优先；模型、数据集与模态持续增加时仍通过扩展点接入，避免架构劣化导致阅读与维护成本上升
- 需要重构时不做偷懒式适配：既有代码或接口不符合架构要求时，先指出根因并询问是否重构，从架构或接口层修正；不得用适配层、补丁或绕行代码迁就旧结构，避免遗留问题累积
- 代码与配置命名自注释；删除冗余配置字段、死代码与无意义的抽象层


# 本文档更新规则

> 更新 CLAUDE.md 文档规则：本文档须让 AI 在空白上下文下、不重新交代规范时只读它即可稳定产出合规输出——项目独有的规范与背景信息（如使用者身份、技术架构、文件结构、功能定位、命名与流程约定）缺失即影响理解或输出合规，须更新进来；细节部分不要写进来耗费注意力。

# 命令提示词沉淀规则

> 命令提示词沉淀规则：会话中出现的操作，只要**值得沉淀复用**便询问用户是否沉淀为新命令文件，**不必等它反复出现**——判据是留着它能省下重复试错：可形成标准操作流程（SOP）、探索出的正确路径（下次照做即复现）、可总结积累的反馈经验，均属此类；本次任务特例、每次几乎全部重新生成的内容不沉淀。不在用户执行的 command prompt 中的，认可后按 [prompt:write-prompt](~/.claude/commands/prompt/write-prompt.md) 完整流程执行，不得跳过任何步骤；本次由某 command prompt 驱动的，则由其自身 `## 迭代优化` 章节回写更新。
