# 架构设计

## 架构驱动因素

- **可切换性**：改配置即可切换数据源、模型与任务，是最高优先级；层与层之间只通过契约耦合。
- **可复现性**：固定随机种子、记录完整配置快照与 Git 信息，保证同一配置结果可复现。
- **可扩展性（多模型族 / 多模态）**：首版为时序预测（PatchTST），后续承载 diffusion、VLM 等多模态模型；模态、网络结构、训练目标三类变化分别由 `DataSource` / `Model` / `Task` 承接，通用训练循环与日志链路不动。
- **轻量可控**：单机单卡为主，依赖少，研究者可读改每一层。

## 分层结构

```
┌──────────────────────────────────────────────────────────────┐
│ 入口层 run.py（仓库根目录唯一入口，按 mode 分流）              │
│   Hydra 组合配置 → 按名装配 Task / Model / DataSource → 执行  │
└──────────────────────────────────────────────────────────────┘
            │ 依赖
┌──────────────────────────────────────────────────────────────┐
│ 编排层 src/training/ BaseTrainer · checkpoint · optimizer 工厂    │
│ 任务层   src/tasks/  Task 契约与实现（预测 / 扩散 / VLM 生成）     │
│ 实验层   src/metrics/ · outputs 管理                              │
│ 基础层   src/core/ registry · config schema · seed               │
└──────────────────────────────────────────────────────────────┘
            │ 依赖接口（不依赖具体实现）
┌────────────────────────┐  ┌───────────────────────────────┐
│ 数据层 src/datasets/       │  │ 模型层 src/models/                │
│  DataSource 注册实现    │  │  BaseModel 注册实现            │
│  ts/ vision/ text/ ... │  │  layers/ · forecasting/ ·     │
│                        │  │  diffusion/ · vlm/            │
└────────────────────────┘  └───────────────────────────────┘
```

- 入口层只负责解析配置、装配对象、启动流程，不含业务逻辑。
- `BaseTrainer` 只负责所有任务通用的训练基础设施：三个执行阶段（train / validate / test）、accelerate 设备与分布式、AMP、梯度累积、梯度裁剪、优化器 / 调度器步进、早停、检查点与日志，**不感知模型族与训练目标**。
- **任务层承接各模型族的差异**：预测用 `ForecastingTask`（MSE 损失、标准化空间 MSE / MAE、单次前向预测），扩散用 `DiffusionTask`（加噪、噪声调度、噪声预测损失、迭代采样），VLM 用 `VLMGenerationTask`（teacher forcing 损失、自回归生成）。任务通过 `training_step` / `evaluation_step` / `predict` 三个钩子与模型、数据交互。
- 模型层保持纯网络结构，数据层只做数据读取与预处理；同一个模型可配不同任务（如预测 vs 微调），不同模型可复用同一任务（如所有预测模型共用 `ForecastingTask`）。
- 数据层与模型层互不依赖，分别通过注册表暴露给配置引用。

## 模块边界与目录结构

| 路径 | 职责 |
| --- | --- |
| `configs/config.py` | 分层 `frozen=True` dataclass 配置类（`Config` 聚合 `paths` / `runtime` / `trainer` / `logging` / `optimizer` / `scheduler` 与 `data` / `model` / `task` 配置、`load_from_yaml` 统一时间戳） |
| `configs/config.yaml` | Hydra 根配置：`defaults` 选 `data` / `model` / `task` 组，`_self_` 下以嵌套 section 承载 `exp_name` / `mode` / `runtime` / `paths` / `logging` / `optimizer` / `scheduler` 等小体量公共配置（类似 Spring Boot 层级结构） |
| `configs/{data,model,task}/*.yaml` | 配置组：每个数据源 / 模型 / 任务一份，字段与对应 dataclass 一一对应；训练器默认值 `configs/trainer/default.yaml` 单独一组 |
| `configs/logger_config.py` | `LoggerConfig`：loguru 初始化（tqdm handler + 文件 handler + 全局异常 hook） |
| `configs/__init__.py` | `setup_config()`（加载 `.env` → Hydra compose → CLI 覆盖 → `init_subsystems`）与 `init_subsystems()`（日志初始化 + `asdict(cfg)` 脱敏后写日志），导入无副作用 |
| `src/core/` | 注册表（数据 / 模型 / 任务）、随机种子、路径工具 |
| `src/datasets/` | `DataSource` 契约 `base.py`、缩放器 `scaler.py`、公共时序组件 `window_dataset.py` / `time_features.py` / `csv_source.py`；按数据集分子目录：`ett/`、`weather/`，后续 `vision/`、`text/`、`multimodal/` |
| `src/models/` | `BaseModel` 抽象；`layers/` 放跨模型公共组件（RevIN、Patchify、Attention、TransformerBlock、Embedding、FlattenHead、LoRA / Adapter 等）；按模型族分子目录：`forecasting/patchtst/`、后续 `diffusion/`、`vlm/` |
| `src/tasks/` | `Task` 抽象与各模型族任务实现：`forecasting.py`，后续 `diffusion.py`、`vlm_generation.py`；任务自带损失、指标口径与推理逻辑 |
| `src/training/` | 通用 `BaseTrainer`、优化器 / 调度器工厂（参数分组、冻结）、检查点、早停、EMA 等回调扩展点 |
| `src/metrics/` | 各任务指标：首版时序 MSE / MAE（标准化空间口径（对齐论文）），后续按任务扩展 |
| `run.py` | 仓库根目录唯一入口：`cfg = setup_config(...)` 后按 `mode=train / eval / predict` 分流 |
| `data/` | 原始与中间数据（gitignore） |
| `outputs/` | 运行产物（gitignore） |
| `docs/design/research-framework/` | 设计文档 |

## 核心抽象

### 统一批次契约（多模态扩展点）

数据源每个样本是 `dict[str, Any]`，键按模态 / 作用命名，值以张量为主：

- 时间序列：`x`（历史观测）、`x_mark`（历史时间特征）、`y`（未来目标）、`y_mark`（未来时间特征）。
- 图像 / 视频：`pixel_values`、`grid_thw` 等；文本：`input_ids`、`attention_mask`、`labels` 等；多模态组合按约定键扩展。
- 变长样本由数据源提供 `collate_fn`（padding、拼接、padding mask 生成），Trainer 直接使用 DataLoader 返回的 batch。

### 数据源契约

- `DataSource.build_splits() -> SplitData`，包含 `train` / `val` / `test` 三个 `Dataset`、`collate_fn` 与 `meta`（首版：`n_vars`、`seq_len`、`pred_len`、`freq`、`scalers`；其他模态按需定义）。
- 缩放器 / 归一化统计只在训练集拟合，对验证 / 测试集复用，并随数据源对象暴露反变换方法。
- 数据源实现负责读取、切分、预处理与 collate，并在数据文件缺失且声明了下载 URL 时自动下载，不感知模型与训练循环。

### 模型契约

- 模型只实现自身网络结构，继承 `nn.Module`；不强制统一 `forward` 签名，由对应任务约定如何调用（预测模型 `forward(batch) -> {"pred": ...}`；扩散模型 `forward(x_t, t, cond)`；VLM `forward(input_ids, pixel_values, labels)`）。
- 构造签名统一：`Model(model_cfg, meta)`，`meta` 提供输入输出维度或模态规格，模型不硬编码数据形状。
- `configs/model/*.yaml` 承载归属该模型的参数（多模型共有的参数各写各的，不抽公共），字段与对应 `ModelConfig` 子类一一对应。
- 模型只读取自己认识的 batch 键，忽略其余键，保证多模态数据源可被单模态模型安全消费。
- 可训练子集（冻结主干、LoRA / Adapter 等）通过 `requires_grad` 标记，优化器工厂按配置分参数组。

### 任务契约

- `Task(task_cfg, data_meta)` 由配置 `task.name` 注册构建，负责：
  - `training_step(model, batch) -> StepOutput(loss, metrics)`：一步训练怎么算损失与指标（如扩散加噪与噪声预测损失、VLM 的 token 交叉熵）。
  - `evaluation_step(model, batch) -> StepOutput`：一步评估怎么算指标（如预测任务反归一化后 MSE / MAE）。
  - `predict(model, batch) -> dict[str, Any]`：推理方式与产物（单次前向、迭代去噪、自回归生成）。
- 损失函数、噪声调度、采样器、生成策略等归属任务，配置放 `configs/task/*.yaml`；模型 yml 不写损失与指标。
- 任务只通过模型的公开方法调用网络，训练循环仍由 `BaseTrainer` 驱动。

### Trainer 契约

- `BaseTrainer(cfg, model, data_source, task, output_dir)` 固定驱动三个阶段：
  - `fit()`：train 循环 + 每轮 validate 循环 + 早停判断 + 保存最优检查点 + 日志。
  - `evaluate()`：在指定切分（默认 test）上跑评估循环，聚合任务指标。
  - `predict()` 由统一入口调用 `task.predict` 驱动 test 切分推理并写出结果。
- 通用能力：AMP、梯度累积、梯度裁剪、优化器参数分组（冻结 / 可训练子集）、EMA 等回调、检查点恢复。全部在 `BaseTrainer` 实现，任务与模型无需重复。

## 数据流

1. 入口调用 `setup_config(yaml_path)`：`load_dotenv(override=True)` → Hydra `initialize_config_dir` + `compose(config_name="config", overrides=sys.argv[1:])` 组合根配置与各配置组 → 转 dataclass → `init_subsystems(cfg)`。
2. `load_from_yaml` 生成一次运行时间戳 `YYYY-MM-DD_HH-mm-ss`，同时追加到 `paths.output.output_dir` 与 `logging.log_dir`；`init_subsystems` 初始化 `LoggerConfig`（tqdm handler + 文件 handler）并把 `asdict(cfg)` 写入日志。Hydra 的 `.hydra/` 快照保留最终组合配置，另在运行目录落一份 `config.yaml` 快照。
3. `setup_config` 之后入口设置随机种子；构建器按 `data.name` / `model.name` / `task.name` 从注册表取类，传入 dataclass 配置（及数据 `meta`）完成实例化。
4. `mode=train`：`BaseTrainer.fit()` 用 accelerate 包装模型与数据加载器，进入训练循环；每步调用 `task.training_step` 获取损失与指标，反向传播与优化器步进由基类完成。
5. epoch 末调用 `task.evaluation_step` 聚合验证指标，写入 loguru 日志。
6. 早停或达到轮数后保存最优检查点到 `checkpoint_dir`（模型权重 + 模型配置 + 任务配置 + 训练器配置 + 数据 `meta`），训练结束。
7. `mode=eval` / `mode=predict`：同一入口加载检查点、重建数据源 / 模型 / 任务，分别走评估循环（`task.evaluation_step`）或推理循环（`task.predict`），输出指标日志与 `predictions.npy`。

## 关键设计决策

| 决策 | 理由 |
| --- | --- |
| 独立 `Task` 层承接损失 / 指标 / 推理 | 模型保持纯网络、Trainer 保持通用循环；预测 / 扩散 / VLM 的差异集中在一处，同一模型可换任务，同一任务可换模型 |
| 通用循环放 `BaseTrainer`，Task 通过钩子接入 | 执行流程只有 train / validate / test 三个阶段，各模型族共用；任务只覆写每步计算与推理方式 |
| 注册表 + 配置名引用 | 新增数据源 / 模型 / 任务只需新增文件并注册，不改入口与调度代码；满足“改配置切换” |
| batch 用命名字典 + 数据源自带 `collate_fn` | 兼容时序定长张量与图像 / 文本变长批处理，多模态接入不改 Trainer 签名 |
| 模型接收 `meta` 而非读配置推断形状 | 数据与模型解耦，切换数据源自动适配 |
| 模型不强约束 `forward` 签名 | 不同模型族调用方式不同（预测前向、扩散前向、生成），由对应 Task 约定调用 |
| 数据源自持缩放器与反变换 | 反归一化逻辑跟随数据定义，指标口径一致且便于切换数据集 |
| 自研 Trainer 薄封装 accelerate | 保留 Lightning 级别的设备 / DDP / AMP 能力，同时可完全掌控训练循环与自定义任务逻辑 |
| 每次运行独立输出目录 | 产物按实验隔离，配置快照可回溯，符合实验记录习惯；输出与日志共用一次运行的时间戳 |
| 配置代码与 YAML 同包（`configs/`） | dataclass 即 Schema，`setup_config` 统一完成 `.env` → Hydra 组合 → CLI 覆盖 → 子系统初始化，入口薄且导入无副作用 |

## 质量属性

| 属性 | 设计手段 |
| --- | --- |
| 可扩展性 | 注册表、接口契约、分组配置；新增模态 / 模型族 / 训练目标只增 `DataSource` / `Model` / `Task` 实现，Trainer 与日志链路保持不变 |
| 可复现性 | 固定 seed、Hydra `.hydra/` 与 `config.yaml` 配置快照、检查点含模型 / 任务 / 训练器配置及数据 meta、`outputs/<exp_name>/<YYYY-MM-DD_HH-mm-ss>/` 时间戳隔离 |
| 可维护性 | 模块边界清晰、数据与模型零耦合、任务与训练循环分离、入口层薄 |
| 性能 | 向量化滑窗样本视图、DataLoader 多进程预取、AMP、梯度累积、编译可选 |
| 成本 | 不引入 W&B / MLflow 等外部服务，纯本地运行 |

> 首版不写自动化测试；接口契约通过类型注解与形状断言（`assert` / 启动时校验）在运行期早失败，降低错误排查成本。
