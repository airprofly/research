# 接口设计

## 配置模块结构

按 `python:generate-config` 规范，配置代码与 YAML 同行组织在 `configs/` 包内：

| 文件 | 职责 |
| --- | --- |
| `configs/config.py` | 分层 `frozen=True` dataclass 配置类：`PathsConfig` / `OutputConfig` / `DataConfig` 子类 / `ModelConfig` 子类 / `TaskConfig` 子类 / `TrainerConfig` / `OptimizerConfig` / `SchedulerConfig` / `LoggingConfig` / `RuntimeConfig` 与聚合 `Config` |
| `configs/config.yaml` | Hydra 根配置：`defaults` 选配置组 + `_self_` 公共字段（`exp_name`、`mode`、`runtime`、`paths`、`logging`、`optimizer`、`scheduler`） |
| `configs/data/*.yaml` | 数据源配置组：`ett.yaml`、`weather.yaml` 等，字段与对应 `DataConfig` 子类一一对应 |
| `configs/model/*.yaml` | 模型配置组：`patchtst.yaml` 等，字段与对应 `ModelConfig` 子类一一对应 |
| `configs/task/*.yaml` | 任务配置组：`forecasting.yaml` 等，字段与对应 `TaskConfig` 子类一一对应，承载损失、指标口径、推理 / 采样参数 |
| `configs/trainer/default.yaml` | 训练器配置：轮数、早停、梯度裁剪、AMP 等通用训练参数 |
| `configs/logger_config.py` | `LoggerConfig(logging_config)`：配置 loguru handler 与全局异常 hook |
| `configs/__init__.py` | `setup_config(yaml_path)`、`init_subsystems(cfg)`，导入无副作用 |

配置类要点：

- 所有配置类 `@dataclass(frozen=True)`，字段名与 YAML 路径一一对应（`cfg.data.pred_len`、`cfg.model.d_model`、`cfg.logging.log_dir`）。
- 模型 / 数据 / 任务配置按具体实现建子类（`PatchTSTConfig`、`ETTConfig`、`ForecastingTaskConfig`），含 `name: Literal["patchtst"]` 等判别字段；可注册为 Hydra structured config 提供类型校验，业务侧用 `isinstance` / `match` 收窄。
- **`configs/model/<模型名>.yaml` 按参数归属划分：属于模型的参数放模型 yml**，字段集合由对应 `ModelConfig` 子类各自定义。多个模型都有同名参数（如 `d_model`、`dropout`）时，各自写进自己的模型 yml，不抽公共字段。数据形状（`seq_len` / `pred_len` / `n_vars`）、训练轮数、损失、指标、优化器、批量大小、路径与日志等归属其他配置组的参数不放模型 yml，归根 `config.yaml` 或 `data` / `task` / `trainer` / `logging` 等配置组。
- **`configs/task/<任务名>.yaml` 承载归属任务的参数**：损失、指标口径、推理 / 采样 / 生成参数；模型 yml 不写损失与指标，任务 yml 不写网络结构参数。
- **小体量且通用的配置直接写在根 `config.yaml` 的嵌套 section 里**（`paths`、`runtime`、`logging`、`optimizer`、`scheduler` 等，类似 Spring Boot 的层级配置），不单独拆配置组；只有需要按名切换的 `data` / `model` / `task` 与训练器参数 `trainer` 才用配置组。
- 路径字段命名带 `_path` 后缀，类型 `str | Path`，`__post_init__` 用 `object.__setattr__` 转 `Path`；`OutputConfig` 在 `__post_init__` 中由 `output_dir` 预解析出 `checkpoint_dir`、`prediction_dir`。
- 配置类 docstring 含 `用途` 与 `Attributes`，标点全英文。

## 配置与加载入口

`setup_config(yaml_path)` 内部顺序固定：

1. `load_dotenv(override=True)`（供 `__post_init__` 读环境变量）。
2. Hydra 组合：`initialize_config_dir(config_dir=..., version_base=None)` + `compose(config_name="config", overrides=sys.argv[1:])`，将组合结果转 dataclass 并统一时间戳。
3. `init_subsystems(cfg)`：构造 `LoggerConfig(cfg.logging)`，并把 `asdict(cfg)` 原样写入日志（敏感字段脱敏；本期无密钥字段）。
4. 返回 `cfg`。

入口层调用示例：

```python
cfg = setup_config(Path(__file__).resolve().parent.joinpath("configs", "config.yaml"))
```

- 业务函数显式接收 `cfg` 或所需字段，不读取模块级全局实例。
- Hydra 组合保留 `.hydra/` 快照，同时在运行目录落一份最终配置 `config.yaml`。

## 配置字段

`configs/config.yaml`：

```yaml
defaults:
  - data: ett
  - model: patchtst
  - task: forecasting
  - trainer: default
  - _self_

exp_name: expname
mode: train             # train | eval | predict
runtime:
  seed: 42
paths:
  data_dir: ./data
  output:
    output_dir: ./outputs
    checkpoint_name: checkpoints
    prediction_dir_name: predictions
logging:
  log_dir: ./outputs
  level: INFO
  retention: 30 days
  file_pattern: "{time:YYYY-MM-DD_HH-mm-ss}.log"
optimizer:
  name: adam
  lr: 0.0001
  weight_decay: 0.0
scheduler:
  name: step
  step_size: 50
  gamma: 0.5
```

数据配置 `configs/data/ett.yaml`（切换数据源只换 `data=`）：

```yaml
name: ett
dataset: ETTh1          # ETTh1 | ETTh2 | ETThm1 | ETTm2 | weather | electricity | traffic
data_path: ETT/ETTh1.csv
seq_len: 512
pred_len: 96
freq: h                 # 时间特征频率: h / t / w 等
target: OT
scale: true
batch_size: 128
num_workers: 0
```

模型配置 `configs/model/patchtst.yaml`（承载归属 PatchTST 的参数，对应 `PatchTSTConfig`）：

```yaml
name: patchtst
patch_len: 16
stride: 8
d_model: 128
n_heads: 16
n_layers: 3
d_ff: 256
dropout: 0.2
head_dropout: 0.0
revin: true
channel_independent: true
```

若后续新增另一模型（如 `configs/model/dlinear.yaml`），其 yml 写归属该模型的参数（如 `moving_avg`、`individual`）；与 `patchtst.yaml` 共有的 `d_model` 等参数也各写各的，互不影响。

任务配置 `configs/task/forecasting.yaml`（对应 `ForecastingTaskConfig`）：

```yaml
name: forecasting
loss: mse
metrics:
  - mse
  - mae
```

后续任务配置示例：`configs/task/diffusion.yaml`（噪声调度、timestep 采样、采样步数）、`configs/task/vlm_generation.yaml`（生成温度、最大生成长度）。

训练器配置 `configs/trainer/default.yaml`：

```yaml
epochs: 100
patience: 10
grad_clip: 1.0
amp: true
eval_metric: mse
monitor_mode: min
```

## 输出与日志目录

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `paths.output.output_dir` | `./outputs` | 输出根目录，`load_from_yaml` 拼上 `<exp_name>/<YYYY-MM-DD_HH-mm-ss>` |
| `paths.output.checkpoint_dir` | `checkpoints` | 由 `output_dir` 预解析的检查点子目录 |
| `paths.output.prediction_dir` | `predictions` | 由 `output_dir` 预解析的预测结果子目录 |
| `logging.log_dir` | `./outputs` | 日志根目录，统一时间戳拼为 `outputs/<exp_name>/<YYYY-MM-DD_HH-mm-ss>`，与输出目录同实例 |
| `logging.level` | `INFO` | loguru 日志级别 |
| `logging.retention` | `30 days` | 过期日志自动清理 |
| `logging.file_pattern` | `{time:YYYY-MM-DD_HH-mm-ss}.log` | 日志文件名，含时分秒避免同日多次运行冲突；不启用压缩 |

运行产物布局：

```text
outputs/<exp_name>/<YYYY-MM-DD_HH-mm-ss>/   # mode=train 运行目录
├── config.yaml          # 最终配置快照
├── <YYYY-MM-DD_HH-mm-ss>.log   # loguru 文件 handler 输出
├── checkpoints/         # <model>_<dataset>_seq<seq_len>_pred<pred_len>_hidden<d>_layers<l>_heads<h>_{best,last}.pt
├── eval/                # mode=eval 写入该训练目录下：config.yaml + 日志
└── predict/             # mode=predict 写入该训练目录下：config.yaml + 日志 + predictions.npy
```

日志初始化（`LoggerConfig`）：

- 先 `logger.remove()` 移除默认 stderr handler。
- 加 `tqdm.write` handler（`logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)`），避免与进度条冲突。
- 加文件 handler：路径 `log_dir / file_pattern`，`retention` 清理，`level` 过滤，`colorize=True`，不传 `compression`。
- 设置 `sys.excepthook` 将未捕获异常记录为 critical，`KeyboardInterrupt` 交回默认 hook。
- `init_subsystems` 中 `LoggerConfig` 初始化后打印 `asdict(cfg)`。

## 注册表与构建器

| 接口 | 签名 | 语义 |
| --- | --- | --- |
| 数据注册 | `@register_data("ett")` | 将数据源类注册到全局表，名字对应 `cfg.data.name` |
| 模型注册 | `@register_model("patchtst")` | 将模型类注册到全局表，名字对应 `cfg.model.name` |
| 任务注册 | `@register_task("forecasting")` | 将任务类注册到全局表，名字对应 `cfg.task.name` |
| 构建数据 | `build_data(cfg) -> DataSource` | 按 `cfg.data.name` 取类并实例化；未注册报 `KeyError` 并列出可用名 |
| 构建模型 | `build_model(cfg, meta) -> nn.Module` | 按 `cfg.model.name` 取类并传入对应 dataclass 配置与数据 `meta` |
| 构建任务 | `build_task(cfg, meta) -> Task` | 按 `cfg.task.name` 取任务类并传入任务配置与数据 `meta` |

## 数据源契约

```python
class DataMeta:
    n_vars: int  # 通道数
    seq_len: int
    pred_len: int
    freq: str
    n_x_mark: int  # 时间特征维度
    n_y_mark: int
    scaler: Scaler | None


class DataSource(ABC):
    meta: DataMeta

    @abstractmethod
    def build_splits(self) -> SplitData: ...
    @abstractmethod
    def inverse_transform(self, arr: np.ndarray) -> np.ndarray: ...
```

`SplitData` 含 `train` / `val` / `test` 三个 `Dataset` 与 `collate_fn`（默认 `default_collate`；变长 / 多模态样本由数据源自带 padding、拼接与 mask 生成）。

`Dataset.__getitem__(idx) -> dict[str, Any]` 返回样本字典（首版时序键如下）：

| 键 | 形状 | 说明 |
| --- | --- | --- |
| `x` | `[seq_len, n_vars]` | 历史观测（float32） |
| `x_mark` | `[seq_len, n_x_mark]` | 历史时间特征 |
| `y` | `[pred_len, n_vars]` | 未来目标 |
| `y_mark` | `[pred_len, n_y_mark]` | 未来时间特征 |

未来多模态数据源在此字典中追加新键（如 `pixel_values`、`input_ids`、`attention_mask` 等），键名由数据源与对应任务约定。

错误语义：

- 数据文件缺失：启动即抛 `FileNotFoundError`，消息含期望路径与下载脚本提示。
- 切分长度不足构造滑窗：抛 `ValueError`，说明数据长度、`seq_len`、`pred_len` 与所需最小长度。
- 缩放器未拟合即调用反变换：抛 `RuntimeError`。

## 模型契约

```python
class BaseModel(nn.Module, ABC):
    """Base class for all models; forward signature is task-defined."""
```

- 模型只实现自身网络结构，不强制统一 `forward` 签名；调用方式由对应任务约定：
  - 预测模型（`ForecastModel(BaseModel)`，供 `ForecastingTask` 调用）：`forward(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]`，输入至少含 `x`、`x_mark`，输出至少含 `pred`，形状 `[batch, pred_len, n_vars]`。
  - 扩散模型（`forward(x_t, t, cond)`）、VLM（`forward(input_ids, pixel_values, labels)` 与 `generate(...)`）等由各自任务约定调用，框架不限定其签名。
- 构造：`Model(model_cfg, meta)`，不得从配置之外推断数据形状；`channel_independent` 等开关由配置驱动。
- 模型只读取自己认识的 batch 键，忽略其余键，保证多模态数据源可被单模态模型安全消费。
- 可训练子集（冻结主干、LoRA / Adapter 等）通过 `requires_grad` 标记，优化器工厂按配置分参数组。

PatchTST 实现内部组件划分：`RevIN`（可开关）→ `Patchify`（`seq_len` 按 `patch_len` / `stride` 切块）→ `TransformerEncoder`（n_layers × [Attention + FFN]，输入加可学习位置编码）→ `FlattenHead`（展平 patch 维度经线性层映射到 `pred_len`）。`channel_independent=true` 时把 `(batch, seq_len, n_vars)` 变换为 `(batch * n_vars, seq_len)` 后共享权重前向。

组件归属规则：

- **跨模型公共组件放 `src/models/layers/`**：`revin.py`（RevIN）、`patching.py`（Patchify 与重叠拼接）、`attention.py` / `transformer.py`（Transformer encoder 与位置编码）、`heads.py`（FlattenHead 等预测头）、`norm.py`（公共归一化层）、后续 `embedding.py` / `projector.py` / `adapter.py`（VLM 视觉投影、LoRA 等）。这些是独立可复用的计算单元，跨模型族共享。
- **模型目录只放模型自身的结构与组装**：`src/models/forecasting/patchtst/model.py` 负责按配置拼装上述组件、实现 `channel_independent` 变换、注册 `patchtst` 到模型注册表；不重复实现公共层。
- 划分判据：被多个模型复用或可脱离模型独立测试的算子抽到 `layers/`；仅服务于单一模型结构的胶水代码留在模型目录，不提前泛化。

## 任务契约

```python
class Task(ABC):
    def __init__(self, task_cfg: TaskConfig, data_meta: DataMeta) -> None: ...

    @abstractmethod
    def training_step(self, model: nn.Module, batch: dict[str, Any]) -> StepOutput: ...

    @abstractmethod
    def evaluation_step(
        self, model: nn.Module, batch: dict[str, Any]
    ) -> StepOutput: ...

    @abstractmethod
    def predict(self, model: nn.Module, batch: dict[str, Any]) -> dict[str, Any]: ...
```

`StepOutput` 含 `loss: torch.Tensor` 与 `metrics: dict[str, float]`（标量值，epoch 末按样本加权平均）。

首版 `ForecastingTask`（注册名 `forecasting`）：

- `training_step` / `evaluation_step`：调用 `model(batch)` 取 `pred`，按 `task_cfg.loss` 计算损失，按 `task_cfg.metrics` 计算标准化空间的 MSE / MAE（调用 `data_source.inverse_transform`）。
- `predict`：调用模型前向并反归一化，返回 `{"pred": np.ndarray[N, pred_len, n_vars], "metrics": dict[str, float]}`。

后续任务扩展：

- `DiffusionTask`：任务内管理噪声调度、时间步采样，`training_step` 加噪后调用 `model(x_t, t, cond)` 计算噪声预测损失；`predict` 做迭代采样。
- `VLMGenerationTask`：任务内处理 tokenizer / labels 构造与 teacher forcing 损失，`predict` 调用 `model.generate(...)` 返回生成结果。

任务错误语义：任务读取到批次缺少其必需键时抛 `KeyError`，消息列出缺少的键与任务期望的键集合。

## Trainer 契约

```python
class BaseTrainer:
    def __init__(
        self,
        cfg: Config,
        model: nn.Module,
        data_source: DataSource,
        task: Task,
        output_dir: Path,
    ) -> None: ...
    def fit(self) -> TrainHistory: ...
```

- `fit()`：执行 train / validate 循环，调用 `task.training_step` / `task.evaluation_step` 获取损失与指标；返回历史指标，保存最优检查点 `checkpoint_dir / checkpoint_filename(cfg, "best")` 与 `checkpoint_filename(cfg, "last")`。
- `BaseTrainer` 只负责反向传播、梯度裁剪、AMP、梯度累积、优化器 / 调度器步进、设备同步、早停、检查点与日志。
- 每个 epoch 通过 loguru 输出训练 / 验证指标（loss、各指标、lr 等），不单独写指标文件。
- 早停：监控 `monitor_mode` 方向的 `eval_metric`，连续 `patience` 轮无改善即停。
- 检查点内容：`model_state_dict`、`model_name`、`model_cfg`、`task_name`、`task_cfg`、`trainer_cfg`、`data_meta`（不含数据集路径）、`epoch`、`best_metric`。
- 评估与推理不在 Trainer 内固化：`mode=eval` 循环调用 `task.evaluation_step` 聚合指标；`mode=predict` 循环调用 `task.predict` 并写出结果。

## 检查点与统一入口

检查点保存为 `torch.save` 字典，加载时按 `model_name` / `task_name` 从注册表重建模型与任务并加载 `model_state_dict`。字段缺失或名字未注册时抛 `ValueError` / `KeyError` 并说明原因。

唯一入口为仓库根目录的 `run.py`，按 `cfg.mode` 分流：

| `mode` | 行为 |
| --- | --- |
| `train` | 装配对象后 `BaseTrainer.fit()`（内含每轮 validate） |
| `eval` | 加载检查点后遍历 test 切分调用 `task.evaluation_step`，输出指标日志 |
| `predict` | 加载检查点后遍历 test 切分调用 `task.predict`，写出 `predictions.npy` |

```bash
# 训练（含每轮 validate）
uv run python run.py mode=train model=patchtst data=ett exp_name=patchtst_ett96
# 覆盖任意配置项
uv run python run.py mode=train data=ett data.pred_len=192 trainer.epochs=50
# 评估
uv run python run.py mode=eval load_checkpoint_path=outputs/patchtst_ett96/<timestamp>/checkpoints/<ckpt_name>_best.pt data=ett
# 预测
uv run python run.py mode=predict load_checkpoint_path=outputs/patchtst_ett96/<timestamp>/checkpoints/<ckpt_name>_best.pt data=ett
```

- 命令行走 Hydra `key=value` 覆盖，由 `setup_config` 内 `hydra.compose` 统一解析。
- `eval` / `predict` 时模型结构、任务配置与数据 `meta` 默认从检查点恢复，命令行可覆盖路径类参数。
- 输出目录：`outputs/<exp_name>/<YYYY-MM-DD_HH-mm-ss>/`，布局见上文。

## 多模态扩展约定

- 新增模态：实现新的 `DataSource`（自带 `collate_fn`），样本字典增加模态键；对应模型在 `src/models/<族>/` 下实现并在 `src/models/layers/` 复用公共组件。
- 新增模型族 / 训练目标：实现新的 `Task`（封装损失、指标、推理方式）并注册 `@register_task`；Trainer、日志、配置加载链路保持不变。
- 新增数据源 / 模型 / 任务时同步新增对应 `DataConfig` / `ModelConfig` / `TaskConfig` 子类与 `configs/{data,model,task}/<name>.yaml`，字段与 dataclass 一一对应；优化器 / 调度器等小体量公共配置直接扩展根 `config.yaml` 的嵌套 section。
- 指标按任务扩展，注册在 `src/metrics/`；注册表键名全局唯一，同名注册抛 `ValueError`。
