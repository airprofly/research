# 技术选型

## 配置管理

| 候选 | 成熟度 | 熟悉度 | 能力 | 运维 / 学习成本 | 结论 |
| --- | --- | --- | --- | --- | --- |
| Hydra + OmegaConf | 高，Meta 维护 | 研究社区常用 | 配置分组组合、命令行覆盖、多实验复用 | 中 | **选用**：满足 `data=xxx model=xxx` 切换与实验配置复用 |
| YAML + Pydantic | 高 | 高 | 强类型校验、默认值，无配置组合 | 低 | 放弃：切换分组与多实验复用需自行实现 |
| Python dataclass | 高 | 高 | IDE 补全最好 | 低 | 放弃：切换需改代码或自建注册逻辑 |

## 训练循环底座

| 候选 | 成熟度 | 可控性 | 分布式 / AMP | 适配多模态自定义逻辑 | 结论 |
| --- | --- | --- | --- | --- | --- |
| 自研 Trainer + Accelerate | Accelerate 成熟（HuggingFace 维护），Trainer 自研 | 高，循环完全可见可控 | Accelerate 负责设备、AMP、DDP、梯度累积 | 好 | **选用**：薄封装，兼顾能力与可控性 |
| PyTorch Lightning | 高 | 中，受生命周期的 hook 约束 | 完整 | 中，自定义循环需熟悉其抽象 | 放弃：抽象层重，调试成本高 |
| HuggingFace Trainer | 高 | 低 | 完整 | 差，非 LLM 任务适配别扭 | 放弃：PatchTST 通道独立与自定义损失不适配 |

## 数据管道

| 候选 | 说明 | 结论 |
| --- | --- | --- |
| 自研 Dataset + DataLoader（参考 TSLib 口径） | 按论文切分比例与归一化口径实现 | **选用**：口径与论文对齐，逻辑透明，多模态扩展自由 |
| GluonTS / 现成时序库 | 偏概率预测、封装重 | 放弃：与传统滑窗监督设置不一致 |
| HuggingFace Datasets | 适合大规模共享数据 | 放弃：时序滑窗与缩放需自写，收益低 |

## PatchTST 模型实现

| 候选 | 说明 | 结论 |
| --- | --- | --- |
| 自研复现（参考论文与官方仓库结构） | 基于 PyTorch 实现 patchify、RevIN、encoder、head | **选用**：接口统一、可读可控，便于后续消融与多模态改造 |
| 官方 PatchTST 仓库代码 | 参考实现，代码与 TSLib 耦合、配置风格不同 | 放弃直接依赖：耦合旧框架接口，难接入统一 Trainer 与注册表 |
| HuggingFace `PatchTSTForPrediction` | 现成模型，但偏通用预训练 / 微调接口，channel independence 与监督预测口径需额外适配 | 放弃：接口适配成本高于自研 |

## 指标、日志与追踪

| 项 | 选择 | 理由 |
| --- | --- | --- |
| 指标计算 | 自研 MSE / MAE | 公式简单，论文口径明确，避免额外依赖 |
| 日志 | loguru + `LoggerConfig`（tqdm 兼容 handler + 文件 handler） | 按 `python:generate-config` 规范：实时可读日志、与进度条不冲突、按 `retention` 自动清理；不引入外部追踪服务 |
| 设备与分布式 | Accelerate | 单机单卡为主，兼容多卡与 AMP |
| 输出目录 | 统一时间戳 `YYYY-MM-DD_HH-mm-ss` 同时追加到 `output_dir` 与 `log_dir` | 一次运行所有产物同目录、同一天多次运行不冲突 |

## 依赖清单（初步）

| 依赖 | 用途 |
| --- | --- |
| `torch` | 模型与训练 |
| `accelerate` | 设备、AMP、分布式 |
| `hydra-core`、`omegaconf` | 配置解析与组合 |
| `numpy`、`pandas` | 数据处理 |
| `loguru`、`tqdm` | 日志与进度条（`LoggerConfig` 依赖） |
| `python-dotenv` | `.env` 加载（`setup_config` 内） |
| `scikit-learn`（可选） | 仅当需要其指标，默认不用 |
| `pytest` 等 | 不引入（本期不写测试） |

## 放弃理由汇总

- Lightning / HF Trainer：抽象过重或不适配时序监督任务，且会限制后续多模态自定义训练流程。
- 现成时序库与 HF PatchTST：接口口径与论文实验设置不完全一致，适配成本高于自研，且不利于按研究需要做细粒度消融。
- 测试框架：本期明确不写自动化测试，记录于 `requirements.md`。
