# 需求说明

## 目标

维护一个可长期演进的研究仓库：通过修改配置文件（Hydra YAML）即可切换数据源与模型，完成训练、评估与预测；首个目标是完整复现 PatchTST 并在标准基准上达到论文指标。

## 使用场景

| 场景 | 操作 | 预期结果 |
| --- | --- | --- |
| 复现 PatchTST | `data=ett model=patchtst` 运行训练 | 在 ETTh1 / ETTm1 等基准上 MSE / MAE 接近论文报告值 |
| 切换数据源 | 改 `data=<name>` 或覆盖配置项 | 无需改模型与训练代码，自动按新数据集形状构建模型输入输出 |
| 切换模型 | 改 `model=<name>` | 数据管道保持不变，仅替换模型实现 |
| 预测 | 加载训练好的检查点运行预测 | 输出预测序列及指标文件到 `outputs/` |
| 后续多模态扩展 | 新增数据源 / 模型并注册 | 沿用同一训练、评估、日志链路 |

## 范围

### 首版包含

- PatchTST 模型实现：patching、channel independence、Transformer encoder、RevIN、实例归一化、可选 head。
- 时间序列长时预测数据管道：ETT 族（ETTh1 / ETTh2 / ETThm1 / ETTm2）、Weather、Electricity、Traffic 等论文标准基准；按 60/20/20 或论文比例切分，历史窗口 + 预测窗口滑窗，`x_mark` 时间特征。
- 统一配置：Hydra 组合配置 + dataclass 类型化配置（`configs/config.py`），`data` / `model` / `task` / `trainer` 按名组合，`optimizer` / `scheduler` 等小体量公共配置嵌套在根 `config.yaml`；统一入口为仓库根目录 `run.py`，按 `mode` 执行 train / eval / predict。
- 注册表机制：装饰器注册数据源与模型，配置引用注册名，新增实现无需修改调度代码。
- 自研 Trainer：基于 PyTorch + Accelerate 封装训练 / 验证 / 预测循环，支持 AMP、梯度裁剪、早停、检查点保存与恢复。
- 指标：MSE、MAE（按论文口径归一化反变换后计算）；日志与指标均以 loguru 日志输出。
- 运行产物按 `python:generate-config` 规范组织：一次运行统一时间戳目录（格式 `YYYY-MM-DD_HH-mm-ss`），日志、配置快照、预测结果与检查点均落在该目录下。

### 非目标

- 首版不实现多模态融合模型（图像 / 文本编码器）与 diffusion / VLM，仅通过 `DataSource` / `Model` / `Task` 三层抽象预留扩展点。
- 不做多机集群训练与任务提交（Slurm 等）。
- 不做推理服务 / HTTP API / Web 界面。
- 不做超参搜索（Hydra Sweep / Optuna）。
- 不写自动化测试。

## 约束

| 类别 | 约束 |
| --- | --- |
| 语言与环境 | Python，依赖与脚本统一用 `uv` 管理 |
| 训练框架 | PyTorch + Accelerate，自研 Trainer |
| 配置 | Hydra 组合配置 + dataclass（frozen）类型化配置，代码与 YAML 一一对应 |
| 日志 | loguru + `LoggerConfig`（tqdm 兼容 handler + 文件 handler，按 `retention` 清理，不压缩） |
| 设备 | 单机单卡为主，代码设备无关并兼容多卡（accelerate 多进程） |
| 实验追踪 | 仅 loguru 日志，不接 TensorBoard / W&B / MLflow，不单独写指标文件 |
| 测试范围 | 不写测试。理由：研究探索型仓库，结果正确性以论文基准指标与实验回归为准，维护测试成本高于收益；核心接口仍需类型注解与形状注释 |
| 目录 | 数据放 `data/`（不入库），产物放 `outputs/`（不入库）；输出目录与日志目录共用一次运行的时间戳，遵循 `python:generate-config` |

## 功能拆分

| 编号 | 功能项 | 优先级 | 依赖 | 现成方案可满足度 |
| --- | --- | --- | --- | --- |
| F1 | 配置体系：Hydra 组合配置 + 配置快照 + `outputs/` 隔离 | P0 | 无 | Hydra 直接满足 |
| F2 | 注册表与构建器：按配置名装配数据源与模型 | P0 | F1 | 自研轻量实现 |
| F3 | 时间序列数据管道：ETT / Weather 等基准加载、切分、缩放、滑窗、`x_mark` | P0 | F2 | 自研（参考 TSLib 口径） |
| F4 | PatchTST 模型 | P0 | F2 | 自研（参考论文与官方实现） |
| F5 | 自研 Trainer（accelerate）：训练 / 验证循环、AMP、早停、检查点 | P0 | F1–F4 | accelerate 提供设备与分布式底座 |
| F6 | 指标计算与日志记录 | P1 | F5 | 自研简单实现 |
| F7 | 预测入口：加载检查点输出预测与指标 | P1 | F5 | 自研 |
| F8 | 多模态 / 多模型族扩展点：Task 抽象、模型族目录与统一 batch / collate 契约 | P1 | F2 | 接口预留 |

## 依赖关系

- F1 → F2 → F3 / F4 → F5 → F6 → F7；F8 随 F2 的接口定型一并预留。

## 不确定项

- 论文指标对比口径：PatchTST 论文对 ETT 等数据集按不同预测长度（96 / 192 / 336 / 720）分别报告 MSE / MAE，复现验收以对应配置逐项对比，允许一定浮动（如 ±5%）。
- 各数据集原始文件需手动放置还是提供下载脚本，待接口设计阶段明确（默认提供下载脚本 + 手动放置两种）。
- RevIN 在部分基准（如 Traffic / Electricity）与消融设置中的开关，由 `model.patchtst` 配置项控制。
