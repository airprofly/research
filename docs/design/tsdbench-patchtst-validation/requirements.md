# 需求理解与拆分

## 目标

复现论文 *When does heterogeneous structured evidence help? A unified benchmark for structured-data modeling* 中 TSDBench 的 10 个时间序列预测任务上 PatchTST 的效果，与补充材料 Table S3 的 MAE/MSE 对比。

## 范围与非目标

- 覆盖 10 个 forecasting 任务：LargeST、M5、Store_Sales、Terra、Mosqlimate_Dengue、US_COVID_Google、ClimateSet_500km、METR-LA、SDWPF、TaxiBJ。
- 单随机种子（seed=42），每个任务训练至多 100 epoch、按验证集 MSE 早停（patience=10），报告归一化尺度 test MAE/MSE。
- PatchTST 仅使用目标变量的历史时间序列（Modality=S），不使用静态表格、图或已知未来协变量。
- 归一化采用论文口径：在每个任务训练集可见输入时间范围内拟合全局 z-score 统计量（所有节点共享），指标在归一化尺度计算。
- 非目标：复现 MLP/DLinear/多模态融合基线；三随机种子 mean±std（后续可扩展）。

## 功能拆分与优先级

1. TSDBench 数据下载与缓存准备脚本（P0，10 任务并行下载与转换）。
2. TSDBench DataSource：从缓存读取归一化序列，按论文 splits.csv 构造窗口数据集（P0）。
3. 配置接入：Hydra `data=tsdbench` 配置组、配置 dataclass 与 schema、检查点命名（P0）。
4. 远端 2 GPU 并行训练与评估脚本、实验记录与结果对比（P0）。

## 验收标准

- 冒烟训练在远端跑通。
- 10 个任务全部产出 `test mse/mae`，并汇总与论文 Table S3 PatchTST 的对比表。
- 代码通过 lint/格式/类型检查（若工具可用）。
