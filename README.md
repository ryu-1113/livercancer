# 小样本 AFM 肝细胞分类实验工程

本项目使用 AFM 单次测量得到的 7 个物理力学特征，对 `THLE-2`、`HepG2`、`HCC-LM3` 三种肝细胞系进行分类。工程重点是小样本、重复测量、无数据泄露的实验流程。

## 数据格式要求

默认读取 `data/processed_cells.csv`。每行是一条 AFM observation，每个 Cell 有 10 条 observation。

必须包含：

- Cell ID 列，例如 `cell_id`
- 标签列，例如 `label`
- 7 个特征列：`height`、`roughness`、`length`、`width`、`aspect_ratio`、`adhesion`、`modulus`

如果自动列名推断失败，请在 `configs/config.yaml` 中设置：

```yaml
columns:
  cell_id: cell_id
  label: label
```

## 为什么不使用 MIL

实际部署输入是一条 7 维 AFM 单次观测，而不是一个包含 10 次观测的 bag。因此这里不使用 MIL。10 次观测被视为同一 Cell 的重复测量和训练增强，模型学习 observation-level 分类器。

## 为什么必须按 Cell 分组划分

同一 Cell 的 10 条 observation 高度相关。如果按 observation 随机划分，同一个 Cell 可能同时出现在训练集和测试集，会造成数据泄露并高估泛化性能。本工程按 Cell ID 分组划分：每类 30 个 Cell 中，24 个 Cell 训练，6 个 Cell 测试。

## Baseline 方法

- Random Forest：稳健树模型，输出特征重要性。
- SVM-RBF：适合小样本非线性边界，启用概率输出用于 cell-level 概率平均。
- XGBoost：可选依赖，优先使用 `xgboost.XGBClassifier`，缺失时跳过。
- MLP：PyTorch 小型全连接网络，输入维度 7，输出维度 3。

所有 baseline 都使用 `StandardScaler`，且只在训练集 fit，再 transform 测试集。

## SupCon 创新模型

`src/supcon/` 实现 Supervised Contrastive Learning + Classical Classifier：

1. 只使用训练 Cell 的 observation 训练 SupCon encoder。
2. 正样本为同 label observation，负样本为不同 label observation。
3. 冻结 encoder 后提取 embedding。
4. 在 embedding 上训练 SVM-RBF，并在可用时训练 XGBoost。

## Observation-Level 与 Cell-Level 评估

Observation-level 指标逐条 AFM 单次观测评估，匹配实际部署输入。

Cell-level 指标把同一 Cell 的 10 条测试 observation 聚合后评估，优先使用平均概率；无概率时使用多数投票。它反映重复测量综合判断能力，但不参与训练或参数选择。

## 如何运行

```bash
python src/run_data_check.py
python src/run_all_baselines.py
python src/supcon/train_supcon.py
python src/supcon/evaluate_supcon.py
```

## 输出文件

- `outputs/reports/data_analysis_report.md`：数据结构、列名、缺失值、类别和 Cell 检查。
- `outputs/reports/split_report.md`：按 Cell 分组划分报告。
- `outputs/metrics/*_metrics.json`：各模型 observation-level 和 cell-level 指标。
- `outputs/metrics/summary_baselines.csv`：模型指标汇总。
- `outputs/figures/`：混淆矩阵、PCA、loss 曲线、特征重要性图。
- `outputs/models/`：训练后的模型文件。

每个 baseline 和两个 SupCon 下游模型都会生成统一口径的 permutation importance，便于比较不同模型依赖的原始 AFM 特征。Random Forest 使用 TreeSHAP；其余模型使用模型无关的 permutation SHAP。树 baseline 还保留 native feature importance。`model_explainability_comparison.png` 汇总归一化 permutation importance，`model_performance_comparison.png` 汇总分类能力。

SupCon 的解释是端到端解释：从原始 7 维输入开始，依次经过仅在训练集拟合的 scaler、冻结 encoder 和下游分类器，因此可与 baseline 在相同特征语义下比较。

`outputs/reports/model_comparison_report.md` 汇总性能表、各模型前三重要特征和解释注意事项。


## 后续扩展到 VAE + SupCon

可以在 `src/supcon/` 旁新增 `src/vae_supcon/`：先用 VAE 学习 7 维 AFM 特征的低维潜变量，再在潜变量或 encoder 表征上加入 SupCon loss。注意 VAE 和 SupCon 都只能使用训练 Cell；测试 Cell 只能用于最终 transform 和评估。
