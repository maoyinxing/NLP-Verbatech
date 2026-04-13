# VADER Baseline 说明

## 1. 目的

本文件说明本项目的规则方法基线（rule-based baseline）：使用 NLTK 的 VADER 对电影评论做二分类情感判断，并作为后续预训练模型与微调模型的对照基准。

本 baseline 的定位是：
- 不训练模型
- 不做参数学习
- 在测试集上直接评估
- 提供可复现、可解释的参考下界

## 2. 数据与任务定义

- 输入数据：`dataset/processed/merged_test_clean.csv`
- 文本列：`text`
- 标签列：`label`
- 任务：二分类情感分析（`1=positive`, `0=negative`）

## 3. 方法说明（VADER）

对每条评论使用 `nltk.sentiment.vader.SentimentIntensityAnalyzer` 计算 `compound` 分数，并按以下阈值映射为预测标签：

- `compound >= 0.05` -> 预测为正面（1）
- `compound < 0.05` -> 预测为负面（0）

该策略下，VADER 的 neutral 区间会被折叠到负类，符合当前二分类任务设定。

## 4. 运行方式

本项目使用 notebook 作为 baseline 入口：

- 文件：`baseline/vader_baseline.ipynb`

直接在 Notebook 中顺序运行全部 cells 即可完成：
1. 数据读取与字段校验
2. VADER 词典检查/自动下载
3. 打分与阈值映射
4. 指标计算与结果导出

## 5. 依赖安装

最小依赖在：

- `requirements-baseline.txt`

若使用 `uv`，可安装为：

```bash
uv pip install -r requirements-baseline.txt
```

## 6. 输出文件

运行完成后会在 `results/baseline/` 生成：

- `vader_metrics.csv`：结构化指标结果
- `vader_metrics.md`：可直接复制到报告的 Markdown 表格
- `vader_predictions.csv`：逐条样本预测结果（含 `compound` 与 `pred`）

其中指标字段固定为：

- `dataset`
- `num_samples`
- `threshold`
- `accuracy`
- `precision`
- `recall`
- `f1`

## 7. 当前基线结果（merged_test）

当前已跑通一次全量测试集评估，结果如下：

| dataset | num_samples | threshold | accuracy | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- |
| merged_test | 6066 | 0.0500 | 0.6924 | 0.6493 | 0.8365 | 0.7311 |

简要解读：
- 作为零训练成本的规则基线，该结果可作为合理参考下界
- recall 较高、precision 相对偏低，说明模型偏向预测为正类
- 后续主模型（如 DistilBERT/BERT 微调）应在 accuracy/F1 上明显超过此基线

## 8. 在项目中的作用

VADER baseline 的主要价值不在于达到最优分数，而在于：

- 提供统一对照组，便于展示模型增益
- 支持误差分析（可对比 `vader_predictions.csv` 与主模型输出）
- 增强实验报告可解释性与完整性
