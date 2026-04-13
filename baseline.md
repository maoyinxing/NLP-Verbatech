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

该策略下，VADER 的 neutral 区间（-0.05 ~ 0.05）会被折叠到负类，符合当前二分类任务设定。

notebook 中还包含阈值敏感性实验（详见第 7 节），对 `-0.05, 0.00, 0.05, 0.10, 0.20` 五个阈值分别计算指标。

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

- `vader_metrics.csv`：主阈值（0.05）结构化指标结果
- `vader_metrics.md`：可直接复制到报告的 Markdown 表格
- `vader_predictions.csv`：逐条样本预测结果（含 `compound` 与 `pred`）
- `vader_threshold_sensitivity.csv`：五个阈值下的指标对比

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

## 8. 阈值敏感性分析

对同一测试集使用不同阈值，验证阈值选取对指标的影响：

| threshold | accuracy | precision | recall | f1 |
| --- | --- | --- | --- | --- |
| -0.05 | 0.6856 | 0.6370 | 0.8632 | 0.7330 |
| 0.00 | 0.6853 | 0.6374 | 0.8595 | 0.7320 |
| 0.05 | 0.6924 | 0.6493 | 0.8365 | 0.7311 |
| 0.10 | 0.6950 | 0.6531 | 0.8318 | 0.7317 |
| 0.20 | 0.6980 | 0.6593 | 0.8193 | 0.7307 |

观察：
- F1 在五个阈值下变化极小（0.7307 ~ 0.7330），说明 VADER 在本数据集上对阈值不敏感
- 阈值越低，recall 越高、precision 越低（更多样本被判为正类）
- 阈值越高，precision 上升、recall 下降，但 accuracy 略有提升
- 这一结果表明 VADER 的性能瓶颈不在阈值选取，而在于方法本身的表达能力上限

## 9. 在项目中的作用

VADER baseline 的主要价值不在于达到最优分数，而在于：

- 提供统一对照组，便于展示模型增益
- 支持误差分析（可对比 `vader_predictions.csv` 与主模型输出）
- 增强实验报告可解释性与完整性
