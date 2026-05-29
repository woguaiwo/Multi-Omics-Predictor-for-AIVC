# Multi-Omics Predictor — 评估设计指南

> **版本**: v1.0  
> **基础**: SUMMER_v2 (`richie_experiment`) 评估体系  
> **适用范围**: 多模态基因扰动预测、跨细胞系泛化、缺失模态填充、数值表达预测

---

## 1. 核心理念：评估即防线

在 Multi-Omics Predictor 中，评估不是训练后的"加分项"，而是贯穿始终的**质量防线**。本指南以 `richie_experiment`（SUMMER_v2）的成熟实践为蓝本，将其评估体系抽象为可复用的设计原则与具体实施规范。

> **SUMMER_v2 的经验**：V6-3 的 `interaction` 特征在本地评估中 AUC 高达 0.9750，但经 zero-shot 和跨数据集验证后暴露为数据泄露。没有严格的评估设计，高指标可能是幻觉。

---

## 2. 评估指标框架

### 2.1 分类任务指标（DE / DIR）

沿用 SUMMER_v2 的复合 Score，但按任务类型拆解：

| 指标 | 公式 | 含义 | 敏感点 |
|:---|:---|:---|:---|
| **AUC** | ROC 曲线下面积 | 区分正负样本的能力 | 对类别不平衡不敏感 |
| **Brier** | mean((y_prob - y_true)²) | 概率校准质量 | 低 Brier = 概率接近真实频率 |
| **ECE** | Σ (n_bin/N) \|acc_bin - conf_bin\| | 分箱校准误差 | 低 ECE = 置信度与准确率一致 |
| **Score** | 0.6×AUC + 0.2×(1-Brier) + 0.2×(1-ECE) | **综合质量** | 兼顾区分力与校准 |

**等级划分**：

| 等级 | Score 阈值 | 含义 |
|:---:|:---:|:---|
| Diamond | ≥ 0.875 | 优秀，可直接采用 |
| Platinum | ≥ 0.850 | 良好，接近生产标准 |
| Gold | ≥ 0.825 | 可接受，需进一步优化 |
| Silver | ≥ 0.800 |  baseline 水平 |
| Bronze | < 0.800 | 不合格，需重大改进 |

> **richie_experiment 实例**：V6-1 GBDT 在 K562-de 上 AUC=0.8669, Brier=0.074, ECE=0.021, Score=0.9031（Diamond）。XGBoost 的 AUC 略高（0.850），但 Brier=0.100, ECE=0.147，Score 仅 0.861。这说明 **AUC 不是唯一指标**。

### 2.2 数值预测指标（Expression Value / X-cell 类任务）

Multi-Omics Predictor 需要预测连续值表达量，需补充以下指标：

| 指标 | 公式 | 适用场景 |
|:---|:---|:---|
| **MSE** | mean((ŷ - y)²) | 基础误差 |
| **RMSE** | √MSE | 与原始量纲一致 |
| **MAE** | mean(\|ŷ - y\|) | 对异常值鲁棒 |
| **R²** | 1 - SS_res/SS_tot | 解释方差比例 |
| **Pearson r** | corr(ŷ, y) | 线性相关性 |
| **Spearman ρ** | rank-corr(ŷ, y) | 单调相关性（对分布不敏感） |

**数值预测 vs 分类预测的关系**：

```
数值预测 (Expression)          分类预测 (DE/DIR)
      ↓                              ↓
   RMSE / R²                     AUC / Score
      ↓                              ↓
"预测表达量是否准确"         "预测是否差异表达"
      ↓                              ↓
可用于下游分析               可直接回答生物学问题
```

> **设计建议**：数值预测任务建议同时报告 **R² + Pearson r + Spearman ρ**。R² 衡量整体解释力，Spearman ρ 衡量排序正确性（对表达量排序比绝对值更重要）。

### 2.3 缺失模态填充指标

当某个模态（如 Protein）缺失，需用其他模态（如 RNA + ATAC）填充时：

| 指标 | 说明 |
|:---|:---|
| **Reconstruction MSE** | 填充值与真实值的误差 |
| **Rank Preservation** | 填充后基因排序与真实排序的 Kendall τ |
| **Differential Consistency** | 填充前后差异表达基因集合的 Jaccard 相似度 |
| **Batch Effect Control** | 填充后跨批次数据的 silhouette score |

---

## 3. 数据拆分策略

### 3.1 Zero-Shot Gene Split（强制标准）

SUMMER_v2 的核心创新。**必须在所有分类任务中采用**。

```python
def zero_shot_gene_split(data, test_ratio=0.2, seed=42):
    """
    data: list of {"pert": str, "gene": str, "label": int}
    
    1. 收集所有基因（pert + gene 的并集）
    2. 随机选 20% 作为 test_genes（unseen）
    3. train_data: pert 和 gene 都在 train_genes 中
    4. test_data: pert 或 gene 在 test_genes 中
    """
    all_genes = set(d["pert"] for d in data) | set(d["gene"] for d in data)
    rng = random.Random(seed)
    test_genes = set(rng.sample(sorted(all_genes), int(len(all_genes) * test_ratio)))
    train_genes = all_genes - test_genes
    
    train_data = [d for d in data if d["pert"] in train_genes and d["gene"] in train_genes]
    test_data = [d for d in data if d["pert"] in test_genes or d["gene"] in test_genes]
    
    return train_data, test_data, train_genes, test_genes
```

**为什么必须 zero-shot？**

| 拆分方式 | test gene 是否在 train 中 | 能否记忆基因统计 | 是否通过 |
|----------|:---:|:---|:---:|
| Random pair split | ✅ 在 | 能记忆共现模式 | ❌ |
| **Zero-shot gene split** | ❌ 不在 | 必须学通用机制 | ✅ |

> **richie_experiment 实例**：在 random split 下，V6-3 的 `interaction` 特征合法（因为 test gene 有训练统计）。但在 zero-shot 下，test gene 的 `gene_response_rate` 恒为 0，导致 feature poisoning。zero-shot 是发现这类问题的唯一方式。

### 3.2 数值任务的拆分变体

数值预测任务（如预测表达量）的拆分需额外考虑：

**变体 A：Zero-shot gene + 时间/条件划分**
```python
# 场景：预测扰动后 72h 的表达量
train_data = data[(data.gene in train_genes) & (data.time == "24h")]
test_data = data[(data.gene in test_genes) & (data.time == "72h")]
```

**变体 B：跨批次拆分**
```python
# 场景：验证批次效应控制
train_data = data[data.batch == "batch_A"]
test_data = data[data.batch == "batch_B"]
```

### 3.3 多模态填充的拆分

当评估"缺失模态填充"时，拆分策略必须确保：

1. **训练时**：模型见过完整多模态数据
2. **测试时**：故意隐藏某一模态，让模型填充
3. **评估时**：用隐藏的真实值计算 reconstruction error

```python
# 伪代码
train_data = full_multimodal_data[train_mask]
model.fit(train_data)

for modality in ["protein", "atac", "rna"]:
    test_incomplete = hide_modality(test_data, modality)
    filled = model.fill_missing(test_incomplete, modality)
    mse = MSE(filled, test_data[modality])
```

---

## 4. 泛化性验证三层体系

SUMMER_v2 的泛化性验证分为三层，Multi-Omics Predictor 应全面继承：

### Layer 1: 本地 Zero-Shot（同一数据集）

| 要求 | 标准 |
|------|------|
| 拆分 | Zero-shot gene split, 20% test |
| 种子 | 固定 seed=42 |
| 通过 | Score ≥ Diamond (0.875) |
| 数据集覆盖 | 至少 4 个独立数据集 |

> **richie_experiment 实例**：V6-1 在 K562/RPE1/Jurkat/HepG2 四个数据集上全部 Diamond。

### Layer 2: 跨数据集迁移（Cross-Dataset Transfer）

```python
# 在 A 数据集训练，B 数据集直接测试（不做 split）
model.fit(k562_train_features, k562_train_labels)
y_prob = model.predict_proba(rpe1_all_features)
metrics = evaluate(rpe1_all_labels, y_prob)
```

| 方向 | 预期难度 | SUMMER_v2 结果 | 等级 |
|------|:---:|:---:|:---:|
| K562 → Jurkat | 低（同为血液悬浮细胞） | Score 0.816 | Platinum |
| K562 → RPE1 | 中（贴壁 vs 悬浮） | Score 0.791 | Gold |
| K562 → HepG2 | 高（肝癌 vs 白血病） | Score 0.780 | Gold |

**Multi-Omics 扩展**：
- RNA-seq → CITE-seq 迁移
- 单一组学 → 多组学联合预测迁移
- 细胞系 A → 细胞系 B 的模态填充迁移

### Layer 3: 跨任务迁移（Cross-Task Transfer）

| 源任务 | 目标任务 | SUMMER_v2 状态 | 说明 |
|--------|----------|:---:|:---|
| DE (差异表达) | DIR (上调/下调) | ❌ 表现差 (~0.67) | 任务本质不同 |
| 分类 (DE) | 数值 (表达量) | 待探索 | 输出空间不同 |

**关键洞察**：并非所有任务都能互相迁移。DE 任务学习的是"是否变化"，DIR 任务学习的是"向哪个方向变化"，两者的决策边界不同。

---

## 5. 统计稳定性验证

### 5.1 Bootstrap 置信区间

```python
def bootstrap_auc(y_true, y_prob, n_bootstrap=1000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)  # 有放回抽样
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    aucs.sort()
    return np.mean(aucs), aucs[25], aucs[975]  # 95% CI
```

**报告格式**：

| 数据集 | AUC | 95% CI | Score | 95% CI |
|--------|:---:|:---|:---:|:---|
| K562-de | 0.8669 | [0.8621, 0.8715] | 0.9031 | [0.8998, 0.9063] |

> **richie_experiment 实践**：`validation_suite.py` 中实现了 100 次 bootstrap，要求 95% CI 宽度 < 0.05。

### 5.2 子集一致性

将测试集随机分成 5 个子集，分别计算指标，要求最大差异 < 0.03：

```python
accs = []
for _ in range(5):
    subset = random.sample(test_indices, len(test_indices) // 2)
    accs.append(accuracy(y_true[subset], y_pred[subset]))

assert max(accs) - min(accs) < 0.03, "子集不一致，可能存在过拟合"
```

### 5.3 交叉验证（用于超参数选择）

**注意**：CV 用于调参，但**最终报告必须使用 zero-shot split**。CV 中的 fold 可能共享基因，导致对 zero-shot 泛化性的乐观估计。

---

## 6. 特征质量诊断

### 6.1 Feature Importance 审查

```python
importances = model.feature_importances_
sorted_idx = np.argsort(importances)[::-1]

# 警告信号检查
if importances[sorted_idx[0]] > 0.5:
    warnings.warn("单一特征 dominance > 50%，可能存在 feature poisoning")
    
if importances[sorted_idx[0]] / importances[sorted_idx[1]] > 10:
    warnings.warn("Top-2 特征重要性比 > 10:1，需审查")
```

### 6.2 消融实验规范

**科学消融 = 移除特征组 + 重新训练 + 重新评估**

```python
def ablation_study(X_train, X_test, y_train, y_test, feature_groups, baseline_model):
    baseline = train_and_eval(baseline_model, X_train, X_test, y_train, y_test)
    
    results = {}
    for group_name, indices in feature_groups.items():
        X_tr = np.delete(X_train, indices, axis=1)
        X_te = np.delete(X_test, indices, axis=1)
        
        # 关键：必须重新训练！
        model = clone(baseline_model)
        metrics = train_and_eval(model, X_tr, X_te, y_train, y_test)
        
        delta = baseline['score'] - metrics['score']
        results[group_name] = {
            'delta_score': delta,
            'verdict': '核心' if delta > 0.01 else '可选' if delta > 0.001 else '可移除'
        }
    return results
```

> **richie_experiment 实例**：V4 消融发现 `gene_stats` 组 ΔScore = -0.073（核心），`pair_stats` 组 ΔScore = +0.002（可移除）。这直接指导了 V5 的精简。

### 6.3 数据泄露检测清单

| 检查项 | 方法 | 通过标准 |
|--------|------|----------|
| 特征是否用测试标签计算 | 审查特征代码 | 否 |
| 特征是否在 split 后计算 | 审查数据流 | 是（split → feature） |
| 训练/测试特征分布差异 | KS 检验 | p > 0.05 |
| 单一特征 dominance | importance < 50% | 是 |
| 移除 Top 特征后性能 | 消融实验 | 不应大幅上升 |

---

## 7. 多模态特有评估

### 7.1 模态一致性

当多个模态对同一基因对做出预测时，应检查一致性：

```python
def modality_consistency(rna_pred, protein_pred, atac_pred):
    """
    三种模态的预测应大致一致。
    严重不一致可能表明某一模态有质量问题。
    """
    preds = np.array([rna_pred, protein_pred, atac_pred])
    agreement = 1 - np.std(preds) / np.mean(preds)
    return agreement
```

### 7.2 批次效应量化

```python
from sklearn.metrics import silhouette_score

def batch_effect_score(embeddings, batch_labels):
    """
    如果批次标签的 silhouette score 很高，
    说明批次效应严重，需要校正。
    """
    return silhouette_score(embeddings, batch_labels)
```

**通过标准**：batch_effect_score < 0.1（理想情况下应接近 0）

### 7.3 缺失模态鲁棒性

```python
def test_modality_robustness(model, test_data, missing_modality):
    """
    测试当某一模态缺失时，模型性能下降多少。
    """
    # 完整模态
    full_pred = model.predict(test_data)
    full_auc = roc_auc_score(test_data.labels, full_pred)
    
    # 缺失某一模态
    incomplete = test_data.drop(missing_modality)
    incomplete_pred = model.predict(incomplete)
    incomplete_auc = roc_auc_score(test_data.labels, incomplete_pred)
    
    delta = full_auc - incomplete_auc
    return delta
```

**通过标准**：缺失单一模态时 ΔAUC < 0.03

---

## 8. 报告模板

### 8.1 单次实验报告

```markdown
## 实验报告: [实验名称]

### 配置
- 模型: [模型类型]
- 特征: [特征维度] 维
- 训练数据: [数据集名称]
- 测试数据: [数据集名称]
- 拆分方式: Zero-shot gene split (seed=42, ratio=0.2)

### 本地评估结果
| 指标 | 数值 | 95% CI | 等级 |
|------|:---:|:---|:---:|
| AUC | 0.XXXX | [X, X] | - |
| Brier | 0.XXXX | [X, X] | - |
| ECE | 0.XXXX | [X, X] | - |
| **Score** | **0.XXXX** | **[X, X]** | **Diamond/Platinum/Gold** |

### 泛化性验证
| 测试类型 | 结果 | 通过 |
|----------|:---:|:---:|
| Zero-shot (本地) | Score=X | ✅/❌ |
| Cross-dataset (A→B) | Score=X | ✅/❌ |
| Cross-task (DE→DIR) | Score=X | ✅/❌ |

### 特征质量
- Top 特征: [name] (importance=X)
- 单一 dominance: X% (警告阈值: 50%)
- 消融结果: [各组 delta]

### 结论
[通过/需改进/不合格，理由]
```

### 8.2 跨版本对比报告

```markdown
## 版本对比: V5 vs V6-1

| 数据集 | V5 AUC | V5 Score | V6-1 AUC | V6-1 Score | ΔAUC | ΔScore |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|
| K562-de | 0.8337 | 0.8821 | 0.8669 | 0.9031 | +0.033 | +0.021 |
| ... | ... | ... | ... | ... | ... | ... |

**统计显著性**: [bootstrap p-value]
**一致性**: [4/4 数据集提升]
```

---

## 9. 快速检查清单（Checklist）

在提交任何实验结果前，逐项检查：

### 数据层面
- [ ] 使用了 Zero-shot gene split（不是 random split）
- [ ] 固定了 random seed（建议 42）
- [ ] 特征在 split 后计算（没有数据泄露）
- [ ] 测试集基因 unseen（验证 test_genes ∩ train_genes = ∅）

### 指标层面
- [ ] 报告了 AUC + Brier + ECE + Score（分类任务）
- [ ] 报告了 R² + Spearman ρ（数值任务）
- [ ] 提供了 95% bootstrap CI
- [ ] 在 ≥4 个独立数据集上验证

### 泛化性层面
- [ ] 本地 zero-shot 通过
- [ ] 跨数据集迁移通过（至少一个方向）
- [ ] 跨任务迁移（如有）

### 质量层面
- [ ] 单一特征 importance < 50%
- [ ] 消融实验完成
- [ ] 负面结果已记录

---

## 10. 与 SUMMER_v2 的映射

| 本指南章节 | SUMMER_v2 对应文件/实践 |
|:---|:---|
| 2.1 分类指标 | `evaluate()` in `kg_feature_extractor_v5.py` |
| 3.1 Zero-shot split | `zero_shot_gene_split()` in `kg_feature_extractor_v5.py` |
| 4.2 跨数据集迁移 | `cross_dataset_transfer.py` |
| 5.1 Bootstrap | `validation_suite.py::check_resampling_stability()` |
| 5.2 子集一致性 | `validation_suite.py::check_subset_consistency()` |
| 6.2 消融实验 | V4 消融实验记录（`Research_Progress/` 报告） |
| 6.3 泄露检测 | V6-3 失败分析（`knowledge/06_实验记录与反思/`） |
| 8.1 报告模板 | `Report_20260419_2005_V6-1_TextFeatures.md` |

---

## 附录：代码速查

### A.1 完整 evaluate 函数（SUMMER_v2 标准）

```python
def evaluate(y_true, y_prob):
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    
    if len(np.unique(y_true)) < 2:
        return {"auc": 0.5, "brier": 0.25, "ece": 0.25, "score": 0.5}
    
    auc = roc_auc_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    
    # ECE: 10 bins
    bin_boundaries = np.linspace(0, 1, 11)
    ece = 0.0
    for i in range(10):
        mask = (y_prob >= bin_boundaries[i]) & (y_prob < bin_boundaries[i+1])
        if i == 9:
            mask = (y_prob >= bin_boundaries[i]) & (y_prob <= bin_boundaries[i+1])
        if mask.sum() == 0:
            continue
        avg_conf = y_prob[mask].mean()
        avg_acc = y_true[mask].mean()
        ece += mask.sum() * abs(avg_acc - avg_conf)
    ece /= len(y_true)
    
    score = 0.6 * auc + 0.2 * (1 - brier) + 0.2 * (1 - ece)
    
    return {
        "auc": round(auc, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "score": round(score, 4)
    }
```

### A.2 Bootstrap CI（简化版）

```python
def bootstrap_ci(y_true, y_prob, n=1000, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(set(y_true[idx])) == 2:
            aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    aucs.sort()
    return aucs[int(0.025*n)], aucs[int(0.975*n)]
```

---

> **最后更新**: 2025-04-24  
> **维护者**: Multi-Omics Predictor Team  
> **参考基线**: SUMMER_v2 `richie_experiment` (V6-1, 2026-04-19)
