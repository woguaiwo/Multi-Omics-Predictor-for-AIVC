# Prompt: 实现 PerturbQA 风格的 Perturb-seq h5ad → DE/Dir 标签生成管线

## 目标
编写一个 Python 脚本/模块，输入为 Perturb-seq 的 h5ad 文件（含 CRISPRi 扰动），输出为符合 PerturbQA 论文规范的差异表达（DE）和变化方向（Dir）标签数据集。

## 输入数据规格
- 格式：AnnData h5ad（scanpy 可读）
- `.X`：原始 UMI count 矩阵（cells × genes），可以是 sparse CSR
- `.obs` 必须包含：
  - `perturbation`：字符串，标识每个细胞的扰动基因名称（non-targeting control 标记为 `NTC` 或类似）
  - `cell_line`：细胞系标识（如 K562, RPE1, HepG2, Jurkat）
- `.var` 必须包含：
  - `gene_name` 或 index：基因标识符

## 预处理流程

### 1. 归一化
对原始 count 矩阵执行：
log(TP10k + 1) = log( (count / total_counts_per_cell * 10,000) + 1 )
- 使用 scanpy 的 `sc.pp.normalize_total(target_sum=1e4)` 后接 `sc.pp.log1p()`
- 或者手动实现，确保与上述公式数学等价

### 2. 质控过滤
- 排除所有产生 ≤ 5 个 DEGs（在 p < 0.05 下）的扰动
- 但需保留 100 个随机采样的 negative controls（即 0 DEGs 的 NTC 类扰动），均匀随机采样
- 可选：过滤低表达基因（如在 < 5% 细胞中表达的基因），但论文中未明确说明，请作为参数 `filter_min_cells` 保留开关
- K562 的 NTC 细胞被下采样到 5,000（Table 4），若输入 h5ad 中 NTC 过多，请在预处理步骤中加入 `subsample_ntc: int = 5000` 参数

## DE / Dir 判定核心算法

### 3. 统计检验（必须严格遵循）
对每个扰动 p 和每个基因 g：

A. 分组
- 组 A：所有 perturbation == p 的细胞中基因 g 的表达值
- 组 B：所有 perturbation == NTC（non-targeting control）的细胞中基因 g 的表达值

B. 差异表达检验
- 使用 Wilcoxon rank-sum test（也叫 Mann-Whitney U test，`scipy.stats.mannwhitneyu`，`alternative='two-sided'`）
- 注意：论文原文写的是 "Wilcoxon signed-rank test"，但在单细胞 pseudo-bulk/群体比较场景下，实际使用的是两组独立样本的 rank-sum test。请实现为 `mannwhitneyu`。
- 对每个 (perturbation, gene) 对计算 p-value

C. 多重检验校正
- 对每个扰动内部的所有基因 p-values，执行 Benjamini-Hochberg (BH) correction
- 可使用 `statsmodels.stats.multitest.multipletests(method='fdr_bh')`

### 4. 标签定义

4.1 基础阈值（非 K562 细胞系：RPE1, HepG2, Jurkat）
- DE (is_DE = 1)：adjusted p-value < 0.01
- non-DE (is_DE = 0)：adjusted p-value > 0.1
- 模糊区：0.01 ≤ adj_p ≤ 0.1 的丢弃，不进入数据集

4.2 K562 特殊处理（双数据集交叉验证）
K562 有两批独立实验数据（genome-wide 和 essential），必须实现 cell_line == 'K562' 的特殊逻辑：
- DE (is_DE = 1)：必须在两个数据集中同时满足 adj_p < 0.05
- non-DE (is_DE = 0)：必须在两个数据集中同时满足 adj_p > 0.05（即都不是 DE）
- 实现方式：脚本应接受两个 h5ad 路径（`k562_gw_path` 和 `k562_ess_path`），分别跑完上述流程后取 (perturbation, gene) 对的交集

4.3 正负样本采样
- Positive：每个扰动取 top 20 DEGs（按 adjusted p-value 升序，若 tie 则按 log-fold change 绝对值）
- Negative：每个扰动从 non-DE 池中随机采样 100 个
- 若某扰动的 non-DE 池不足 100 个，则取全部可用

4.4 方向判定（Dir）
仅对 is_DE == 1 的样本计算：
- 计算 pseudo-bulk log-fold change：lfc = mean(perturbed_group) - mean(NTC_group)
- direction = 1（上调）if lfc > 0
- direction = 0（下调）if lfc < 0
- 注意：不使用 shrunken LFC，直接用均值差即可

## 训练/测试/验证分割

### 5. 分割策略
- 轴：按 perturbation（扰动基因）分割，不是按细胞或 (p,g) 对分割
- 比例：Train : Test = 75 : 25
- 方法：
  1. 先按每个扰动的 DEG 数量（prevalence）排序
  2. 按排序后的列表做 75:25 切分，确保训练集和测试集的 DEG 分布相似
  3. 从训练集中随机采样 10% 作为 Validation set（random_state 可控）
- 分割前需排除那 100 个 negative controls 吗？不，它们应作为普通扰动参与分割

## 输出格式

### 6.1 主输出文件
每个细胞系输出一个 Parquet/CSV（推荐 Parquet）：

| 列名 | 类型 | 说明 |
| perturbation | str | 扰动基因名 |
| gene | str | 目标基因名 |
| cell_line | str | 细胞系 |
| split | str | train / val / test |
| is_de | int {0,1} | 是否差异表达 |
| direction | int {0,1} | 0=下调, 1=上调；仅 is_de=1 时有效，is_de=0 时填 -1 或 NaN |
| p_value | float | 原始 Wilcoxon p-value |
| adj_p_value | float | BH 校正后 p-value |
| log_fold_change | float | pseudo-bulk mean difference |

### 6.2 元数据输出
输出一个 JSON，记录：
- 每个细胞系的总扰动数、总基因数
- 每个 split 的 (p,g) 对数、DE 数、Up/Down 分布
- 使用的参数（阈值、随机种子、过滤条件等）
- K562 双数据集交集比例（如可用）

## 代码架构要求

### 7.1 依赖
scanpy>=1.9, anndata, numpy, pandas, scipy, statsmodels, pyarrow（用于 parquet）, tqdm

### 7.2 接口设计
提供一个主函数/CLI：
def generate_perturbqa_labels(
    h5ad_path: str,
    cell_line: str,
    output_dir: str,
    k562_essential_h5ad: str = None,  # 仅 K562 需要
    de_threshold: float = 0.01,       # 非 K562 DE 阈值
    non_de_threshold: float = 0.1,    # 非 K562 non-DE 阈值
    k562_de_threshold: float = 0.05,  # K562 双数据集 DE 阈值
    n_top_degs: int = 20,
    n_negatives: int = 100,
    n_negative_controls: int = 100,
    test_size: float = 0.25,
    val_frac: float = 0.1,
    random_state: int = 42,
    filter_min_degs: int = 5,
    subsample_ntc: int = 5000,
) -> Dict[str, pd.DataFrame]:
    ...

### 7.3 关键约束
- 可复现：所有随机操作固定 random_state
- 内存友好：支持 sparse matrix，避免 dense 化整个矩阵
- 日志：打印每个步骤的统计信息（如 "Processing 1564 perturbations for K562..."）
- 错误处理：若某扰动的 NTC 细胞数为 0，抛出清晰错误；若某扰动总细胞数 < 10，打印警告但继续
- K562 校验：若 cell_line == 'K562' 但 k562_essential_h5ad 为 None，抛出 ValueError

## 参考公式（必须精确实现）

归一化：
c_ij = raw count of gene j in cell i
norm_ij = log( (c_ij / sum_j(c_ij)) * 10,000 + 1 )

Wilcoxon rank-sum：
H0: 扰动组与 NTC 组的基因表达分布相同
H1: 两组分布不同

BH correction：对每个扰动内部独立进行。

## 验证检查点
代码完成后，应能通过以下自检：
1. K562 的 DE 对必须是两个数据集交集 → 检查 is_de 在两个独立运行中的重叠度
2. 每个扰动的 positive 样本恰好 ≤ 20 个
3. 每个扰动的 negative 样本恰好 ≤ 100 个
4. 训练/测试/验证的扰动集合无交集
5. 输出 JSON 中的 DEG 分布与论文 Table 5 量级一致（如 K562 Test ~23k 对，其中 ~3k DE）

## 备注
- 论文中 K562 的 NTC 细胞被下采样到 5,000（Table 4），若输入 h5ad 中 NTC 过多，请在预处理步骤中加入 subsample_ntc 参数
- 基因集（K562-Set）的处理不在本 prompt 范围内，本 prompt 仅针对单基因 DE/Dir
- 论文中使用的统计方法为 Wilcoxon signed-rank test + Benjamini-Hochberg correction，但实际实现为两组独立样本的 Mann-Whitney U test（rank-sum test）