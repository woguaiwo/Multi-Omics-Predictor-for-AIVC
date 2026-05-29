质量把控
    Data
        1- Data quality:
            如: 健康人 vs 病人? (病人的数据能直接用于模态填充的训练吗?)
            如: 是否为人体，还是混合了小鼠?
            潜在风险...数据集有一些额外考量? 不能直接使用?
                不同测序方案是否需要额外留意?
        2- More data? 目前暂未下载single-omic_static data
    Data Pre-Processing
        1- Raw Data to Anndata
        2- Anndata -> Annotation, Splitting..
    Database
        1- Database quality, 是否被正确使用?
    Methodology
        1- Multimodal Datasets Fusion
            CITE-seq, ATAC-seq, RNA-seq
        2- Utilizing multi
    Evaluation
        Evaluation Metric 的 Quality

工作推进
    方向1: Data Preparation
        每个数据集的独立预处理:目前工具已经实现,raw data 也已经就位; 但还未生成处理好的版本
        Data annotation 还未准备好
    方向2: 多知识库推理优化(K knowledge)
        1. 特征工程(K1)
            如何包装和提取各个数据库特征最高效?
        2. 训练优化(K2)
            高质量训练数据,比如高质量思维链? (或者就是Agent+tools推理链)
            如何系统评估推理过程的质量?
        3. 推理优化(K3)
            选通用LLM,还是生物LLM? 
            提示词怎样写? 
            能否用轻量化模型解决问题? 比如SUMMER_v2中，随机森林就已经取得了SOTA
        4. Agent 集成(K4)
            因为这些为常用数据库,包装成开源Agent tools价值肯定不小
        核心指标: 1.可解释性 2.推理准确性 （3.推理效率?）
    方向3: 多模态数据共表达模型 (MD --merge datasets)
        评估指标的制定
          对于特定细胞系，能否哪怕缺失其它模态信息，也可以自己做出有效填充?
          如何理解数据集直接都有哪些差异? 比如批次效应?
          如何把这种差异控制在合理范围之内? 
    方向4: 如何融合数值推理和知识推理? (MDK --merge datasets,knowledge base)
        1. 两类问题或许各有胜任模型
          数值推理（rna expression value） 
          和判断是否为De,或RNA表达方向变化是两类任务, 前者或许diffusion model更胜任(例X-cell), 后者或许更看重可解释性(或许LLM更胜任)
        2. 如何将预测的多模态信息, 如表观组，蛋白组，嵌入到当前的模型推理当中?
    方向5: 完备的 Evaluation Metric (E)
        例: 除了SUMMER强调的 De, Dir变化, 还可以考虑X-cell的数值评估指标 
    方向6: 其它功能的实现
        1) 基因富集分析
        2) 局部基因调控网络,总结+Visualization
        3) 反向预测,知结果，求扰动...


工作顺序:
    >1 前置准备(Richie)
        1. 先小范围解决数据问题: 只处理 Multi-Omics Perturbation, 用其中的静态+Perturb数据做训练和Evaluation
        2. Evaluation Metric 暂且沿用(SUMMER_v2)+X-AI指标

    >2 工作推进栏目分工, 质量把控栏目分工

