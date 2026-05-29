# Agent 核心原则(DO NOT DELETE)
1. 每当完成一个Version 迭代,或者一组大规模实验的尝试, 
   请更新 /ssddata/hjiangaz/richie/AIVC/Research/Multi-Omics_Predictor/progress/,在里面写入最新的进展报告；
   命名要求: <模块编号>_yyyymmdd_HHmm_<版本,如V1,V1.1,V2...>, 例: K_20260416_1310_V1.md ; 整个报告内容用中文写
2. 若感觉失忆或上下文压缩，立即重新阅读 progress_logs/内的最新相关版本 和 AGENTS.md。
3. 所有尝试和代码都写到 /ssddata/hjiangaz/richie/AIVC/Research/Multi-Omics_Predictor/src/里, 如果代码过多,定期合并---制作泛化,更便捷版本
4. 谨记/homes目录没有空间, 一切额外的,对空间需求的操作在/ssddata/hjiangaz/richie/AIVC/Research/Multi-Omics_Predictor/cache 里进行
6. 谨记一般任务优先用 micromamba activate richie环境; 其它任务优先检查现有 micromamba 里的其它环境能否使用
7. 谨记本服务器采用国产gpu, 状态查看采用mx-smi, 若需要下载和安装GPU 调度级资源库, 请向用户请示, 用户会准备当前GPU适配版本