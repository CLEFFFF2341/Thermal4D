# 实验归档

保留已有实验的轻量结果记录、逐帧/逐步指标、训练日志、配置、报告、对比图和曲线，以及解释这些结果所需的源码快照。

- `reports/`：HairDryer、thermal_v2、ThermalGaussian 等分析、汇总指标、审计与图表。
- `experiments/`：各实验的指标、日志、设计记录、配置和脚本。
- `output/`：运行目录中的 JSON/JSONL、TXT、日志、配置和脚本；保留原运行目录名。
- `provenance/`：原项目说明、baseline、deployment、configs、src、scripts、环境清单和小型 backup。
- [metrics_index.csv](metrics_index.csv)：指标与文本记录的文件索引，路径相对 `E:\thermalGS`。
- `migration/`：原始文件清单、未保留文件列表、逐文件 SHA-256、Git 状态与差异、数据缺项和核验结果。

常用入口：

- [HairDryer round 11 汇总](reports/thermal_v2/round11_final.md)
- [HairDryer round 10 汇总](reports/thermal_v2/round10_final.md)
- [ThermalGaussian 结果说明](reports/thermalgaussian/independent_s0_20261110/RESULTS_zh.md)
- [ThermalGaussian 汇总表](reports/thermalgaussian/independent_s0_20261110/results.csv)
- [原 baseline 指标](provenance/deployment/RESULTS.md)

未迁移大型模型权重与训练状态（.pt/.pth/.train）、逐点诊断 NPZ 数组、输出目录的逐帧渲染、编译产物和运行锁文件。保留下来的实验记录可能引用这些旧文件；归档用于查阅结果，不是可直接恢复训练的完整工程。原始报告、配置、脚本中的旧路径保持原样以保留历史记录。
