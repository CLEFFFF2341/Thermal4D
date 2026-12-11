# FasterGS4D 红外监督 RGB 研究

2026-11-14 建立的独立研究仓库。代码从 `../FasterGS4D_DTG_Aligned/src` 复制，既有对齐基线保持原样。研究目标为暗光场景中的 RGB 结构恢复；不会将热伪彩图的颜色或亮度解释为温度，也不把 RGB 颜色强制拟合成热图。

使用现有本地运行环境 `../FasterGS4D_IR/.conda/nerficg/python.exe`，数据来自 `../FasterGS4D_DTG_Aligned/data/HairDryerDark`。初始点、相机、320×240 像素和最终 736/736 官方划分沿用已核验协议。

代码、配置、协议、每轮汇总及逐帧结果提交本地 Git。完整最终权重通过本地 Git LFS 纳管到 artifacts/，并保存大小和 SHA256；训练恢复点及全部渲染保存在 output/。远端尚未配置，未执行推送。

验证集只从官方训练帧抽取，算法选择完成后才运行完整官方测试。既有测试结果用于探索问题，因此最终同一场景的结果不被宣称为完全未见测试或跨场景泛化。

## 当前结果

在另外两个 DTG 场景逐场景重训后，精修 FasterGS4D＋IR 的有效训练时间比原版 DTG 少约 84%。暗部热边缘误差在 Heatingtable 上高 1.76%（配对区间跨零），在 PourHotWater 上高 17.97%（配对区间排除零）。HairDryerDark 上的局部优势未在这两个新场景复现。[泛化测试报告、正式模型与测试图](reports/generalization_20261124/RESULTS_zh.md)

在 HairDryerDark 官方 736 帧上，IR 0.1 底座经三轮 RGB 几何精修后，暗部热边缘 RGB 梯度 MAE 为 **0.01008580**。同一指标比 DTG 低 5.97%，比原 IR 底座低 1.65%，比同预算纯 RGB 精修低 0.31%。全图 PSNR 为 32.306 dB，DTG 为 32.431 dB。[完整研究总结](reports/RESEARCH_RESULTS_20261118_zh.md) · [最终五组对照、置信区间和权重](reports/native_rgb_polish_20261118/RESULTS_zh.md)

## 此前研究记录

[条件位置SH的可微工程检查已完成](reports/CONDITIONAL_SH_ENGINEERING_zh.md)：50项CPU检查、50次原生前后向及完整1499358点单帧前后向均通过。颜色梯度链与原生几何链分解一致，输入保持不变；尚未冷启动训练或得到新质量结果。训练集成前须保留SH0阶段原Adam时钟，避免把未用SH参数的None梯度与零梯度混同。旧权重直接切换的负结果保持，见[完整前向诊断](reports/sh_direction_forward_report_attempt1/FINDINGS_zh.md)。

[第11阶段固定状态IR目标替换诊断已完成](reports/PHASE11_FINAL_zh.md)：C15/C30/W15/W30及父队列82181实际退出0，恢复和输入不变通过，未保存模型。冻结汇总器独立核对3456项比较，完整逐批、逐梯度记录见[响应报告](reports/ir_target_response_summary/README_zh.md)。正确与错时IR会产生可分辨差异，但目标暗区结构误差的方向混合，不能据此声称IR一致有效或DTG胜出。首次工程并行编辑导致的拒绝及最终归档小工具字段错误均保留。

[第12阶段](reports/PROTOCOL_12_CAPACITY_TRAINING.md)预先登记的候选为IR支持的RGB误差可见贡献归因，用于高斯增密名额分配。六臂共用固定采样与144次数量日程，30k预算为41,782,659,400 Gaussian-step；全部保持正确配对的原IR参数监督，wrong仅置换容量支持图。每seed固定19项质量门槛，seed0全过才能运行seed1，不能用削弱后的新screen替代既有IR/uniform参考。

[五案例native辅助归因检查](reports/visibility_attribution_gpu_attempt1/result.json)已经实际GPU退出0，含遮挡、时空耦合、等深度及提前终止，每例两遍；输入/RNG/绑定保持，未放宽容差、未更换后端。它仅验证辅助调用的DC-adjoint，不证明长期收益或与另一RGB调用的等深度排序相同。五个容量实现文件随后按原暂存字节安装并提交ead5c0f。

[真实工程检查已完整通过](reports/CAPACITY_NATIVE_ENGINEERING_FINDINGS_zh.md)：六臂各601步、原生增密/恢复/行身份，以及固定1,499,358点状态只读辅助调用均实际退出0，原始工件7cb9584。20项恢复链和169项准备/审计CPU检查通过；十二配置、独立训练入口、实际退出/日志/LFS归档及完整结果判定器均冻结。启动metadata SHA `51692fbad3eb1517142989f98a29aae93ea3d9206853b7bc83de67c60f06c2c7` 已在347d472提交。

**第12阶段已完成并因质量失败关闭**：[全部结果、区间与资源](reports/capacity_training_seed0_review/README_zh.md)。六组30k/92帧及18个子阶段全部实际退出0；规范检查器退出0、来源不变，原19规则通过12项（主ROI 1/7、PSNR 6/6、VGG 5/6）。候选主ROI比旧IR高.672019%、比uniform高.737446%，相对二者原时间块区间均在更差侧。33个区域汇总及19条不等式的独立实现复算一致；作者已见原结果，不称盲审。完整权重本地Git LFS纳管，判定89dfb05；不运行seed1、不调固定组合救结果、没有新算法DTG胜出结论。

后续[条件位置SH被动诊断](reports/sh_direction_cpu_audit_attempt1/FINDINGS_zh.md)及[512次固定状态原生前向](reports/sh_direction_forward_report_attempt1/FINDINGS_zh.md)均已完成。24次合成GPU桥接/裁剪检查通过，两个真实历史各256次、父队列及CPU汇总实际退出0，全部raw图像LFS归档；两历史各32项经验聚合桥接通过。直接切换旧权重后MAE/MSE/主ROI池化均更差，ROI分别增加.00334844%/.00513909%，逐帧方向混合。局部像素仍有重复/桥接差异，不称严格等价；当前即时切换不获益，但不据此断言冷启动训练必然无效。没有新算法或IR特异/DTG胜出结论，尚未实现验证可训练条件梯度链。

第10阶段已登记[条件空间大小判据实验](reports/PROTOCOL_10_CONDITIONAL_SHAPE_TRAINING.md)：只替换增密和过大剪枝中的空间大小读出，保留原生分裂、优化器、损失和训练预算。原规则/新规则分别搭配RGB、正确IR、错时IR，共六组；唯一候选为新规则＋正确IR，按固定16项门槛判断。源码8513927和[真实GPU工程结果](reports/shape_topology_engineering_checks.json)084329d已提交：原raw固定状态逐位一致、两组各601步真实循环及增密、完整恢复检查通过。正式六组seed0均已完成30k和92帧评估，[终局报告](reports/PHASE10_FINAL_zh.md)确认来源审核通过后质量门槛12/16：Q正确IR主ROI不及旧IR、uniform、新raw IR和Q错时IR，固定方案关闭，无seed1/官方推进。全图护栏全部通过不能补救主指标失败；峰值分配显存约19.5 GiB也明确披露。[完整图表](reports/shape_training_seed0_presentation/README_zh.md)保留九模型与全部原区间，尚无新算法DTG胜出结论。

**历史结论：第8阶段两种二阶矩候选均未通过seed0门槛并已关闭，尚无新算法超过DTG的正式结果。** [第8阶段完整终局](reports/PHASE08_FINAL_zh.md)保留全部六模型、七项门槛及原时间块区间；sumsq通过5/7，noncancel通过6/7，均未优于uniform的主ROI，不进入seed1。下面保留第5阶段及其他历史结论。 四视图IR平均虽然通过原IR/uniform和重复首视图对照，但在最终错时IR控制中，seed1的主区域误差比错时组高约.022%，未满足预先规定的逐seed门槛。两seed全图PSNR/VGG更好不能补救主指标失败；因此不进入官方测试，也不调偏移/权重重开此候选。[完整终局与全部五组结果](reports/PHASE05_FINAL_zh.md)。下面保留各阶段历史，避免将中间通过误认为最终通过。

后续对旧04C逐视图记录的[探索性留一迁移检查](reports/observer_transfer_exploratory/INTERPRETATION.md)也没有支持直接长训observer-gate：15k的留出native损失更差，30k又不及始终联合更新。它不是新增独立验证；目前继续审查其他机制，未改动旧候选的失败标准。

[第7阶段](reports/PROTOCOL_07_MOMENT_COUPLING_DIAGNOSTIC.md)已完成共享 Adam 二阶矩交叉项的两快照、全部32个条件诊断。[完整汇总](reports/moment_coupling_summary/README_zh.md)没有显示稳定单步收益；candidate−joint的native损失全部未分辨，ROI方向混合。[独立审查](reports/MOMENT_COUPLING_REVIEW_zh.md)和[机制分析](reports/MOMENT_COUPLING_MECHANISM_zh.md)进一步说明，空间均值的微小dose调整大多被float32回写抵消，不能宣称方向改善或已排除步幅。原生恒等控制的参数/m/v/step及恢复全部通过；此前工程失败保留在[实现记录](reports/MOMENT_COUPLING_IMPLEMENTATION_zh.md)。

[第8阶段](reports/PROTOCOL_08_MOMENT_TRAINING.md)的joint_control、sumsq、noncancel三组seed0均已完成从头30k与92帧评估。[冻结判定](reports/moment_training_seed0_decision.json)及[独立复算](reports/moment_training_seed0_quality_review.json)一致：两候选均因预设质量门槛失败关闭，无seed1或调参救结果。sumsq主ROI比uniform差.044914%，VGG较旧IR恶化；noncancel主ROI比uniform差.015982%。[完整表图](reports/moment_training_seed0_presentation/README_zh.md)保留所有参考与候选，不把只优于新control算成功。noncancel首次渲染的Torch导入异常已归档，相同终态权重仅重试渲染/评估成功，没有重训。源码/配置、LFS及三组渲染/评估来源审核通过，技术异常未当作质量失败。

R1–R3均未通过冻结的全图质量门槛，尚未得到可宣称超过DTG的新算法。R1区域梯度误差减少约.595%，但全图PSNR下降.232dB且VGG恶化；R2弱引导区域误差减少约.305%、VGG改善，但全图PSNR下降.141dB；R2仅梯度项引导收益接近零。R3淡出后区域改善约.148%、全图PSNR下降.082dB，但VGG仍恶化。完整比较见 [round3_validation](reports/round3_validation.md)，自动判定见 [round3_selection](reports/round3_selection.json)，[权衡图](reports/round3_tradeoff.png)显示全部六组。

按预登记停止继续搜索该类权重/淡出超参；进入 [基线重复性与优化器响应诊断](reports/PROTOCOL_04_DIAGNOSTIC.md)，据新证据设计下一机制。训练内550对光流的 [负结果](reports/training_flow_probe/FINDINGS_zh.md) 不支持直接添加红外流教师。每项失败保留，区域或全图门槛不随结果改变。

[RGB/IR × 两个种子的基线矩阵](reports/BASELINE_MATRIX_zh.md)已完成：普通IR监督相对纯RGB的全图PSNR增益分别为+.441/+.197dB，主区域梯度误差减少.736%/.197%；seed1的主指标时间块区间包含0。这是已有底座的有限重复检查，不是新算法成果，也不能用两个种子估计稳定的训练噪声分布。

同一模型的无更新原生渲染存在少量像素差，原严格响应探针因此停止并保留失败。随后[16次零更新校准](reports/RENDER_REPEATABILITY_FINDINGS_zh.md)测得固定聚合指标波动较小；[04C重复响应协议](reports/PROTOCOL_04C_REPEATED_RESPONSE.md)据此对每个干预状态自身做重复测量，不改判旧检查，不将经验范围称为概率误差界。

04C两快照的全部响应已完成：[完整汇总](reports/optimizer_response_repeated_summary/README_zh.md)、[四联图](reports/optimizer_response_repeated_summary/response_plot.png)、[独立审查](reports/OPTIMIZER_RESPONSE_04C_REVIEW.md)。末期联合IR条件更新多数批次改善观测RGB损失，但固定区域响应混合，没有支持全局删除某参数组的证据。它仍是同一IR历史上的训练内单步诊断，不是最终重建结果。

[第5阶段](reports/PROTOCOL_05_IR_BATCH.md)检验配对IR批次平均：保持IR总权重.1，每个4RGB批次同时平均4个正确IR损失。`val_irbatch_s0`已完成从头30k，[seed0验证](reports/phase05_validation_s0.md)中PSNR比原IR提高.051683dB、VGG改善.001627877、主区域梯度误差减少.149445%，通过[四项门槛](reports/phase05_selection_s0.json)。局部改善的时间块区间仍跨0，因此只进入第二seed及对照阶段，尚未构成稳定收益或DTG胜出结论。IR观测数由30k增至120k，训练计算量差异明确披露。

第5阶段的第二seed也已完成。[seed1验证](reports/phase05_validation_s1.md)中PSNR相对原IR提高.087482dB、VGG改善.002834260、主区域误差减少约.351%；两个seed均通过[冻结的四项门槛与跨种子数据审计](reports/phase05_seeds_controls.json)。两seed的区域时间块区间仍包含0，尚未证明稳定结构收益。DTG本身已有批内多视图IR平均，见[先例核对](reports/DTG_IR_BATCH_PRIOR_ART.md)，不能把这一改动单独称为DTG没有的新原理。

重复首视图对照也已完成，两seed通过[全部原门槛及三个repeat门槛](reports/phase05_repeat_controls.json)。相对重复首视图，paired的区域误差减少约.299%/.077%，seed1区间仍跨0；seed1 PSNR略低.010946dB，VGG更好，不能称各指标全面胜出。完整表见[seed0](reports/phase05_repeat_s0.md)/[seed1](reports/phase05_repeat_s1.md)。两次独立进程异常、完整文件检查与后续成功评估均保留，训练没有重跑。已按[条件式05B协议](reports/PROTOCOL_05B_WRONG_TIME.md)通过启动前输入核验，下一步实施错时配对消融；尚无新方法官方测试结论。

两个seed的完整三组比较分别绘为[seed0权衡图](reports/phase05_seed0_tradeoff.png)和[seed1权衡图](reports/phase05_seed1_tradeoff.png)：横轴为主区域改善及原时间块区间，纵轴为全图PSNR变化，颜色只标VGG是否退化。各图按本seed独立定轴，不跨seed合并区间，也不以uniform阈值线替代相对uniform的配对比较。

第9阶段的[固定快照CPU审查](reports/conditional_shape_audit/README_zh.md)已完成：RGB/IR各5k、10k的预算内增点资格中，约7%–11%的点在raw轴与条件空间协方差的大小分类下分支不同。全部约600万primitive读出有效，输入不变，独立NumPy密度/计数复核通过。这支持检验一个通用底座假设，尚非RGB/IR画质收益；下一固定训练设计将保留原规则/新规则与RGB/正确IR/错时IR的完整对照。

## 运行

在本目录使用PowerShell。首次准备数据清单与配置可运行 `& ../FasterGS4D_IR/.conda/nerficg/python.exe -B deployment/prepare.py`。现有配置已提交，不需要重复生成。

实验队列：`& ../FasterGS4D_IR/.conda/nerficg/python.exe -B -u deployment/pipeline.py val_ir_s0 val_uniform_s0 val_thermal_s0`。先确认没有正在运行的同名队列。已完成的阶段跳过；有完整恢复点时自动恢复，恢复配置/数据哈希不同会明确拒绝。

验证比较：`& ../FasterGS4D_IR/.conda/nerficg/python.exe -B deployment/compare_results.py --runs val_ir_s0 val_uniform_s0 val_thermal_s0 --reference val_ir_s0 --block-size 4 --out reports/validation_comparison.json`。

实验协议见reports/PROTOCOL_01.md，公式与消融定义见reports/METHOD_01.md，进展及失败记录见reports/JOURNAL_zh.md。每次完成实验后，队列会提交完整指标、日志和Git LFS权重；它不会向远端推送。
