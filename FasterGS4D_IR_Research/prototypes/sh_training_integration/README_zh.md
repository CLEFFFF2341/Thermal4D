# 条件SH训练接线暂存

本目录是未安装的候选源码，`src/Methods/FasterGS4D` 尚未变化。manifest记录三个目标文件及替换前的Renderer SHA；ConditionalSH.py逐字节等于已通过工程检查的原型。根代理已逐行审阅SHRendering及Renderer差异，三个文件已做AST解析，尚未导入运行这套接线或训练。

新增 `RGB_SH_MODE=native/raw_bridge/conditional`，默认native，旧pickle缺字段时只兼容native。RGB训练与推理共用prepare_rgb_sh；thermal沿用原DC/动态时间基/detached rest，density只使用原生buffer。推理先应用既有scale modifier和diffuse/specular开关，再将相同有效参数传给颜色和几何路径。

active_bases=1时三个模式均保留原sh0及完整、未detach的rest张量，不做DC往返编码。这让原生backward继续提供rest的零梯度，避免独立原型的unused None改变FusedAdam计步。高阶桥接才计算DC并传empty rest；独立原型及其已保存检查不修改。

实际使用颜色方向的高阶分支仍严格拒绝非法输入，无可见性mask、epsilon或fallback。原生路径不进入该原型。该策略需在下一独立集成工程计划中固定；发生数值失败应保留并停下，不能作为RGB质量的比较结论。

下一步须验证真实native/FusedAdam的SH0计步与升阶、默认native及thermal调用保持、训练/推理开关、真实Trainer增密与恢复边界。特别是自然升阶在iteration1000，完整覆盖其颜色→几何作用至少还需要后续一步；只做600步增密检查不足。新恢复/最终渲染入口也必须核RGB mode与训练配置一致，不能假设只包含Model的final.pt携带Renderer模式。

暂存代码不构成长训资格。现有数学/原生/规模证据见[工程报告](../../reports/CONDITIONAL_SH_ENGINEERING_zh.md)，新工程执行及30k质量矩阵仍须分别固定范围与来源后开展。
