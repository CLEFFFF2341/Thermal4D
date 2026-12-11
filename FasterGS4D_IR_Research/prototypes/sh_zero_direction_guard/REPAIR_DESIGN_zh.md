# 精确零方向的原生剔除策略：最小A暂存设计

本目录仅为待审暂存，未安装到src、未修改deployment/正式配置/旧metadata，也未授权正式重启。保留原 `ConditionalSH.py` 与 `SHRendering.py` 的字节和严格函数。原正式失败、有限重现的actual1、原生visibility诊断的actual0分别保留，不能把后续工程成功覆盖原失败。

既有现场诊断固定4次forward已确认：捕获N54325，原生预处理active9865、n_instances56254，异常原索引7383的n_touched_tiles=0，输入及RNG未变。该结论仅覆盖这一现场。SH0调用避免了未定义方向，不证明原SH4图像、完整训练轨迹或任何质量等价。本修复不会把一次现场的结论缓存用于未来参数或相机。

新增 `RGB_SH_DIRECTION_POLICY` 默认 `strict`；旧对象缺字段也为strict。只有显式 `native_culled_exact_zero` 才可进入新策略。unknown policy拒绝。native模式、active_bases=1仍调用原prepare并返回原sh0/完整rest张量身份；thermal路径不变。正常高阶先调用原严格函数并直接返回，不新增颜色连接。

新策略只捕获原函数精确错误文本 `SH direction has zero or nonfinite norm`。离开异常捕获块后，不保存失败frame或失败构图。随后在no_grad下从原输入重新计算方向：raw直接使用μx；conditional重用冻结 `_conditional_position` 数学实现，不读取异常locals，也不另造SO4公式。重新求norm并要求invalid集合与“向量三分量finite且精确0、norm精确0”的集合完全相同。非零向量范数下溢、norm溢出/非有限、条件协方差错误及其他错误全部仍失败。

对这个精确零集合，调用同N/原索引的完整原生SH0额外forward：保留原geometry、opacity、当前有效scales、相机/时间/背景及完整rest，只传active1；在真实probe中lazy import并核固定native路径及SHA。按原128字节对齐布局解析第五uint[N]数组，检查实际baseptr、buffer边界、每行tile范围和sumtiles==n_instances。每个异常索引必须tiles=0；任何原生active异常立即失败，无native-SH回退、epsilon、任选方向、detach补救或primitive删除。判定不依赖最终遮挡、CPU近似深度或浮点条件中心。

**全invalid生产路径显式不支持。** 实际probe在所有行均为零方向时、调用_C前fail-closed：否则要么存在必须拒绝的active行，要么触及当前后端全空场景的零grid风险。这不是全空后端修复，不添加anchor、不删行或换实现。CPU替身可验证后述全invalid routing数学分支，不能据此声称真实全空场景支持或Adam生命周期已验证。

即使方向集合有正常行，整场也可能因其他几何/opacity条件全被剔除；本策略不声称解决这种原有后端全空边界。任何probe失败仍终止，不增加其他探测调用或修改场景来绕过。

确认异常行都被原生剔除后，仅将正常行的逐点张量子集交给原严格prepare；相机/时间保持原对象。用 `sh0.clone().index_copy(...)` 覆盖正常行DC，异常行保留原sh0，返回完整N的DC和空rest、active1。异常方向的除法从未进入返回给实际渲染的计算图；不能先算NaN再乘零或在最后where。正常行覆盖而非相加，避免sh0梯度双计；其余逐点参数仍由原高阶函数反传。

全invalid的CPU routing分支不调用原函数的空N输入，采用 `sh0 + shrest[:, :0, :].sum()`，使完整rest得到零tensor梯度；空切片和不会因巨大但有限的SH值求和溢出。mixed情形的索引反传也给excluded rest行零梯度。raw颜色本来不用temporal/scales/rotations，不人为添加这些参数的零连接。最终几何组仍由完整N的原native geometry路径连接；必须在后续真实工程核对None/zero、各组Adam m/v/step，不能把CPU路由结果称为已验证Adam。

**一批从哪里继续。** 异常发生在当前RGB槽的SH准备阶段，该槽尚未得到图像或loss，也未backward；前几个槽已累积的梯度保持。只有当前槽的正常行SH会重新求值，随后只执行一次原实际渲染/loss/backward。probe的完整额外forward在no_grad下直接调用_C，没有backward或density输出，其图像不读取/保存/评估；不重新采样，不重算先前槽，不额外step或zero_grad，不把partial state登记为恢复点。

Renderer在train和inference均传入实际有效scales/SH开关/背景及原opacity/settings。新增统计只用可序列化plain dict，累计原范数失败、exactzero事件、拒绝数、probe请求、真实native forward尝试/返回、参与probe的Gaussian数、实例数、接受事件和排除行累计。它们应由后续入口单独汇总train/render成本；额外probe是完整forward，不能隐去或仍声称每RGB观测仅一次forward。统计不等于独立监督观测计数。

CPU导入通过私有namespace装入冻结ConditionalSH/SHRendering和staged Guard，避免现有Methods.FasterGS4D包__init__主动加载Model/Renderer/Trainer；不改该包。`_probe`关键字只供CPU测试替身，生产Renderer永不传入；替身只验证routing，不提供真实visibility证据。真正native调用只存在于lazy `_native_probe`。

下一步仅可审阅与工程验证：正常路径数值/梯度、精确零剔除、active异常拒绝、非精确零异常拒绝、train/inference参数同一性、SH0身份、真实原生Adam/密度/恢复和成本记录。当前不宣称全SH图像已等价，不调整现有质量门槛，不由此继续旧正式队列。
