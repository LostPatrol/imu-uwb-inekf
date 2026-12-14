# 优先权与最强反对意见

2026-12-15。检索公开论文、官方征稿和预印本，沿用 [传播及捕获](../basin_audit/prior_art.md)、[非线性统计](../group_moments/prior_art.md) 两轮查新。本轮追加 initial covariance physical uncertainty invariant formulation、retraction covariance mapping、Gaussian pushforward exponential map、large heading misalignment empirical region of attraction、SE(2) left Jacobian distribution、INS comparison、InEKF UWB TDoA。数据库不完备，特别是付费全文、非英文文献及更新预印本，未找到一致命中不能当成优先权。

| 候选贡献 | 最近先例和核对位置 | 去除实现缺陷后的判断 |
|---|---|---|
| 传播精确但不保证大角度恢复 | [Barrau 与 Bonnabel 定理 2、4](https://arxiv.org/pdf/1410.1465) | 已有。局部稳定与任意初差分开写是必要前提。 |
| 统一传播和第一步增益 | [Han 等 CT-ESKF 定理 1](https://arxiv.org/pdf/2511.00453#page=4) 对比误差坐标、传播等价及更新后的区别。[Ge 等第 5 节](https://arxiv.org/pdf/2507.04568v2#page=9) 研究左右 IEKF 与重置。 | 本项目是具体测量、离散化与匹配对照的核验。左右 IEKF 的结论不能替代群与加性平移滤波器的全程等价证明。 |
| 相同协方差不保证相同物理不确定性 | [Chen、Peng、Huang，DES-VINS，WAFR 2024，第 11 页式 39、第 14 页表 2](https://www.algorithmic-robotics.org/papers/14_Visual_Inertial_State_Estim.pdf#page=11) 明确提出该问题，并先用坐标变换换算协方差。文中说换算后接近，没有宣称有限分布严格相同。[Berkane 图 9](https://arxiv.org/pdf/2603.07143#page=17) 示范随参考点改变的曲形分布。 | 一般现象及一阶修正已有。保留的窄问题为消除位置原点项后仍存在的 J 作用，及其对预测分布而非共享随机点位移的影响。不能声称纠正了 DES-VINS 的结论。 |
| 指数映射改变分布 | [Long 等 SE(2) 研究](https://rpk.lcsr.jhu.edu/wp-content/uploads/2014/08/p34_Long12_The-Banana-Distribution.pdf)、[Falorsi 等 AISTATS 2019](https://proceedings.mlr.press/v89/falorsi19a.html) 涉及群上的分布及指数推送。 | 方差、峰度、条件配对的表达式是可复核的特例，未确认其逐式首创。一般原理成熟。 |
| 高阶矩能解释观测差异 | [高阶相关位姿传播](https://arxiv.org/pdf/2612.08074)、[混合三角矩](https://arxiv.org/pdf/2301.09130)、[UKF-M](https://arxiv.org/pdf/2002.00878) | 竖轴闭式和球径消元可作方法附录。C9 已复现所有成败。没有独立的单高斯全局捕获定理。 |
| 正确实现相对强基线不占优 | [INS/ZUPT 几何误差比较](https://arxiv.org/abs/2609.31057) 和[车辆导航比较](https://www.ion.org/publications/abstract.cfm?articleID=18472) 已研究不同导航场景。 | 不能以“某种几何误差没有更优”作为首创。更有价值的是同一真实数据下抽样范围改变排名、同时报告全圆与真实前缀、明确不能从中推出使用现场的风险。 |
| 评价论文是否适投 | [FUSION 2027 Call for Papers](https://www.fusion2027.org/call-for-papers) 明列实验研究、性能评价与基准、融合评价指标，全文需有原创研究贡献，篇幅 5–8 页。 | 方向合规。不存在必须提出新滤波器的官方门槛。下面的取舍是研究判断，不是额外投稿规定。 |

## 审稿时最难回答的三个问题

1. 只报半圈会误判，对于哪个具体公开结论有实质影响？[原论文](https://doi.org/10.1109/RO-MAN60168.2024.10731434) 是关注 180° 的现实动机。本文改变了试验模型、先验、队列和评分。不能将原文特定角度的误差统计直接改写为“作者声称全圆成功率更高”，也不能用本文结果否认其全部数据。
2. 物理先验是否解释了该反转？同一个先验均值和物理切向 P、同一 H、R，当次一阶投影的 S 和增益已确定。没有对高斯做群采样的步骤，有限先验无法在此步单独改变增益。有限注入和重置会改变后继路径，非线性积分则额外选取一个实际分布。正文把二者作为两项独立核验，没有给出跨任务因果定理。
3. 是否需要另造新指标？不需要。按实际任务的初差分布报告风险、在没有该分布时报告全圆条件曲线，胜过人为挑选恰好使一种方法获胜的分布。跨平台差异和聚合权重必须呈现。
