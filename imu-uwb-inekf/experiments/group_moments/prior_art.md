# 优先权与可替代性

2026-12-15。接续 [观测提升核查](../output_lift/prior_art.md)，追加搜索 Gaussian observation moments on Lie groups、correlated rotation translation Gaussian left Jacobian、exact mixed trigonometric moments、marginalised unscented transform、conditionally linear Gaussian filter、spherical radial integration、invariant UKF IMU TDoA、retraction and covariance reset。重点读可获得原文及预印本。未穷尽付费文献、专利和全部非英文研究。以下分开讨论方法先例和推导对应，未按检索空白认领首创。

| 工作 | 已覆盖的内容 | 和本轮的关系 |
|---|---|---|
| [Brossard 等 UKF-M，算法 1、2](https://arxiv.org/pdf/2002.00878#page=6) | 回缩、逆回缩、sigma 点传播和观测 | 足以直接给出非线性数值基线。KG、KA 采用本项目物理切空间、离散加性过程噪声、门控和重置。KN 去显式重置。未声称复现其完整源码或默认参数。 |
| [Chirikjian 与 Kobilarov，Gaussian Approximation of Non-linear Measurement Models on Lie Groups](https://asco.lcsr.jhu.edu/papers/ChKo2014.pdf) | 李群上非线性测量分布的高阶处理 | 单凭“观测也用李群”或“保留二阶项”不能主张创新。 |
| [Moment-based Kalman Filter](https://arxiv.org/pdf/2301.09130) | 用特征函数求相关高斯变量的混合三角多项式矩 | 本轮 sinc 和 (1−cos)/θ 是可去奇点的商，可由连续频率积分处理，原理已有先例。 |
| [Marginal Unscented Kalman Filter，带固定杆臂的 INS/GPS](https://www.cambridge.org/core/journals/journal-of-navigation/article/loosely-coupled-insgps-integration-with-constant-lever-arm-using-marginal-unscented-kalman-filter/6738C2EBC620A1E6D39EE828CFB2B64A) 及 [线性子结构](https://www.merl.com/publications/docs/TR2020-171.pdf) | 降低非线性积分维度 | C5、C9 对给定竖轴旋转后才线性的模型做条件积分。这里系数也依赖旋转，不能简单将无条件线性块提到积分外。 |
| [Monahan 与 Genz，球径积分](https://doi.org/10.1080/01621459.1997.10474018) | 球面方向和径向分开求积 | 三维化简沿用成熟分解，特定的径向解析消元公式独立推导。 |
| [高阶相关位姿传播](https://arxiv.org/pdf/2612.08074)、[六自由度刚体不确定性](https://arxiv.org/abs/2611.19000) | 相关位姿复合后的观测高阶矩，群结构与分布表达的关系 | 与“均值和协方差相同仍可能有不同观测矩”的一般主张相邻。前者研究复合后遗漏的高阶统计量，本轮针对单高斯直接作用于标签，不可互相替代。均按预印本处理。 |
| [EqF](https://arxiv.org/abs/2010.14666)、[Range-only SLAM EqF](https://arxiv.org/abs/2503.03973) | 等变输出及高阶近似，独立量程作用 | 未获得同样适用于单个异步有符号差分包的独立尺度作用，参见上轮第 1 页。 |
| [流形 EKF 几何](https://arxiv.org/abs/2506.05728) | 协方差重置与几何选择 | 解释为什么需要同时报告匹配重置与不重置，不能从单一组间差值推定李群优越。 |

## 可保留的技术结果

对距离行保持一阶、群作用保持有限的混合观测，给出了任意旋转平移相关性的条件均值、方差和状态互协方差。竖轴情形闭式，三维情形把径向积分解析消去，剩余方向积分。未在所查资料中确认逐式相同的 TDoA 用法，也没有排除通用积分结果已隐含这些式子。完整距离差 F 不享有这些精确式。普通一维条件积分在本数据上复现所有主要判定，故公式的实际效用主要在于解释和降成本。严谨性、已有办法能否替代、论文发表价值是三个不同判断。
