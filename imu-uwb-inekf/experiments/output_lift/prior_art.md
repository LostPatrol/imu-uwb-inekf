# 从平方测距到有符号距离差

2026-12-15。目的为判定旧项目是否重复、现有方法能否直接供用。核查公开原文、预印本和本地项目，不作首创认证。检索概念包括 range-only EqF、TDoA IMU invariant output、quadratic observer、single-range aided INS、hyperboloid double squaring、TDOA pseudolinear、augmentation / lifted LTV、statistical linear regression、translation invariant spaces。未穷尽付费论文、专利与所有中文资料。

## 项目内时间线

- 旧任务 [06状态增广与TWR](../../../tasks/06状态增广与TWR.md) 明确将原论文 TDoA 换为 TWR。[数学说明](../../../tex/task06_state_augmentation_twr.tex) 引入半平方位置、位置速度内积与速度平方。已知分段世界加速度是传播闭合的条件。[7 月 29 日后续对照](../../../reports/task06_tail_diagnosis_and_inekf_baseline_report_2026-07-29.md) 记录 12 条真实 Delft TWR 中有 11 条的增广版末五秒位置 RMSE 比直接距离 EKF 高。这个比较不是完整姿态恢复验证。
- [深耦合双滤波](../../../tex/deep_coupled_two_filter_twr.tex) 后又做了 [CLIF 机体系提升](../../../tex/clif_body_frame_audit.tex)。11 月 4 日报告用机体系相对锚点向量与 Gram 内积，在方程层面消除部分姿态依赖。单协方差 42 维实验的 TWR 是合成量，不能当作实测 TDoA。见旧脚本 imu-uwb-inekf-clif/scripts/estimation/clif_core.py。旧基线未改，旧数字引用归档，未重跑。
- [二次观测复核](../split_handoff/quadratic_observer/README.md) 没有航向状态。[短窗无线模型](../../../tex/range_inertial_models_zh.tex) 已经对真实 TDoA 做异步非线性拟合，不能把该试验描述为 TDoA 常行提升。

## 先例及直接适用性

1. [Oursland 与 Mehrabian](https://doi.org/10.1109/RO-MAN60168.2024.10731434) 和[公开实现](https://github.com/oursland/imu-uwb-inekf) 是问题来源。模型对应距离差，本文对照是修正后匹配 GG，未将该公开实现的坐标缺陷混入消融。[Barrau 与 Bonnabel](https://arxiv.org/abs/1410.1465) 的传播结构不使任意观测自动精确线性。
2. 本地 eq_ob.pdf 对应 [Berkane §混合与非不变量测，第 22 页](https://arxiv.org/pdf/2603.07143#page=22)。普通测距采用通用局部雅可比。另一篇 [Theodosis 等，§6](https://arxiv.org/pdf/2006.02688) 才是二次输出状态提升的直接先例，要求其线性系统和可观测条件。[Sifour 等](https://arxiv.org/abs/2512.06198) 处理单距离且带机体系向量测量，不能直接套用在本项目的差分包。
3. [EqF](https://arxiv.org/pdf/2010.14666) 利用输出等变性消除二阶项，仍有三阶余项。[Range-only SLAM EqF 式 4–7](https://arxiv.org/pdf/2503.03973#page=3) 变换各路绝对距离。若两距离同增 t，原差值不变，两路分别缩放后差值却多出 (λ₁−λ₂)t。任意独立缩放不能在单差上诱导良定义的标量作用。共同比例可行但没有恢复独立尺度自由度。
4. [TDOA 几何](https://arxiv.org/abs/1402.2642)、[差分转换](https://doi.org/10.1371/journal.pone.0273617)、[伪线性估计与系统误差](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2016/papers/1570252363.pdf) 已讨论几何、代数或噪声处理。升维、双曲面、约束消根均不主张新颖。每个异步时刻不能假定有完整的同步锚点向量。跨时刻堆叠要计入运动。
5. [有限维平移不变空间的经典结果](https://link.springer.com/article/10.1007/s00010-025-01190-5) 解释指数多项式限制。本报告用常速轨迹直接给出狭义证明，无需假设一般流形变换都满足这一条件。
6. [统计线性回归与后验线性化](https://livrepository.liverpool.ac.uk/3015335/) 和 [李群无迹滤波](https://recherche.enac.fr/~jean-philippe.condomines/wp-content/uploads/2015/12/submitted.pdf) 是现成替代路线。本次采用先验高斯数值积分与一次线性增益，只作诊断，未复现这些论文的全部方法。现有途径能绕开求导，仍有统计近似。未见可以把任意异步原始 TDoA、未知偏置、全局航向与精确高斯校正同时解决的直接定理。
