# 两条公式的查新界限

2026-12-15。按命题比对公开论文、可访问全文、摘要及开源实现。非穷尽检索，无法据此断言首次提出。复核对象为 [中文报告](../../../tex/drift_scope/scope_zh.pdf) 第 2 页的两包半差与第 4 页的确定性幂次。下面列出复查入口与判定依据。

## 两包半差

- 原问题由 [Oursland 与 Mehrabian](https://doi.org/10.1109/RO-MAN60168.2024.10731434) 的大初差对照引出。[公开实现的 correct](https://github.com/oursland/imu-uwb-inekf/blob/main/scripts/estimation/inekf.py#L275-L308) 先以位置行门控，再用逆伴随变换该行。实际核对依据为本地 SHA-256 锁定的备份，见 [inputs.py](../capture_audit/inputs.py)。论文、作者学位工作、同库派生实现不作为多个独立阳性证据。
- 检索组合涵盖 IMU UWB TDoA、right invariant EKF、Jacobian、heading initialization、frame dependence、yaw drift、observability、reset、spurious information 及不变滤波、坐标变换、航向与一致性。对照标准是同一物理初态和测量的重表达，能否得到依赖第二梯度与首包残差平方的奇部，并明确其适用先验。
- [Brossard 等](https://arxiv.org/abs/1903.05384) 已从系统对称性出发讨论 EKF 一致性。本实验同时改写锚点和世界坐标，这是同一物理问题的两种记法。它不同于在固定锚点下改动真实姿态并讨论可观测性。不能把坐标一致性要求本身列为新理论。
- [Ge 等，Remark 4.10](https://arxiv.org/pdf/2507.04568v2#page=8) 讨论显式重置破坏不可观方向一致性的可能性。这里没有该重置步骤。仅保留群协方差也不足以造成有定号半差，原行缺乏换基一致性是本推导的关键。满足第 5 页等变条件的算法在精确算术下半差为零。
- 独立对照用 [Navlie 原生测距模型](https://github.com/decargroup/navlie/blob/79c46466d09a69adfb4f879eb8f6ac531a059ec9/navlie/lib/models.py) 与 [EKF](https://github.com/decargroup/navlie/blob/79c46466d09a69adfb4f879eb8f6ac531a059ec9/navlie/filters.py)。由两条测距之差接入 TDoA，属于独立数学实现对照，不能当成另一篇自然采用错误观测行的 TDoA 工作。
- 尚未找到上述限定下相同的半差式。最窄的可主张贡献是一个可反驳的实现诊断。首包造成的平移和第二包梯度共同决定其量级。全负符号不能区分不同输入，需比较预测幅值、偶部及真实侧。

## 齐次递推的指数

检索组合涵盖 mismatched Jacobian、recursive least squares、rotated gradient、filtered-x LMS / RLS、phase error、stochastic approximation、perturbed linear difference equations、matrix products、Gamma product。按三步区分先例。

1. **转过直角会改变反馈符号。** [Snyder 与 Hansen，1994，第 953 页](https://doi.org/10.1109/78.285659) 对 filtered-x LMS 分析了相位误差，区分时域稳定界和复算法的余弦效应。这说明直角与余弦的定性现象不足以独立主张新意。该结果并没有处理这里的 TDoA 位置误差幂次。
2. **线性差分系统的渐近方法。** [Benzaid 与 Lutz，1987](https://doi.org/10.1002/sapm1987773195) 研究小扰动下的渐近表示，属于方法背景。报告直接用近恒等换元给出证明，没有假定其定理可不经检查地套用。
3. **指数本身。** [Janson，式 (5.2)、引理 5.2](https://arxiv.org/pdf/1602.06203#page=12) 给出固定起点的复标量乘积渐近式。二维旋转相当于复数 exp(iβ)，主项 I−Q/n 相当于乘以 1−exp(iβ)/n。取 z=−exp(iβ)，避开有限步的零因子，乘积取模的幂次直接是 Re(z)=−cosβ。该先例不覆盖带时变梯度的非交换余项。仍需证明由错配 RLS 得到 G⁻¹C、固定旋转下几何项消去，以及波动满足何种条件才不改变幂次。报告只证明了相应的充分条件。

[InEKF 局部稳定性](https://arxiv.org/abs/1410.1465) 与此处的有限时间、大初始绝对航向行为属于不同命题。自然记录中的大角是相对于世界坐标，而非大的实际初差。不能据此推翻局部稳定性理论，也不能以有限时段最大奇异值检验无穷远幂次。

## 投稿尺度

[FUSION 2027 征稿](https://www.fusion2027.org/call-for-papers) 允许原创实验研究，不要求必须改算法。本次把“在独立公开实现中自然复现，或对未见记录的真实捕获具有可检验的增量预测力”作为本项目的研究判断尺度，会议没有这样的硬门槛。现有证据更适合复现与纠错。
