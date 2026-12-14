# 查新与可复用的结论

2026-12-15。范围是固定（无反馈改航迹）的单标签异步原始 TDoA 与 IMU，决策时未知真实初始航向。继承 [basin_audit](../basin_audit/prior_art.md) 和 [heading_stop_audit](../heading_stop_audit/README.md) 的近邻工作，本轮另查中英文公开学术页面、预印本、手册及论文正文。以 initial alignment / unknown yaw / large misalignment / invariant Kalman filter / UWB-TDoA，组合 likelihood / convergence detection / basin of attraction / capture range / observability vs estimability / performance assessment without ground truth；另查大失准角、对准收敛判断、滤波器自检、吸引域、校准及统计实验比较。对论文仅凭可访问内容作判断。未穷尽付费数据库、专利及所有非英文资料。

|先例和核查位置|成熟方法能做什么|本问题剩下什么|
|---|---|---|
|[Blackwell 实验比较讲义](https://python.quantecon.org/blackwell_kihlstrom)；[Gneiting 等 2007，第 1 节](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jrssb.pdf)|后处理不能支配完整观测的最优决策。集中度与校准是两个概念|不规定两种有损处理之间谁的风险更低。给定可信后验和损失，可直接算期望效用。不能把合成方差直接当正确率|
|[Menck 等 2013](https://doi.org/10.1038/nphys2516)；[有限时吸引域稳定性](https://arxiv.org/abs/1711.03857)|以初值分布衡量成功集合体积早有先例|这里是相同观测强迫下的有限时达标，允许随后再失效，不借用其渐近吸引子或扰动时间假设。角度积分、循环相关和移位不变性均不能主张首创|
|[SINS 可观与可估分析](https://www.mdpi.com/1424-8220/17/3/439)；[Goudar，式 21 和定理 2](https://arxiv.org/pdf/2107.14326#page=11)|可考察先验下协方差、局部弱可观性及激励条件|三条绝对半平方距离不等同于异步距离差。局部秩和线性化协方差不提供本题的全圆恢复概率|
|[Barrau 与 Bonnabel，定理 2、4](https://arxiv.org/pdf/1410.1465)；[Han 等，CT-ESKF](https://arxiv.org/abs/2511.00453)；[Ge 等，Remark 4.10](https://arxiv.org/pdf/2507.04568v2#page=8)|群仿射传播精确对数线性与条件局部稳定性、不同物理坐标下传播等价、重置可能混入虚假信息均有先例|不能推导带偏置和鲁棒门控的非线性距离差校正在有限初差上谁获胜。方差缩小这一个现象不足以证明产生虚假信息|
|[Zhong 等 2025，§3](https://www.mdpi.com/1424-8220/25/9/2645)；[Contreras 等 2025，§3–4](https://www.mdpi.com/2504-446X/9/3/169)；[PX4 EKF2 的航向 GSF](https://docs.px4.io/v1.17/en/advanced_config/tuning_the_ecl_ekf)|多起点、创新似然、航向似然曲线和带权多假设已经可做未知航向对准|以卫星数据或水平速度辅助。能给模型内评分，不能直接断言两种重置的边际恢复差。本文迁移统计量，未完整复刻导航系统|
|[Piché 2016](https://doi.org/10.1002/acs.2571)；[Griebel 等 FUSION 2023](https://griebelthomas.github.io/publication/2023-fusion/)|无需当前真值可检查创新与模型的一致性，多传感器性能自评已有研究|更小 NIS 不等于更一致。这里把较小 NIS 作为朴素启发式，并同时测含预测方差代价的对数分数。没有把 NIS 当作完整预测概率|
|[Oursland 与 Mehrabian 2024](https://doi.org/10.1109/RO-MAN60168.2024.10731434) 和[源仓库](https://github.com/oursland/imu-uwb-inekf)；[2026 双阶段 Lie 群融合实验](https://www.mdpi.com/1424-8220/26/9/2686)|提供 IMU/UWB 不变滤波和导航精度比较背景|前者实现的观测行与基线维数问题见前轮，后者关注机器人定位与遮挡。都不能替代同一物理先验下只切换前半秒的配对实验|

这轮能独立交付的是半秒预测量与未来达标集合的逐录制检验，含跨数据反例和先验敏感性。没有查到直接给出该受控差异的成熟公式。也未发现需要发明新信息量的理由。若已知可信的运动、噪声和初态联合分布，对给定前缀做条件仿真，比较两种后续策略的期望损失即可。当前欠缺可迁移的联合模型和独立验证资料，不能把这个缺口包装成通用理论难题。[FUSION 2027 征稿](https://www.fusion2027.org/call-for-papers)接受原创实验研究，单凭组合现成统计量和同场反例尚不足以推荐主投。
