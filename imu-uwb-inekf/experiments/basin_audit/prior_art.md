# 与相邻理论和方法逐项比对

2026-12-15。面向单标签 IMU 与异步有符号 TDoA。检索由指定三篇、先前两轮的参考文献及其邻近工作扩展到大失准对准、可观测性与初始化、ESKF 传播等价、协方差重置、连续时间测距惯性估计、梯度相位失配。公开网页与可访问论文不是完整引文数据库，本轮未找到直接回答全套受控比较的论文，不能据此声称首创。

## 传播和收敛

- [Barrau 与 Bonnabel，定理 2](https://arxiv.org/pdf/1410.1465#page=7) 给出特定群仿射系统误差的精确对数线性传播。[定理 4](https://arxiv.org/pdf/1410.1465#page=13) 在指定输出与线性稳定性假设下保证局部稳定，收敛邻域沿轨迹有效。两者不涵盖任意大小的初差、任意偏置增广和距离差注入。一个局部稳定估计器仍可在反向附近失败。
- [Chang、Qin 与 Xu，大失准对准](https://arxiv.org/abs/2102.12697) 依靠 GNSS 已知速度、位置分解姿态及构建群仿射模型。其仿真与收敛讨论不能直接迁移到单天线、未知速度、只测距离差的估计。[2024 年 SINS/GNSS 大失准改进](https://www.mdpi.com/1424-8220/24/9/2945) 同样具备外部导航信息。
- [Han 等，CT-ESKF](https://arxiv.org/pdf/2511.00453#page=4) 已建立误差和协方差的传播等价框架，讨论离散实现及首次更新后的差别。本文用同一离散映射做可核算的特例，未提出新的传播等价定理。
- [Maurer 等](https://arxiv.org/abs/2506.01514) 与 [Ge 等](https://arxiv.org/abs/2507.04568) 处理左、右不变滤波的对应关系和重置。其等价对象和加性位置速度 ESKF 不完全相同。[Ge 等 Remark 4.10](https://arxiv.org/pdf/2507.04568v2#page=8) 也已提出完整重置可能污染不可观方向。新发现的候选内容是早期重置在真实 TDoA 录制上对不同初始角的作用、比对时是否移动成功角集合、以及这种移动能否预测最终恢复。

## 可辨识和捕获

- [Goudar，式 (20)–(21)](https://arxiv.org/pdf/2107.14326#page=11) 的输出为三锚到移动无线设备的半平方距离。[定理 2](https://arxiv.org/pdf/2107.14326#page=14) 给出非共线锚点、非共面和各轴激励下的局部弱可观测性条件。异步 TDoA 只有差量，不能把三条绝对距离及其导数当作已知。即便另证局部秩满，也不能排除远角次优模式或给出局部递推的吸引域。
- [Li、Cao 与 Hanebeck，SFUISE](https://arxiv.org/abs/2301.09033) 提供连续时间 UWB/IMU 轨迹估计先例。多节点离线求解本身不足以构成论文的算法创新。本次固定实际在线的过程与量测模型，求初始航向的条件剖面。在线使用 Huber/NIS 时会改变目标，因此只拿相同输入和高斯模型的另一次回放与剖面直接对照。
- [Oursland 与 Mehrabian](https://doi.org/10.1109/RO-MAN60168.2024.10731434) 和[原公开实现](https://github.com/oursland/imu-uwb-inekf/blob/main/scripts/estimation/inekf.py) 仅作研究起点。此前 [capture_audit](../capture_audit/README.md) 的原 9 维 ESKF 对照与本次同维物理 ESKF 不同。原代码门控和实际增益行也不同。本轮未把历史排名反转当作正确滤波器之间的胜负。
- [独立 Navlie EKF](https://github.com/decargroup/navlie/blob/79c46466d09a69adfb4f879eb8f6ac531a059ec9/navlie/filters.py) 用自己的更新、增量注入和流形 Jacobian。适配本轮测量时间近似与离散动力学。GN 直接使用库的更新，GG 再调用原生 plus_jacobian 映射协方差。该检验支持数值重现，不构成另一批独立实测数据。

## 上轮两式

[定向半差及稳定性指数查新](../drift_scope/prior_art.md) 已核对 [Snyder 与 Hansen 的相位误差分析](https://doi.org/10.1109/78.285659)、[扰动差分方程](https://doi.org/10.1002/sapm1987773195) 和 [Janson 的乘积引理](https://arxiv.org/pdf/1602.06203#page=12)。此次再查 rotated gradient、filtered-x RLS、UWB invariant EKF heading 和 Jacobian mismatch，未找到相同 TDoA 两包半差式的直接先例。原式的 β 是坐标表达角。梯度正确时同一物理问题等价换基不会产生该奇部。位置齐次递推在正确梯度下退化到 u=g、A=I 的相应子情形，不能再将物理初始航向误差代入 −cosβ 来划定捕获边界。物理初估有变时的重置交叉项仍存在。两类实验不能混称为坐标漂移。

## 研究尺度

[FUSION 2027](https://www.fusion2027.org/call-for-papers) 包括实验研究与性能评价。有价值的窄问题是如何检测“在一部分大角更优，同时全圆没有扩张”的对准基准偏差。当前结果支持技术复核和机制研究。独立预测只对半秒相对转角可靠，尚不能以在线可得数据判定最终胜方。项目内部不建议用“群结构扩大捕获域”作为主张。
