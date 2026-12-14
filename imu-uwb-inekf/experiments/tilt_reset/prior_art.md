# 联合失准与群重置的查新核查

2026-12-15。继承 [前轮检索](../early_information/prior_art.md)，本次追加原始场景、运动起始、群重置、SE₂(3) 交叉块和误差恢复。中英文概念包括运动初始对准、大失准角、SINS/GNSS、IMU 动态初始化、UWB 惯性融合、covariance reset / geometric EKF / affine connection / Lie group Jacobian / large attitude error / in-motion coarse alignment / position integration / VQF / handheld TDoA。按能打开的原文、预印本、作者文档和代码判断。未穷尽付费数据库、非英文文献和专利，不据缺少直接命中认领首创。

## 原问题的存在性

- [Zhao 等，应用与场景，第 4–5 页](https://arxiv.org/pdf/2412.12427#page=4)描述手持低成本 IMU/UWB 设备，第一布局五名参与者步行和跑动，第二布局三名参与者步行。使用 ESKF 做位置融合，论文在场景中没有给出运动中反复冷启动的发生频率。[数据仓库](https://github.com/Williamwenda/uwb_tdoa_sys_dataset)和[UTIL 官方数据](https://utiasdsl.github.io/util-uwb-dataset/)均可用于回放。不能从连续运动数据倒推出设备实际丢失姿态状态。第一布局标定场没有纳入测试。
- [Li、Cao 与 Hanebeck，SFUISE，§IV-B](https://arxiv.org/pdf/2301.09033#page=5)已明确指出起始静止假设会在运动中失效，采用重力方向等并行标定。说明动中重力初始化问题确实存在，也说明把这个问题的发现当作贡献缺乏依据。SFUISE 做连续时间优化，不直接比较先验相同、后续更新相同的半秒干预。
- [Wu 与 Pan，位置和速度积分](https://arxiv.org/abs/1207.1550)将运动对准化为姿态估计，原文用 GPS 位置或速度，任务和可用时间不同。本轮采用位置积分的局部平地特例和对齐思想，对原始异步距离差拟合。额外的无线位置快照、Huber 和多起点是本地适配，无论文同精度或全局保证。
- [Laidig 与 Seel，VQF](https://arxiv.org/abs/2203.17024) 用陀螺搬运加速度再估倾角。直接调用[官方实现](https://vqf.readthedocs.io/en/stable/)的 6D 在线模式，固定 [PyPI 2.1.2](https://pypi.org/project/vqf/2.1.2/)。只接入倾角，并未声称 VQF 提供绝对航向。连续历史能为姿态估计提供约束；对于没有历史的重启，必须另付采集时间。

## 理论优先权与边界

- [Barrau 与 Bonnabel](https://arxiv.org/abs/1410.1465)的群仿射传播和条件局部稳定性不能保证异步 TDoA 与鲁棒门控的任意失准收敛。[2024 年 SE₂(3) 大失准 SINS/GNSS 对准](https://www.mdpi.com/1424-8220/24/9/2945)已有大失准角场景的群滤波工作，依据的是外部速度和位置量测，不能由此推出标量差分测距的恢复优势。
- [Ge 等，Remark 4.10 及 §6](https://arxiv.org/pdf/2507.04568v2#page=8)已讨论重置混合信息及消融。[van Goor 等](https://arxiv.org/abs/2309.06008)和[流形 EKF 几何研究，§4 和实验](https://arxiv.org/pdf/2506.05728)已分析坐标几何、协方差搬运及瞬态表现，后一项对照有直接位姿、无偏置的简化惯导情形。不能把完整重置或重置影响瞬态说成新发现。
- [Solà 等，Micro Lie Theory](https://arxiv.org/abs/1812.01537)的指数微分与群雅可比、[Han 等](https://arxiv.org/abs/2511.00453)的误差协方差转换是推导基础。本文显式抽出物理增量坐标下的 B 块及下一标量分子差，属于链式法则的可核验特例。不存在从增益大小直接推出收益符号的定理。
- [Oursland 与 Mehrabian 公开代码](https://github.com/oursland/imu-uwb-inekf)仅作研究来源。严格匹配的世界左姿态 ESKF 与拉回物理切空间的群校正沿用 [basin_audit](../basin_audit/README.md)。这里没有重放旧的低维 ESKF 或复用旧观测梯度失配。

## 还剩什么

本次未找到现成工作能直接给出同原始队列、短时更换重置、随后同一递推、不同历史长度下的净达标差。因此实证差异值得记录。但动中重力估计、重置几何、前缀多起点都已有成熟方案。若不能证明目标设备真实经常遇到历史不可用且只有极短对准时间的工况，或在独立硬件和匹配强先验下复现收益，强行规定此类约束将造成研究动机缺失。[FUSION 2027 征稿](https://www.fusion2027.org/call-for-papers)接受原创实验研究，现有证据尚不足以推荐独立投稿。
