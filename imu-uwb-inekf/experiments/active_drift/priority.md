# 先行研究与优先权边界

2026-12-15，先检索后做新实验。前次讨论已有 UTIL 16 条探索和 Myhal 方向性负例，不能算验证。按问题检索公开原文、期刊页、arXiv 和会议摘要，不覆盖所有付费引文、专利及中外学位论文。未检出同式不证明首创。

|检索线索与最接近的来源|已覆盖的部分及本项目要避免的主张|
|---|---|
|ambiguity bound, partial observability, quantity of interest。Kang 等的[说明与参考文献](https://www.siam.org/publications/siam-news/articles/machine-learning-for-dynamical-systems-and-vice-versa-from-data-assimilation-to-optimal-control/)；[Attia 等](https://arxiv.org/abs/1802.06517) GOODE|观测接近时目标量的最大分歧、用目标量后验做实验设计均有先例。前者核到索引正文摘录，后者为线性逆问题。把目标换成未来位置本身太弱。|
|active observability, downstream task, set-valued uncertainty。[Zhang 等 2026 预印本](https://arxiv.org/abs/2609.28520) §2–3，[Deole 和 Mesbahi](https://arxiv.org/abs/2501.09192)|任务相关假设区分、可拒绝观测及集合不确定性规划已有框架。不能声称首次主动解决歧义。|
|IMU bias calibration, trajectory optimization。[Hausman 等](https://arxiv.org/pdf/1604.07905) 可观性代价，[Usayiwevu 等](https://link.springer.com/article/10.1007/s10514-024-10180-6) 及[预印本](https://arxiv.org/pdf/2209.05285) 规划目标|主动激励、优先压低零偏不确定性再切换到定位已有明确实机工作。需比较零偏导向、全状态与未来目标，不能只赢静止。|
|range-only trajectory optimization，[单信标 AUV](https://doi.org/10.1155/2018/4056870)，[惯导机动分析](https://www.ion.org/publications/abstract.cfm?articleID=2161)，[中文动基座对准](https://bhxb.buaa.edu.cn/fileBJHKHTDXXB/journal/article/bjhkhtdxxb/html/2016/11/20161132.htm)|测距机动与姿态对准均非空白。距离、GPS 及传递对准不等同异步原始距离差。|
|UWB/IMU observability, gyro bias, TDoA。[Goudar](https://arxiv.org/pdf/2107.14326) 定理 2，[Oursland 和 Mehrabian](https://doi.org/10.1109/RO-MAN60168.2024.10731434) 式 23–38，[UTIL](https://utiasdsl.github.io/util-uwb-dataset/)，[Zhao 等](https://www.dynsyslab.org/wp-content/papercite-data/pdf/zhao-ral21.pdf)|局部弱可观测、原始融合、姿态相关测距偏差均已研究。有限时间分辨能力、失测终点任务、有色误差要分别验证。|
|outage drift suppression, protection level, sensor integrity。[预融合补偿](https://www.sciencedirect.com/science/article/pii/S1270963826025551) 索引摘要，[Xiao 和 Wen 的 PLANS 会议摘要](https://www.ion.org/plans/abstracts.cfm?paperID=17763)|中断漂移和 UWB 先验故障完整性已有针对性工作。本文不计算危险误导概率、不承诺保护级。会议摘要不当作已发表全文。|
|invariant error propagation, bias, reachability。[Barrau 和 Bonnabel](https://arxiv.org/abs/1410.1465) 定理 1–2 及[扩展位姿](https://arxiv.org/pdf/2003.03908) §2、4；[Li 等](https://arxiv.org/abs/2206.09100)，[Chang 和 Luo](https://arxiv.org/abs/2208.03427)，[Fornasier 等](https://arxiv.org/pdf/2309.03765) §6；[Huang 等](https://arxiv.org/abs/2611.12767) 轨迹跟踪预印本|对数线性、闭式传播和群上集合可达性本身无新意。偏置非线性不能消失。跟踪误差集不直接给出两组初始状态在相同 IMU 下的定位分离。|

补查关键词包括 inertial navigation error bounds, closed trajectory, gyro bias position error integral, moment, zero displacement, unknown future acceleration, worst-case prediction, pre-outage maneuver，组合导航失锁前机动、纯惯导误差预测。未定位到同时给出如下三项的工作。① 指定速度与位移矩条件后，有限相对旋转诱导的失测位置分歧集合。② 将未指定的加速度历史精确消去，给出相应的零偏敏感性和可达极值。③ 在单标签 TDoA 对准机动上验证相对普通终点协方差规划是否有增量。前两项是候选技术增量，第三项是应用门槛。投前应继续核查线性算子可达集、最优控制和惯性误差敏感度文献。标准投影、信赖域求解、两点判别及换基均不列为贡献。

## 发现机动与估计器交互后的补查

检索 belief space planning、invariant LQG、linearization error、nonlinear estimator performance、trajectory planning InEKF。既有[信念空间规划](https://people.csail.mit.edu/prentice/papers/ijrr09-brm.pdf)、[CT-ESKF 定理 1](https://arxiv.org/pdf/2511.00453)、[左右不变滤波与重置](https://arxiv.org/abs/2507.04568)和[DES-VINS 式 39](https://www.algorithmic-robotics.org/papers/14_Visual_Inertial_State_Estim.pdf#page=11)已覆盖协方差规划、误差坐标变换、重置以及物理先验的对齐。一般的“线性预测会失准”以及“群重置影响结果”均不能担当新意。特定传感器下，一阶等价的设计是否会导致机动净收益异号，是本轮看过结果后提出的可复验问题。未做穷尽检索，不能宣称首次发现，尤其需对比直接用非线性滤波回放规划的工作。
