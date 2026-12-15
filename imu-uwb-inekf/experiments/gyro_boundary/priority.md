# 优先权与反方证据 · 2026-12-15

公开网页、arXiv 与会议原文的定向查新。关键词包括 gyroscope bias / biased input / IMU preintegration 与 group-affine / autonomous error / impossibility / synchronous lift / finite-dimensional Lie algebra / Koopman / exact bias correction / lower bound / sufficient statistics 的组合，另查 Bloch ensemble、UWB/IMU observability、TDoA initialization。中文亦检出顾及偏置的组合导航工作。没有封闭数据库全覆盖或审稿级首创证明。

## 最接近的理论

1. [Barrau & Bonnabel](https://arxiv.org/abs/1410.1465) 定理 1–2 区分群仿射、自治与对数线性。不能把无偏置的性质直接附加给含未知偏置模型。
2. [Khosravian 等](https://arxiv.org/pdf/1507.03770) 定理 4.1 对其观测器 (9)、同输出作用及误差作限制。连通非交换群情形的障碍有先例。其自治还要求消除输入依赖，不能替代本轮对开环受控向量场及增广的证明。
3. [Jouan](https://arxiv.org/abs/0812.0058) 第 3 节、[van Goor & Mahony](https://arxiv.org/pdf/2505.19517) 定理 4.4、4.6。后者同步提升必要条件是完整、有限维的生成李代数，本例只用有限维必要性。无需套用另有可控性假设的定理 5.2。仿射场由单位元值和导子决定，投影论证另列于中文报告。
4. [Khaneja & Li](https://arxiv.org/abs/quant-ph/0510012) 早已利用非交换和参数多项式的联系。[Katayama & Susuki](https://arxiv.org/abs/2611.20438) 讨论 Koopman 双线性嵌入的李代数必要条件。连续时间论证中用到的主要工具已有先例。
5. [The Geometry of Navigation Problems](https://arxiv.org/pdf/2201.04426) 与 [Chauchat 等 CDC 2024](https://css.paperplaza.net/images/temp/CDC/files/0573.pdf#page=3) 式 (11)–(16)、附录。TFG 在含偏置时有特例，陀螺偏置进入指数，一般情形不满足。加计偏置也不能忽略三维旋转条件。冗余嵌入与原状态上的群结构是不同主张。
6. [Fornasier 等](https://arxiv.org/pdf/2309.03765) 式 (16)、(19)、第 6 节与附录，导航子块精确，偏置仍有余项。另见 [2026 声学辅助惯导预印本](https://arxiv.org/abs/2609.19742)。群作用和将非线性转到偏置并非新方法。
7. [Forster 等](https://rpg.ifi.uzh.ch/docs/TRO16_forster.pdf) 的一阶偏置修正、[Galilean group 等变预积分](https://www.aau.at/wp-content/uploads/2024/12/RA_L___Equivariant_Preintegration.pdf) 已提供实用近似。未在核到的文本中发现同一固定步长、事后任意偏置查询的 3N 维数表述。该下界无正误差容限，不能直接转成算法劣势。若继续需专门审查参数依赖旋转乘积、逆散射、集成控制、非线性实现与可近似秩，不能宣称首次。
8. [Goudar 等](https://arxiv.org/pdf/2107.14326) 定理 2 针对绝对距离与运动激励的局部弱可观测性。[连续时间 UWB 惯导融合](https://publikationen.bibliothek.kit.edu/1000160270/177522478) 已有联合估计思路。不能以同类问题缺少算法为动机。本文只测固定有限窗分辨能力，未做这些系统的逐实现排名。
9. [UTIL 数据说明](https://www.dynsyslab.org/wp-content/papercite-data/pdf/zhao-ijrr24.pdf) 与 [相对位姿相关偏差](https://www.dynsyslab.org/wp-content/papercite-data/pdf/zhao-ral21.pdf) 限制了白噪声解释。这里未识别无线系统误差与零偏之间的因果路径。

判定。连续时间为现有一般理论的具体推论。固定周期维数论证是待核的独立候选，实践价值仍需证据。单标签真实弱方向为实测现象，不足以宣称普遍不可观或需要新滤波器。
