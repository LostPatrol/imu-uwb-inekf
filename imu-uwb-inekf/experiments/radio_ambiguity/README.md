# 主动对准、候选覆盖与真实位置误差

[八页推导和图表](../../../tex/radio_ambiguity/ambiguity_zh.pdf) · [初始方案](protocol.md) · [看到结果后追加的检验](extension.md) · [密度](evidence/density_summary.csv) · [鲁棒性](evidence/tail_summary.csv) · [尺度](evidence/scale_summary.csv)

**结论**　对任意一组固定轨迹，三元子集足以精确计算最坏水平误差随测量噪声的变化。候选本身漏掉真值时，这条曲线再精确也不保证实际定位。UTIL 里 72 个四路全错的点加至十六路还有 68 个。改用同尺度 Cauchy 的 GG 和 EE 在五来源平均水平 RMSE 均有改善，未证实几何独有优势。建议作为强基线，不改变生产默认、旧论文或备份。

## 复现

根目录 Windows PowerShell，基线 ef79aa2。用项目 .venv 中的 Python 3.11、NumPy、Numba、SciPy、Pandas、PyYAML、rosbags、Matplotlib、微软雅黑。代码复用 [motion_transfer](../motion_transfer/) 与 [gyro_boundary](../gyro_boundary/) 已跟踪的核。上轮 inputs.prepare 新增可选时长，transport.branch 增加快照、鲁棒规则及诊断参数。默认回放不变。传入的 snapshots 容纳从启动前缀起算的整秒，alternate 为逐 IMU 时点，tape 为逐无线包。

仅看归档可直接执行 check.py 和 figures.py。analyze.py、directions.py、sensitivity.py 可从归档重建汇总。面板的 npz 只含候选相互距离、评分和误差，不含原始传感器流。全量执行会覆盖当前证据，单轮约 1–3 分钟，多轮串行。原始复查不需要任何外部登录。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
$d='imu-uwb-inekf/experiments/radio_ambiguity'
$py='.venv/Scripts/python.exe'
foreach ($script in 'audit','analyze','density','common','directions','contamination','sensitivity','controls','tails','scale','figures') {
    & $py -B "$d/$script.py"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
& $py -B $d/check.py --raw
& $py -B $d/../motion_transfer/check.py --raw
Push-Location tex/radio_ambiguity
try {
    1..2 | ForEach-Object { & D:/Texlive/2026/bin/windows/xelatex.exe -interaction=nonstopmode -halt-on-error ambiguity_zh.tex }
} finally { Pop-Location }
~~~

## 输入和单位

- 全部来自 E:/datasets。保留原始时序及上一轮 100 Hz 因果重采样。首 0.6 秒静态拟合、四航向、噪声和杆臂见 [既有协议](../motion_transfer/README.md)。[UTIL](https://learnsyslab.github.io/util-uwb-dataset/) TDoA2 取相邻正向环、TDoA3 全部。[STAR-loc](https://arxiv.org/abs/2309.05518) 留出 17 条、标签 1、s5 用硬件簇末时刻。旧项目内的时延和偏置标定均已冻结。
- [UTIAS 手飞](https://learnsyslab.github.io/utias_ra_loc/03_UTIAS_vicon_02022022.html) 与[自动](https://learnsyslab.github.io/utias_ra_loc/04_UTIAS_vicon_1212022.html) 用 lsy-vicon/UTIAS_vicon_{02022022,12122022}.zip，保留手飞 3–16 和自动 2–4。calibration/lsy.json 来自项目 heading_selection/evidence/calibration.json，用手飞 1、2 和自动 1 做装配、延迟、惯性和测距标定。读取 header 时间戳、惯性六轴、首标签原始距离及独立参考。
- [Myhal](https://github.com/Williamwenda/uwb_tdoa_sys_dataset) 位于 myhal/uwb_csv_dataset。布局一第一场仅标定，参数取自 [myhal_calibration.csv](../drift_scope/evidence/myhal_calibration.csv)。其余五场含 19 台次，TDoA 方差 0.025 m²，光学位置近似 IMU 位置，同场先平均。
- [AAU](https://github.com/aau-cns) 的 aau-meshed-uwb/recordings/spiral_8m/real_ranges/seq2.bag 至 seq12.bag 只作追加迁移。calibration/aau.json 来自项目 heading_gravity/evidence/aau_calibration.json，使用 seq1。取标签 100 双向、已知锚点、原有 0–20 m 有效读数规则。优先读项目 heading_gravity/results/aau_raw 原始解包缓存，缺失时直接解码。第二条包已核对。三种 TWR 标准差统一取 0.15 m。全部来源均未使用真值初始化或为本轮重拟合标定。
- 本组录制在项目中都曾用过，AAU 也不算独立盲测。未人工中断、改航向或合成轨迹。后续位置误差由实际连续测距融合产生。真实前向预测只用于比较，可看成分支快照的并行检查。

## 计算及读表

1. audit.py 生成 panel.csv.gz 和 panel.npz，行严格对应。方向 back 从当前分支末端反推，forward 从 H 秒前的分支正推，冻结各自偏置。广播预测 q=p+Rℓ。score 为白化后的分支残差范数，D 为去除相同扰动空间后每对预测信号间的欧氏距离，sep 为所考察水平终点的距离。观测上每条链路按有向锚点对分组。正反投影全用实际 IMU。辅助变量 next 为冻结分支编号后该支在真实更新下的后续水平 RMSE。next_rmse 允许正常更换赢家。正推候选在窗末可能偏离真值，不能把其相互差直接当定位误差。
2. geometry.py 由两两距离算每对子集和三点子集的最小包围半径。analyze.py 的 support 记录三点相对两点的改变量，gain 是整条曲线上最大绝对差。risk20 = 1/(1+临界噪声)，无冲突时为零。r1 等按指定白化总范数取曲线值，不作概率解释。fit 为最小残差范数除以剩余自由度平方根。rank 为同来源同时间相关再平均，常量层记缺失，count 为可算层数。完整未来 40 点的复核见 complete。1,584 个读数中当前 2 个无参考不计精度，11 个未来段不足 40 点，最少 19 点。未来区间为 (t,t+2]。
3. density.py 拓展角网格。failure 为当前赢家超标，absent 为全部超标，covered 为密网格救回全错点，rescued/lost 为实际发布变化。计数和单元平均不可混用。common.py、directions.py 计算相同水平平移的响应。raw 为未消元，anchor 对 TDoA 用锚点关联矩阵，offset 去链路均值，slope 再去链路线性趋势。方向对齐的置换对照取同记录所有时刻全排列的精确期望。persistence 仅用参考作残差延续诊断，没有可比链路的两窗记缺失。
4. contamination.py、controls.py、tails.py 和 scale.py 均保留同一传感器流。base 为旧鲁棒方案，decay 为分段二次至对数代价 D，Huber 与 Cauchy 用相同标准化尺度 2，LP 为正态核心拼对数 Pareto 尾。gain 与 score 是 D 的交叉干预。C1、C4 改 Cauchy 尺度，R1.5 和 R2 只改基线测距标准差。多支权重按每包分数累计取最小，评分项含半对数方差。代价用于比较，不当成真实噪声似然。极端 TDoA3 包按绝对值超过锚距加 6σ 标记，逐包重算只改该笔评分，不能等同整段换方法。
5. continuous 与 controls、tail_summary、scale_summary 是 20 Hz 连续评价，主段 [5,30) 秒，AAU 追加 [30,60)。其余逐时数据为 5,7,…,27 秒。分层内先按录制求水平 RMSE 和联合达标率 J，同场再平均。从单元配对抽样一万次，区间未校正多重探索，不代表新环境保证。tail_paired 的差为 Cauchy 减参考，scale_paired 的差为尺度 2 减参数对照。Myhal 仅五场。
6. check.py 独立枚举有限集合、凸优化求包围半径；检查最坏常数、投影嵌套、与历史 192 组指标的吻合。--raw 覆盖 AAU ROS 读取、四源重放、逆向运动学、独立最小二乘投影和未来样本不影响当前状态。合成数值仅为恒等式单元测试，不进入研究结论。

## 先例与主张限制

查新延续[前轮资料](../active_drift/priority.md)。本轮检索有限候选最优恢复、噪声上界、Helly/Jung、偏差投影、时间差定位、主动设计和鲁棒更新。核对了公开论文及摘要，未覆盖专利和所有付费文献。

- [Foucart 等的最优恢复研究](https://arxiv.org/abs/2004.00192)、[Jung 界](https://mathworld.wolfram.com/JungsTheorem.html)、[有界测距定位](https://doi.org/10.1137/25M1750652) 和[几何与锚点选择](https://arxiv.org/abs/2603.14263) 都有先例。这里的测量半径和目标半径配对公式是这些工具在有限轨迹上的推论。没有建立优先权。
- [GNSS 惯导跨时刻初始化](https://arxiv.org/abs/2506.11534)、[UWB 惯导可观性](https://arxiv.org/abs/2107.14326)、[原 InEKF 论文](https://doi.org/10.1109/RO-MAN60168.2024.10731434)已有相关方向。局部信息与有限候选、滤波器实际误差分别检验。
- [Desgagné 的位置尺度模型](https://arxiv.org/abs/1507.08436)给出对数正则变化重尾的抗离群性质，[广义贝叶斯鲁棒滤波](https://proceedings.mlr.press/v235/duran-martin24a.html)已有更广泛的抗离群分析。本文 D、Cauchy、LP 只是同输入同尺度对照，未复现这些论文的完整估计器。
