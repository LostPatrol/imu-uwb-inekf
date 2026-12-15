# 部分失测、主动对准与协方差重置

[八页中文推导与实测](../../../tex/motion_transfer/motion_zh.pdf) · [初始口径](protocol.md) · [追加对照](extension.md) · [自然缺口](evidence/gaps.csv) · [单包变化](evidence/signs.csv) · [配对结果](evidence/paired.csv)

单锚或无包时，IMU 和距离仍容许整条轨迹绕同一个锚点水平旋转。只有在先验容许这族解的前提下，末端半径和允许误差才能反推出入段前需消除的歧义。INSANE 过渡 3 的 48 笔连续同锚加 12.50 秒断测构成约 26 秒的实例。重置有时沿该方向增加信息。保留右不变坐标协方差可以避免这一变化，在物理切空间复制同一运输也行。未证实 InEKF 具有独有定位增益。默认算法、备份、旧稿不变。

## 复跑

基线 0c86c8b。Windows PowerShell、项目 Python 3.11、NumPy、Pandas、SciPy、Numba、PyYAML、Matplotlib、微软雅黑。底层核取自已跟踪的 [gyro_boundary/replay.py](../gyro_boundary/replay.py) 及其原有依赖。程序从根目录运行。四线程实测主回放约 147 秒，首次 Numba 编译需要额外时间。仅核验归档可从 signed.py 开始，check.py 去掉 --raw。重新跑数据会重写本目录的 evidence。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
$d='imu-uwb-inekf/experiments/motion_transfer'
$py='.venv/Scripts/python.exe'
& $py -B $d/evaluate.py
& $py -B $d/observations.py
& $py -B $d/recovery.py
& $py -B $d/signed.py
& $py -B $d/summary.py
& $py -B $d/check.py --raw
& $py -B $d/figures.py
Push-Location tex/motion_transfer
try {
    1..2 | ForEach-Object { & D:/Texlive/2026/bin/windows/xelatex.exe -interaction=nonstopmode -halt-on-error motion_zh.tex }
} finally { Pop-Location }
~~~

## 观测、标定与评分

- [UTIL](https://learnsyslab.github.io/util-uwb-dataset/) 位于 E:/datasets/dataset/flight-dataset。读 csv-data/const*/*.csv，取 survey-results/anchor_const*.npz 的 an_pos。TDoA2 取 (B−A) mod 8 = 1，TDoA3 全部。标准差 √0.13 m，杆臂 (−0.01245,0.00127,0.0908) m。包含 7 次手飞。按布局留一仅为敏感性分析。
- [STAR-loc](https://arxiv.org/abs/2309.05518) 位于 E:/datasets/starloc/data，imu.csv 与 uwb.csv。仅标签 1，s1–s4 用 range_calib，s5 用 range，按相邻间隔 ≤1 ms 合并硬件簇到最晚时间。首个传感器时标对齐后应用既有时延。calibration/starloc.json 是项目 heading_validation/evidence/calibration.json 的冻结副本。轴向、时延、杆臂、锚点、偏置来自同装配单独标定，IMU 原点从 s3 共享。排除 loop-2d_s1、loop-2d_s2、apriltag_s3、loop-2d_s4、loop-2d-v2_s5。
- [INSANE](https://doi.org/10.1177/02783649241227245) 的 E:/datasets/insane/transition_{1,2,3} 下读 px4_imu.csv、uwb_range.csv、ground_truth/transition_gt_in_moap.csv。按有效位展开。calibration/insane.csv 取自项目 heading_calibration/evidence/insane_geometry.csv，过渡 1、2 参考拟合，时移 −7.5 ms，三锚，零杆臂。第三条未参与标定，以往曾做其他评估。两种 TWR 标准差均取 0.15 m。均未读入机载姿态或其他定位源作初始化。
- 100 Hz 取上一时段的 IMU 平均，无样本沿用最近值。距离在下一个栅格点依次更新。0.6 秒 soft-L1 静态拟合标签，尺度 0.2 m。起步可在运动中，因此存在模型失配。INSANE 三锚初值取锚点中心向上移距离中位数，有镜像及远场病态问题。15 维物理协方差与原实验一致，核末三维虚拟偏置固定为零。鲁棒方差 r = σ² max(1, |创新| / (2√(σ²+HPHᵀ)))。分支分数累加 0.5(log S + 创新²/S)，S=r+HPHᵀ，这是鲁棒代价，无严格概率含义。按当下最小分发布，不用真值挑分支。保存到 30 秒，主指标 [5,30) 秒 20 Hz，参考插值要求相邻时标跨度不超过 150 ms。J 的分母是有效点数。与以往发布算法不同，不跨实验直接比较绝对分数。
- 同一数据多次用过，均为探索。协议中 1.05 s 是识别缺口的分界，10 Hz 为本地包时标的近似尺度，原数据的实际速率会变。单包符号诊断在观察 48 笔记录之后追加。参考只用于评价和单独标记的几何分析。末端半径来自参考，规划前使用需要有任务给定的终点范围。没有比较真实控制动作的因果收益。

## 文件与核验

- inputs.py 统一单位、前缀和参考。transport.py 的 E/G 表示加性或群均值及匹配重置，N 保持右不变坐标协方差。EP/GP 每 50 ms 在发布前以七维约束投影，调整递归传递。仅 GN、EN 在理论上逐包保留七列。完整 G 指带指数坐标微分重置的实现，非原论文逐字复现。
- evaluate.py 写 startup、audit、series.csv.gz（10 Hz 展示）、gaps。audit 中 peak 是最大广义特征值的时间峰值，yaw_peak 为两矩阵消去平移和速度后条件精度比的平方根。首个 0.6 秒时刻不计峰值。gaps 和 recovery 按秒、米记录。1、2 号尾部有 UWB 超出 IMU 覆盖。连续冷启动失稳后，GN 有 3 个、EN 有 23 个 tracking 缺口出现非有限数，整组记失败；恢复重启后 EN 仍有 4 个。未校验异常区间的绝对位置精度。
- observations.py 生成 tails、motion 和 match。相同前缀的多个自然缺口可重叠，不作独立统计。90° 旋转仅是恒等式单测，不用于构造定位任务。rad_info 是利用参考的局部几何诊断，不是滤波器输入或误差保证。快慢图只画到 11 秒，局部信息按 0.01 下限作对数显示。
- recovery.py 在每次三锚恢复时重启，写 recovery、packets、matched。原始 40 个缺口中两次在首次覆盖前，没有重启结果。单锚统计取第三条的恢复段且截至参考末时刻，包括短尾帧。相同状态交叉更新只做一步。EN 三个数值无效项保留空值。signed.py 的 quadratic 仅指用一阶方向差保留精确式里的两项，未包含全部二阶项。summary.py 写出 scores、paired、limits、suffix。check.py 检查对称性、约束投影的独立白化实现、符号精确式与更新核的一致性及原始复核。
- 先例包含 [不变 SLAM 的信息单调性](https://arxiv.org/abs/1510.06263)、[对称误差设计](https://arxiv.org/abs/1903.05384)、[重置会混入信息的讨论](https://arxiv.org/abs/2507.04568)、[可观性约束](https://journals.sagepub.com/doi/10.1177/0278364909353640)、[UWB 惯导局部可观测性](https://arxiv.org/abs/2107.14326)，另见[上轮查新](../active_drift/priority.md)。本轮补查 single anchor yaw ambiguity、unobservable motion、Fisher information consistency、covariance projection KL、reset unobservable directions。对称性、协方差谱截断、单锚全局方位不可辨识本身不作创新主张。未穷尽专利、学位论文和付费全文。
