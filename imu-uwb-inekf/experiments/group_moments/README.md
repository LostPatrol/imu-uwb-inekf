# 旋转与平移相关时的有限群观测统计

[六页中文研究报告](../../../tex/group_moments/moments_zh.pdf) · [查新与边界](prior_art.md) · [基本约定](protocol.md) · [主表](evidence/summary.csv) · [逐记录](evidence/record.csv)。基线 7b7ec76。仅新增研究材料，未改生产算法或旧论文。

## 数据与口径

- 沿用 [basin_audit](../basin_audit/README.md) 的 data、模型、首窗、噪声、统一顺序 15 维先验与 assess。trial.py 在本地命名空间复用相同的数据准备函数，只切换原始输入文件。T、U、B 为 [前轮](../output_lift/README.md) 的 trial6、trial2、Batman。V 为 trial5，M 为手飞，D 为 Dogman。Vij 指布局 i 协议 j，布局四用 traj1。Mij 指布局 i 手飞 j。Bij、Dij 指布局 i 第 j 场。真实光学参考参与评分和指定受控初差，传感器初始航向沿用前轮。0.6 s 前缀末端的 IMU 线性插值可能用到后一采样点。没有将它当作严格实时延迟证据。
- 主表每组 20 条，每条一个自然起点和均匀十二角。全圆角度为相对真值的受控初差，不能在线取得。记录内按角度等权。Myhal 同一场次不同设备不独立。附加 10 台次见 [rare](evidence/rare.csv)，按上轮标定后的实际初差，未混入前两组。A、C、E 分别为 Antman、Catman、Emuman，B23 为 Batman。B23 在 drift_scope 中已知，在本轮看过前两组表现后才核对其余全部设备。不能当成全新盲测。
- 0.02 s 网格连续 101 点达到航向 ≤15°、水平 ≤0.2 m 判成功。J 是 5–20 s 联合达标占比。delay 取该段末时刻，失败计 20 s。div 为水平误差曾大于 10 m 或中止。bad_tail 是中止或末 250 点航向 RMS 超 30° 或水平 RMS 超 0.5 m。summary 的 gain/loss 是相对列名前缀方法的得失次数，winrec/loserec 是先在每条内算净得失后的记录数。minLOO/maxLOO 为每次去掉一条后的最小和最大差值，不是置信区间。

## 计算与核验

1. [new](evidence/new.csv)、[old](evidence/old.csv)、[integrate](evidence/integrate.csv) 由 trial.py 生成。Y 的精确公式限于在左雅可比中保留竖轴旋转、在 w 中保留所有相关项的代理观测。G 的左雅可比保留三轴，F 另保留非线性距离差。F/G 全段使用 9×2^5 Gauss–Hermite，前轮 L/F 复用上轮同阶结果，EE 复用 basin_audit 存档。前轮 F 在 output_lift 升阶成败相同。追加 F/G 未全量升阶。六维 UT 用 α=0.5、β=2，CK 用 α=1、β=0，κ=0。二者都按竖轴、其余旋转和线性标签位移的顺序 Cholesky 分解。不同平方根可以改变非线性结果。
2. [ukf_new](evidence/ukf_new.csv)、[ukf_old](evidence/ukf_old.csv)、[sensitivity](evidence/sensitivity.csv)。manifold.py 使用 UKF-M 传播名义均值及逆回缩点二阶矩、相同离散切空间 Q、31 点观测，保持 NIS 25 和 Huber 2。KA、KG 分别用世界加性平移和有限群平移，姿态均为 SO(3) 指数。α=0.25、β=2、κ=0。KG 与 KA 用各自重置微分，KN 去 KG 显式重置，KS 仅改 KG 的 α 为 0.1。KN、KS 是数值敏感性对照。没有按场地调参。CK 的大量失败按原样保留，不以其为主要强基线。
3. [law](evidence/law.csv) 和 [radial](evidence/radial.csv) 冻结 L 的 560 个输入先验。law.py 的 same_cross 保持同一原始竖轴随机变量，只改变物理状态表达。rms_prior 为同切向点分别按加性与群平移生成两套观测的配对 RMS 差除噪声标准差，依赖配对方式，不是两个边缘分布的最小运输距离。scale 是标签水平位移 RMS 比。sphere.py 独立用球面积分与三轴 Gauss–Hermite 核查。每行数值为均值、方差及互协方差逐分量差值绝对值最大值，不作统一物理量解释。
4. [validation](evidence/validation.csv) 是 98 个先验上的 SciPy 独立旋转和 16 点指数积分检查，检验传播、观测、协方差与降维公式。只证明公式实现符合指定规则。没有证明高斯闭合正确。
5. [conditional](evidence/conditional.csv) 是看过初步结果后追加的标准一维五点、九点求积。沿用 Y 的代理观测，先消掉线性条件分布。此对照检验是否需要闭式计算。其余严重失效含 C5 的 D12 +90°。追加 [paired](evidence/paired.csv) 沿用 output_lift 的 A、EA、EF 做交叉对照，未加入主表。F 与 A 匹配群更新，EF 与 EA 匹配加性更新。同一行使用相同的生成分布规则，后续先验随轨迹而变，未声称全段后验物理相同。
6. 仅 [timing](evidence/timing.csv) 为串行计时。其余单行秒数受批处理并发、进程和 JIT 影响。单线程测量排除数据加载与指标计算，每条预热一次后交错五次。不要把本机数值视作机载实测。

## 复算

在仓库根目录使用 Windows PowerShell。项目 .venv 和原数据依赖见 basin_audit，已有逐行结果只需最后一条命令。完整运行约数分钟至十几分钟，按物理录制报告进度。仅会重建本研究的表和图。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$d='imu-uwb-inekf/experiments/group_moments'
$py='.venv/Scripts/python.exe'
foreach ($arg in 'core','full','ukf','check') {
    & $py -B "$d/trial.py" $arg
    if ($LASTEXITCODE -ne 0) {throw $arg}
}
foreach ($script in 'conditional','paired','rare','law','sphere','validation','benchmark') {
    & $py -B "$d/$script.py"
    if ($LASTEXITCODE -ne 0) {throw $script}
}
& $py -B "$d/results.py"
~~~
