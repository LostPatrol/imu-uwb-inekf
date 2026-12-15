# IMU 传播与 UWB 跨链路历史

[九页中文报告](../../../tex/link_time/links_zh.pdf) · [先行约定](protocol.md) · [追加方案](extension.md) · [几何](evidence/geometry.csv) · [来源结果](evidence/results.csv) · [配对区间](evidence/paired.csv) · [报警](evidence/detection.csv) · [后段](evidence/later.csv)

上一轮 [common_action](../common_action/) 已证明共同平移的最优最小收益与候选凸包距离相关。本轮固定原四路 Cauchy 2 为 B，比较有符号偏差、尺度自适应、纯跨锚对历史与强对照，全部采用真实时间顺序，无延迟发布。只新增实验，未修改生产算法、原文或备份。

**主要结论**　G 直接建模共享锚点偏差，InEKF 的 20 cm 共同超差从 3364 点增加到 4232 点。R 按本链路相对全网的历史尺度分数调整下一包，降到 2294 点。只用本链路的 S 为 2169 点，协方差匹配为 2240 点。R 在五来源的主段 RMSE 均值均较 B 下降，但 Myhal 几乎持平。ESKF 有相近收益。新方案没有解决高动态发散，也没有确立 InEKF 的独有优势。

## 复现

在根目录运行 Windows PowerShell。环境采用项目 .venv，Python 3.11 与 NumPy、Numba、SciPy、pandas、Matplotlib、PyYAML、rosbags。数据口径见 [radio_ambiguity](../radio_ambiguity/README.md) 的 E:/datasets、标定文件和原始包筛选规则。复用 [motion_transfer](../motion_transfer/)、[gyro_boundary](../gyro_boundary/) 的姿态、物理雅可比与重置。绘图需要微软雅黑。

仅使用已归档证据可重建汇总、图及核心数学检查。报警与运行时间表保留归档版本。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$d='imu-uwb-inekf/experiments/link_time'
$py='.venv/Scripts/python.exe'
foreach ($script in 'tables','cycles','predictive','figures','check') {
    & $py -B "$d/$script.py"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
~~~

原始复查会覆盖本目录证据。前一轮的 bank.py 产生冻结的 B 快照和新息，用于独立核对及窗口诊断。本轮所有方法都从原始文件重新构造估计输入。过程数据保存在 agent/codex/link_time/cache 与 agent/codex/common_action/cache。每组 143 条双臂四分支全回放约 40–100 秒，完整串行运行需要数十分钟。后段会从起点重放，逐条核对主段。只改评估口径时可以直接执行 evaluate 和 tables。

~~~powershell
function Invoke-LinkExperiment {
    param([string]$FileName, [string[]]$Options=@())
    & $py -B "$d/$FileName.py" @Options
    if ($LASTEXITCODE -ne 0) { throw $FileName }
}
Invoke-LinkExperiment '../common_action/bank'
Invoke-LinkExperiment 'dataflow'
Invoke-LinkExperiment 'network' @('B','G','L','W','fast','slow','weak','strong','R','H','X','U','S','narrow','short','long','contrast','rate','match')
Invoke-LinkExperiment 'exchange'
foreach ($group in 'B_G_L_W_fast_slow','weak_strong','R_H_X_U','S_narrow_short_long','contrast_rate_swap','match') {
    Invoke-LinkExperiment 'evaluate' ($group.Split('_'))
}
Invoke-LinkExperiment 'continuation'
Invoke-LinkExperiment 'breakdown'
foreach ($script in 'cycles','predictive','tables') {
    Invoke-LinkExperiment $script @('--raw')
}
Invoke-LinkExperiment 'figures'
Invoke-LinkExperiment 'check' @('--raw')
Push-Location tex/link_time
try {
    1..2 | ForEach-Object { & D:/Texlive/2026/bin/windows/xelatex.exe -interaction=nonstopmode -halt-on-error links_zh.tex }
} finally { Pop-Location }
~~~

## 读表与可辨识边界

- dataflow.py 复用启动 0.6 秒和 100 Hz IMU，节点位置只用作固定标签。数组为录制中已知的锚与锚对预分配空间，尚未出现的列不影响其余状态。相同网格按包顺序处理。5 至 30 秒前按 20 Hz 评分，另取相同区间的整秒读出。143 条，Myhal 先按 19 台次再按 5 场平均，共 129 单元。UTIL 拆为 TDoA2 和 TDoA3 展示，合并时不能再加这两个子组。每种 arm 各有 71407 个有效主段点。GG 为 InEKF，EE 为 ESKF。
- network.py 的 G/L 在物理误差协方差旁维护位姿与无线偏差交叉块、无线偏差块。对角初值取单包原方差的四分之一，白噪声保留四分之三。观测方向沿用距离到 b 减距离到 a。L 把反向记为同一链路的负方向，G 则按两个锚点的单位行之差除以根号二。记忆 1 秒，fast/slow 取 0.2/5 秒，weak/strong 相关比例为 1/16、1/2。W 和 narrow 仅把测距标准差乘 1.5 和 0.7。
- 追加的尺度统计量用本包未调权的标称方差计算。分支各自递推。U、S、R、H、X 和 match 公式见报告第 6 页。X 去掉同锚对的显式历史，但 IMU 状态本身仍融合过它。TWR 的 L=G、H=R、X=B 直接共享结果，实测重跑核验等价。short、long 分别把 R 的遗忘时间改为 0.2 和 5 秒。contrast、rate 分别仅用 R 的链路对比项、计数项。swap 使用另一套滤波器按同一时序、同一航向编号生成的 R 权重，接收方独立滤波与选路。exchange.csv 按录制汇总日志权重之差和相关性。
- evaluate.py、tables.py 中，records 文件记录每条录制、采样率、时段和方法的统计。rms_xy 为当前赢家，rms_fixed 固定 B 的赢家编号，rms_xyproj 为把新位置到 B 凸包的残差加到旧赢家。h 是真值到位置凸包的距离，bad 为 h>20 cm，prob10/30 改阈值。after 是统一平移 B 四路后仍超差的比例，gain 为各支平方误差降幅的最小值，move 为平移超过 1 微米，improved 取最小收益超过 1e−10 m²。J 要求航向误差不超过 15° 且水平误差不超过 20 cm。counts 合并时点计数，results 在来源内等权平均单元，paired 为方法减参照，interaction 为 GG 改变量再减 EE 改变量。95% 区间按单元配对重抽样一万次，未校正多重比较。
- detection.csv 比较对 B 共同超差的逐点排序，step 分数以方法名表示，dev 是同一赢家过去一秒逐包鲁棒代价均值，std 是水平标准差合成量。5 cm 报警阈值为说明性选择，未作概率校准。predictive.py 在固定 B 新息流上每次用包前赢家作预测，U/R/H/X 是相对 B 的平均单包代价变化。mse3 预测下一有界分数，用截距、全局历史与相对链路历史，mse4 另加排除同边的 X。回归只用其余四个来源的二阶矩，按来源等权。TWR 的 X 恒为零，训练系数仍可能改变，不能用其预测差主张存在跨锚对增益。
- cycles.py 在两个 TDoA 来源的过去窗上将观测统一方向，先分解同边变化与跨边环响应，再比较纯平移两列观测导数的平方和。plain 等包权，rob 以当前轨迹的原始残差冻结 Cauchy 权重。Retain 是消除常值锚点偏差后剩余比例，Fraction 是剩余中跨边贡献，Finite 使用四种有限预测差，未改动测量值。比值先在单元内用平均能量之比，再按来源平均。另用报告中的九参数先验对位移、速度、旋转做一次线性求解，服从上一轮的共同水平投影。此项仅诊断。
- continuation.csv 记录新增的连续后段，later.csv 合并已有 AAU 后段。只要求传感器和参考时间覆盖至第 60 秒，有效点按原规则筛选。breakdown.py 选 B 在新增后段最差的录制核验，不排除该记录。gyroMisfit 为每秒内有效 100 ms 相对转角误差的中位数，单位度。仅比较去标定陀螺积分与参考姿态，不能唯一判定故障来源。timing.csv 是预热后单线程四分支的三次中位数，不含硬件 I/O。check.py 还验证同步极限、加权分解、增广 Joseph 更新、存档、将来输入隔离、世界坐标变换和距离差反向。

## 查新边界

检索公开全文、预印本、出版页和摘要，未穷举专利或所有付费全文。原论文与上一轮文献沿用 [共同作用报告](../common_action/README.md)。当前可核查的区分有三点。

1. [群仿射传播](https://arxiv.org/abs/1410.1465)、[扩展位姿惯性预积分](https://arxiv.org/abs/2003.03908)和[左右不变滤波坐标等价](https://arxiv.org/abs/2506.01514)已有系统分析。坐标等价需要物理轨迹和映射匹配，不保证整机等价。
2. [TDoA 空间投影](https://arxiv.org/abs/1509.02380)、[图上相对测量](https://arxiv.org/abs/0904.2863)与[分离偏差估计](https://digitalcommons.njit.edu/fac_pubs/16495/)已有理论基础。候选贡献是跨锚对新增项随采样分布和轨迹变化的显式界，并给出有限群作用与实测反例。尚未确立优先权。
3. [UWB 残差故障检测](https://www.sciencedirect.com/science/article/pii/S0263224121003456)、[NR-UIO](https://pmc.ncbi.nlm.nih.gov/articles/PMC8659580/)、[逐锚置信和协方差自适应](https://www.mdpi.com/1424-8220/26/16/5215)与[得分驱动时间序列](https://doi.org/10.1002/jae.1279)限制了算法新颖性。match 是同滤波核内的协方差匹配对照，未复现相关论文的完整车辆系统。现有实验支持分离几何与尺度信息的研究价值，未显示某一加权法通吃或 InEKF 独有的性能优势。
