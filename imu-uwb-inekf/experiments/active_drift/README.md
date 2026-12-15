# 失测分歧与主动对准

[中文推导与结果](../../../tex/active_drift/active_zh.pdf) · [文献边界](priority.md) · [首轮设计](protocol.md) · [追加条件](extension.md) · [指标表](evidence/scores.csv) · [实测回放](evidence/real.csv)

**结论**　相同角输入和规定速度、位移矩下，只有不同陀螺常偏能让两条轨迹的终点分歧依赖平移过程。具体分歧仍会受初态和其他偏置影响。有限相对旋转可以消去未知平移历史。局部协方差设计在两种物理匹配的坐标中等价，主组 24/24 和普通终点设计同选。宽航向先验下，主动动作的收益随滤波器发生反转，实测未证普遍优势。独立于生产默认值。没有实机控制。

## 运行

基线 7f858ac。根目录 PowerShell 和项目 Python 3.11。NumPy、SciPy、Numba、Pandas、PyYAML、Matplotlib、微软雅黑。底层使用已跟踪的 [gyro_boundary](../gyro_boundary/) 的 panel.py、replay.py 与其原有依赖。仅读取 UTIL 的 E:/datasets/dataset/flight-dataset/{csv-data,survey-results}。录制清单以本机 79 个 CSV 为准，16 个反事实对按旧版 batch.csv 选名再重新拟合。仅复核归档结果时直接执行 check.py、analyze.py、figures.py。check.py 用到锚点坐标。论文图和表无需原始录制即可由后两项再生。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$d='imu-uwb-inekf/experiments/active_drift'
$py='.venv/Scripts/python.exe'
foreach ($step in 'check','recordings') {
    & $py -B "$d/$step.py"
    if ($LASTEXITCODE) { throw $step }
}
foreach ($extra in @('main','closed')) {
    $options = @()
    if ($extra -eq 'closed') { $options = @('--closed') }
    foreach ($step in 'plan','sample') {
        & $py -B "$d/simulation.py" $step @options
        if ($LASTEXITCODE) { throw $step }
    }
}
foreach ($step in 'analyze','ablation','transfer','flight','factor','excitation','figures') {
    & $py -B "$d/$step.py"
    if ($LASTEXITCODE) { throw $step }
}
Push-Location tex/active_drift
try {
    1..2 | ForEach-Object {
        & D:/Texlive/2026/bin/windows/xelatex.exe -halt-on-error -interaction=nonstopmode active_zh.tex
        if ($LASTEXITCODE) { throw 'XeLaTeX' }
    }
} finally { Pop-Location }
~~~

## 计算与证据

- geometry.py 给出固定候选对的精确离散分歧、信赖域极值、固定名义姿态的一阶未来映射、两种坐标下独立递推的信息矩阵。check.py 对照逐步积分、中心差分、零创新 Riccati、平移和旋转世界系。检查值为浮点数，跨机不要求逐位相同。
- simulation.py 的场景为布局 L1–4，P0–2 取 [0,0,1.3]、[-1.2,0.7,1.1]、[1.4,-0.8,1.7] m，S0、S1 为先验。动作 r0–3 分别绕 x、y、z、归一化 [1,1,1]，t0–3 水平方向每 45° 一个。位置脉冲由 sin⁴ 的二阶差分消掉常数和线性矩并归一到 1 m。主模拟真值初始姿态为 I、常偏为零，以目标轨迹作名义设计中心，蒙特卡洛扰动估计器初始均值，不假装实机知道真值。每步 10 ms，偶数步轮流测环上一个有向锚对。对准期间 IMU 为理想输入，P 无过程噪声，白噪声标准差 0.15 m。混合组另加每链路常值标准差 0.09 m 和独立 4% 的正负 0.6 m 异常。两滤波器统一两倍创新标准差外线性放大测量方差。仿真滤波器按物理坐标传递群重置导数。
- plans 与 plans_closed 共 816 行，局部代价越小越好。D 为先验白化信息负对数行列式，E 为负最小特征值，Bias 为按先验方差归一的六零偏后验迹，Now 为当前位置标准差合成值。Robust 对未来不确定平移取最坏 RMS，Nominal 代入最低能量轨迹，Mean 对单位球面六轴等权。ms 是含双坐标核验的离线时间，Mean 列仅在追加试验中参与选路。idxmin 以动作枚举顺序处理平手。记录每场景不同的被选动作，不为相同动作重复回放。draws*.csv.gz 按行存 [中心终点误差向量, 三列路径响应] 的 3×4 矩阵和停测时位置、姿态、降权次数。seed 是场景内抽样序号。方法、动作、噪声条件、两个任务中相同编号共享随机源，不计独立样本。
- analyze.py 的 worst 是同场景同方法全体样本在共同的三维路径参数上最大化后的终点 RMSE，**不同方法允许取不同最差方向**。avg 为球面均方后开方，base 为共同名义路径。p95 使用该方法最差方向，先按场景求分位数再取均值。paired 表为 base 列方法的 Robust 减指定策略，min_leave/max_leave 是删一布局敏感性。interaction 为相对静止的 RMSE 改变及其差。
- recordings.py 使用已有的中点数据导入约定，TDoA2 正向环、3 全方向。反事实的拟合与自然回放同一有序对至少隔 80 ms，反事实最终计算另取完整频率。witness 中 radio_rms = 0.1 D / √n，e50 等单位毫米，噪声假设只用于理想二元试验。开头历史估陀螺偏置，中点前 1.5 s 估倾角。中点后 0.6 s 的匀速拟合给天线位置、速度，零航向，随后 5 s 融合及 6 s 人为停测。复用原始离线插值，存在跨界邻近 IMU 插值和 10 ms 无线取整，未作流式延迟承诺。估计时不使用动捕。过程噪声标准差系数按姿态、速度、位置、陀螺、加计为 0.005、0.08、0、0.0001、0.002。中断评分只传播初态误差。bias 为六偏置方差原始迹，单位混合，仅诊断。每次记录取一窗，同布局和轨迹有相关性。
- ablation 与 transfer 为看过首轮的机制核查。四布局中心用新随机流各 96 样本，同一组随机数跨 x 和 y 任务。EE、GG 为匹配均值和重置，EG、GE 只作交叉干预。offset 保存各文件相对自然初始航向额外 ±0.55 rad 和零，保持天线初值；excitation 考察两方向平方平均再开方的误差差与去历史偏置后横轴角速度 RMS 的秩相关。
- flight、factor 为追加推力约束仿真。5 s 的 p1 是 sin⁴ 脉冲，p2 再乘一个余弦周期。两端离散修正满足零速度及回原位。机体 z 轴对准加速度减重力，转轴垂直于运动平面。已知未来 6 s 五次曲线沿 x 移动 4 m，传播实际名义雅可比。9 个候选只回放入选、悬停、p1d0、p1d2。factor 固定 p1d3 与悬停，中心位置 4 布局同一随机流改变航向、竖轴零偏的初值抽样与相应先验；和 flight 的宽宽条件重复。均为事后诊断，不等价于飞控闭环、不同日期或新硬件。
