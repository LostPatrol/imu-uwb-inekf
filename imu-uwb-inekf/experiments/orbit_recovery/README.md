# 有限不变误差传播、共同偏移与非局部恢复

[九页中文推导及图表](../../../tex/orbit_recovery/recovery_zh.pdf) · [先行约定](protocol.md) · [主要结果](evidence/results.csv) · [逐录制结果](evidence/records.csv) · [持续段](evidence/episodes.csv) · [对照得分](evidence/restart.csv) · [几何反例](evidence/stress.csv)

当前只用于研究。旧组为 [link_time](../link_time/) 的 R，四个航向，物理切空间匹配的 InEKF 与 ESKF。沿用同一批 143 条实际录制，136 条可延续到第 60 秒。共同偏移 h 是水平真值到旧组凸包的距离。主段 5 至 30 秒，后段 30 至 60 秒，右端点不计。新分支在决定前 2.5 至 0.5 秒拟合，随后半秒只做逐包预测检验和递推。通过才接管随后一秒，原组继续。持续版允许保留上次接管者。没有更改生产默认。

主段 InEKF 共同超差 2294 点，累计负对数预测密度最小的发布者超差 3819 点。独立解接管后发布者超差 3738 点，仅重置协方差和历史为 3729 点。主段报警中 31/155 次存在共同超差。用全部重置对照及同目标局部解复核，主段 0 次、后段 13 次胜过全部对照，13 次来自同一条录制。实际结果尚不足以宣称独有性或普适性。

## 从归档证据复查

在项目根目录使用 Windows PowerShell 和项目 Python 3.11 环境。汇总与绘图需要 NumPy、pandas、SciPy、Matplotlib 和微软雅黑。以下只重新生成汇总、配对、诊断表及图。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$d='imu-uwb-inekf/experiments/orbit_recovery'
$py='.venv/Scripts/python.exe'
foreach ($script in 'tables','figures','check') {
    & $py -B "$d/$script.py"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
~~~

原始复算还依赖本机 E:/datasets 及既有校准、Numba、rosbags、PyYAML 和此前实验的模块与缓存。继承 [radio_ambiguity](../radio_ambiguity/README.md) 的标定与数据口径。全量复算会覆盖本目录证据。过程缓存位于 agent/codex/orbit_recovery/cache。试验机上试验支全回放约两分钟，首次构建原组及编译另计。

~~~powershell
foreach ($script in 'stream','trial','decide','holdout','evaluate','restart','exclude','stress','episodes','tables','figures') {
    & $py -B "$d/$script.py"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
& $py -B "$d/check.py" --raw
if ($LASTEXITCODE -ne 0) { throw 'check' }
Push-Location tex/orbit_recovery
try {
    1..2 | ForEach-Object {
        & D:/Texlive/2026/bin/windows/xelatex.exe -interaction=nonstopmode -halt-on-error recovery_zh.tex
        if ($LASTEXITCODE -ne 0) { throw 'xelatex' }
    }
} finally { Pop-Location }
~~~

## 实现与证据口径

- stream.py 按既有起算时刻重新生成输入、四路状态及独立评分参考。network.track 增加可选的状态记录并支持短段和无包输入。finite.py 做末端反向预积分、时间基消元、粗配准和阻尼迭代。trial.py、decide.py 只用估计输入，持续接管按同一轨迹前缀依次比较。
- evaluate.py 读参考离线评分。[decisions.csv.gz](evidence/decisions.csv.gz) 中每行是一秒的候选原始表现，尚未按 active 切换。GG、EE 分别表示 InEKF、ESKF。t 为决定时刻，now 为该时刻参考是否有效，n 为随后一秒内有效点数。hh 指决定时 h 超过 20 cm，hbad 为整秒共超差的点数。first_* 只看决定时刻。yaw、att 是度数之和，speed 是三维速度误差模长之和，参考用 0.2 秒中心差分。err、err2 为水平误差及平方和。
- tables.py 按实际开关计算结果。results.csv 的 m_err2 是水平 RMSE，m_J 是联合达标率，先录制再单元再来源平均。计数列直接合计。fail、winfix、winharm 分别为发布超差、修复、误伤点数。after 是将新位置相对旧凸包的最短位移同时加给所有旧分支后的共同超差数，未反馈。sure 为报警时共同平移令四路都受益的次数。paired.csv 的上下限是逐单元剔除后的范围。
- bank、finite、local、fixed、line、retain、always 分别为旧赢家、独立初值、局部初值、固定旧姿态、无线匀速、持续接管、每秒接管。cross 交换 GG 与 EE 的触发时刻。zero、single 使用 0 和 log(20) 门槛。主门槛为 log(1200)，只在有分支恰好描述整段真实条件预测律时有模型层面的上界。
- 追加对照包括 holdout.py 的 refresh，保留事先选出的旧赢家状态，仅重置协方差与历史并单独检验。refresh_at_finite、finite_at_refresh 固定对方的时刻。restart.py 仅在原门槛通过后追加八个旧状态重置对照，所有对照都输过相同幅度才记为 reset。unique 再加旧赢家初始化的局部解，名称只表示通过追加比较。displaced 追加旧凸包外距离超过 20 cm。
- exclude.py 在旧组的水平 20 cm 邻域上搜索条件排除证据。cert 为两倍标称尺度，both 再需预测检验通过。exclusion.csv 只列出候选在邻域外的决定。steps 为正时是切平面次数，为负时对应求解器状态的相反数，-2 表示找不到满足消元约束的权重。负余量只表示未找到正证据。浮点运算未用区间算术验证。stress.py 在正证据上逐个去掉链路、添加惯导误差余量，并用参考状态检查条件。各次求得的余量是下界，算法找到正值即停，不可用不同权重的差直接估计旋转贡献。
- episodes.py 统计连续有效超差、发布平移与运行成本。提前一秒内有触发和段内有触发可重叠。check.py --raw 用真实前缀验证有限转动、放大等号、退化方向、雅可比、偏置界、奇异值支撑与截断因果性。追加试验均在已查看过的录制上完成。
