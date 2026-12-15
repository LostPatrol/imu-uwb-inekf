# 共同偏移、最短平移与速度反馈

[中文报告与推导](../../../tex/common_guard/guard_zh.pdf) · [先行约定](protocol.md) · [条件对照](extension.md) · [按来源的结果](evidence/results.csv) · [方向响应](evidence/survey.csv) · [事件干预](evidence/response.csv)

复用 [orbit_recovery](../orbit_recovery/) 的真实录制与 R 四分支。只改变实验，未改生产默认。共同超差指水平真值到四路位置凸包的距离 h 大于 20 cm。主方案用过去两秒测距及 IMU 独立求位置、姿态、速度和剩余偏置，连同每次拿掉一条链路重新求解的位置构成候选集。用两组最近位置差确定方向，水平平移到保护间距。按测试来源整体留出标定。联合成功要求确有共同超差且四路平方误差减少量都不小于平移长度的平方。

主方案在 InEKF 上联合成功 16/38。追加按方向保护和预测检验后为 20/22，覆盖 266 次共同超差中的 20 次。拿掉一个场次后 4/6，修正前后均有 243 次共同超差。另一项独立于报警的实验中，1,531 个定时样本在干预 0.95 秒后，全部水平方向的局部响应均为负的样本，InEKF 1,476，ESKF 1,475。逐包钳制速度均值后两组均为 0。这是诊断，不建议运行时钳制速度。本轮没有证明通用可靠恢复或 InEKF 独有优势。

## 复现

项目根目录的 PowerShell。用项目 .venv，Python 3.11。仅从归档重算汇总、图与校验需 NumPy、pandas、Matplotlib、微软雅黑。编译报告使用 XeLaTeX。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$d='imu-uwb-inekf/experiments/common_guard'
$py='.venv/Scripts/python.exe'
foreach ($script in 'metrics','diagnose','figures','verify') {
    & $py -B "$d/$script.py"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
Push-Location tex/common_guard
try {
    1..2 | ForEach-Object {
        & D:/Texlive/2026/bin/windows/xelatex.exe -interaction=nonstopmode -halt-on-error guard_zh.tex
        if ($LASTEXITCODE -ne 0) { throw 'xelatex' }
    }
} finally { Pop-Location }
~~~

原始重算会覆盖证据。先按上一轮 README 准备 E:/datasets、现有标定与 NumPy、Numba、SciPy、PyYAML、rosbags 等依赖。agent/codex/orbit_recovery/cache 下 input、ref、bank、trial 四类文件各 143 个。缺少时先执行上一轮 stream.py 和 trial.py。以下命令使用同一套环境变量。survey 和 response 各约一至两分钟，使用已有过程缓存从 proposals 开始全量约数分钟。

~~~powershell
foreach ($script in 'proposals','archive','scale','conditional','strict','residuals','metrics','diagnose','response','derivative','survey','figures') {
    & $py -B "$d/$script.py"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
& $py -B "$d/verify.py" --raw
if ($LASTEXITCODE -ne 0) { throw 'verify' }
~~~

## 估计、标定与核验

- motion.py 对剩余 IMU 偏置求解析导数，姿态用有限转动。proposals.py 仅接收估计输入，按每秒的过去两秒独立拟合，按链路删一。全量点已在旧凸包 20 cm 范围内时，增加点不能增大凸包距离，可跳过删一。没有足够包时弃权。archive.py 把真值与候选位置的差、基准发布者编号、航向达标掩码和候选间向量存入 errors.npz，用于离线核对。
- policy.py 在不含被测来源的资料上估计保护量。实时动作函数 translate 只需要当前向量和事先标定的保护量。每臂的参数独立标定，不能混用。主模式 shared。zero 取零剩余偏置，split 放松为两个旋转，line 给标签拟合匀速，末端杆臂沿用姿态，single 不删链路。后缀 _raw 取零保护。whole 在相同触发点移动完整间距。strict 要求方向余量，ten 对比 10% 单元失效目标。prior 用上轮半秒预测检验和原独立分支的最近平移，prediction 改用本轮删一几何，combined 再叠加固定标定保护。
- scale.py、secondary.py 与 conditional.py 为追加探索。count 为标称尺度除以包数平方根，info 和 loose 取同一状态下的共享和放松旋转方向尺度，info_gate 叠加上轮原始半秒预测检验。标定和验证使用过的数据不构成盲测。motion 固定旧赢家运动，short、long 分别改用半秒与两秒。cv 只用旧速度，static 不计运动，velocity 自由重估速度，bank 汇集旧四路的条件运动，union 再要求条件运动与独立拟合的联合凸包仍有间距。旧运动受历史 UWB 影响，不作单故障绝对保证。
- disks.py、strict.py 检查是否存在令每个旧位置对每个新位置都合格的最小平移。disk_shared 预留几何余量的一半，disk_near 不预留。feasible.csv 中 covered 为真实位置在预留范围内，success 为本来共同超差且处理后全部达标。几何可行不保证真实覆盖。
- metrics.py 中 GG、EE 对应 InEKF、ESKF。first 是 5 至 30 秒，later 是 30 至 60 秒，右端不计，both 按每条录制所有有效点合并。act、hit、safe、worse 分别为动作、命中、联合成功和至少一路变差次数。now 为决定时刻，hold 为随后一秒保持输出平移。hbad、after 统计共同超差，fix、harm 对原赢家判读。m_ 前缀按录制、统计单元、来源等权，sq 为先逐录制开方的水平 RMSE。omit.csv 逐行排除一个统计单元。未参考的点不计入评分。
- response.py 保留协方差、链路历史及原赢家选择，逐事件独立向四路后验注入平移，按真实输入重放一秒。derivative.py 沿 InEKF 触发方向给两组做局部微分，固定 0.95 秒时原赢家的编号。survey.py 在 t=5,10,… 时固定当时赢家，整个 0.95 秒不换路，使用保存的 R 模型后验、协方差、衰减时间和历史。clamp=0 为原反馈，1、2、4 分别恢复无干预的速度、姿态、偏置均值，7 为三者。low、high 是末时刻二阶对称矩阵的最小与最大特征值，hiNN 是相应百分之一秒时刻的最大特征值。控制干预是响应诊断，未以未来输入决定是否修正。
- link_time/network.py 的可选参数仅供上述响应实验，旧调用保持原义。verify.py --raw 核验偏置雅可比、同点嵌套、时序截断、几何等变、投影最优性、源外标定及反馈数据。数值检验只覆盖指定条件，无法替代新环境或长期连续干预测试。
