# 陀螺仪零偏的几何边界和实测后果

[中文报告与证明](../../../tex/gyro_boundary/gyro_zh.pdf) · [运行前约定](protocol.md) · [文献与优先权](priority.md)。研究基线 650449d。独立对照，不改生产滤波器。24 次真实录制均来自开发数据，1 次中点重启/录制。不可将不同初值、算法或样点当独立重复。

## 重建

Windows PowerShell 在仓库根目录使用项目 Python。UTIL 读取 E:/datasets/dataset/flight-dataset 的 csv-data 和 survey-results。Delft 与 ISAS 读取 agent/codex/acquisition_challenge_20261113 的原 streams、scoring，若没有，先按 [Delft](../acquisition_challenge/README.md) 和 [ISAS](../acquisition_challenge/isas_data/README.md) 的数据导出步骤重建。只用 recovery、开头历史及 Walk1 训练标定，不读任何旧算法输出或干预初值。需要 NumPy、Pandas、SciPy、Numba、Matplotlib、PyYAML，图用 Microsoft YaHei。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$dir='imu-uwb-inekf/experiments/gyro_boundary'
foreach ($step in 'check','batch','replay','mechanism','stress','reference','summary') {
    & .venv/Scripts/python.exe "$dir/$step.py"
    if ($LASTEXITCODE -ne 0) { throw $step }
}
~~~

在 tex/gyro_boundary 中以 XeLaTeX 编译 gyro_zh.tex。summary.py 只依赖已保存的实验表及模块导入，重建派生表、断言与图。首轮 NumPy/Numba 环境见仓库，Numba 首次有编译时延。

## 审查入口

- panel.py 读数据、计算 100 Hz 中点积分及真实增量导数。UTIL 转 SI，以设备时间交集的中点起算。TDoA2 只留正向环，TDoA3 保留全部方向，两者同一有序对间隔至少 80 ms。绝对测距用旧协议已校准值。无线时刻上取整到 10 ms 网格，最多延后不足 10 ms。IMU 分别裁到 5 和 15 秒再插值，纯离线实验，段内可用后一个样点。姿态参考不进滤波或拟合。
- batch.py 生成 [96 行拟合](evidence/batch.csv) 和 [增量检验](evidence/sensitivity.csv)。x 顺序为姿态、速度、位置、加计偏置、可选陀螺偏置。s0…20 保存联合解末刻展平旋转、速度、位置、陀螺、加计偏置。converged 为四起点收敛数，未达上限前的当前解同样参与最小代价选择。joint 的 drift15 留空以防前段重用。delta 是更换零偏导致的相对变化，remainder 是姿态一阶外推的测地残差。
- replay.py 的 [408 行主表](evidence/replay.csv) 含四源乘四几何与历史冻结 ESKF。TG 为文献群作用的受控实现。物理一阶离散传播、标量测量和物理先验统一，未逐项复刻各篇论文的噪声、虚拟输入、输出创新及调参。E、SE、TFG 为 15 个活动状态，用 3 个零方差占位维统一计算。TG 的虚拟速度偏置以零均值零方差进入，有限重置后可非零。angle 为完整姿态角度，retro 为末端零偏回代后段的相对姿态误差，rmse 为后 1000 点三维位置均方根，max_step 为单次最大角校正，virtual 为虚拟量末值模。无 Delft 测姿。
- mechanism.py 生成 [干预](evidence/ablation.csv) 与 [固定姿态初值、加计零偏取零的位置敏感性](evidence/position_change.csv)。arm 和 reset_method 为均值/重置，交叉组合故意不匹配，不能当候选滤波器。stress.py 生成 [先验](evidence/priors.csv)、[非线性见证](evidence/witness.csv) 和 [秩](evidence/rank.csv)。这些追加检验均为事后诊断。free 不含任何初态先验，physical 仅去掉陀螺先验，弱方向由联合解导数决定，正负号任意。signal 为两个偏置对后段纯积分的预测角距离。Fourier 只做数学单元测试。
- reference.py 的 [参考代理](evidence/reference.csv) 以 0.5 秒间隔拟合相对旋转，测姿平移 ±20 ms 作敏感性，同一前缀筛选点附近 ±40 ms 参考弧段求平均体角速率。仅事后使用。check.py 输出 [数值误差](evidence/checks.json)。[配对表](evidence/pairs.csv) 的差为 TG 减对照，取绝对值不超过 1e-8 为数值平手。[分组表](evidence/panel.csv) 为分别取中位数。

真实物理偏置未直接测量。相对姿态、参考拟合偏置及位置后果不可互换。开放回放没有新失测数据，不能外推可靠恢复率。
