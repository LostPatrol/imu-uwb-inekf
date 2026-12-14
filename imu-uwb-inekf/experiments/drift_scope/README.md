# 两包航向偏移与位置稳定性

[七页研究报告](../../../tex/drift_scope/scope_zh.pdf) · [回放前约定](protocol.md) · [事后检验](extension.md) · [上轮 UTIL 核查](../capture_audit/README.md)

目标是核实两个推导能否解释和预测实际滤波行为。所有回放从光学辅助初态开始，未添加初始航向误差。这里没有更改生产估计器和作者代码。半秒主时点的重表达检验与真实坐标下的精度分开报告。窗口来自同一批已开发数据，不能作为独立冷启动或盲测。

## 复现

从仓库根目录运行 Windows PowerShell。仅从 CSV 重建统计与图时运行第一段即可，无需下载外部库或数据。使用本项目 Python 3.11，NumPy 1.26.4、Pandas 3.0.6、SciPy 1.17.1、Matplotlib 3.11.2，字体 Microsoft YaHei。完整重放还用 Numba 0.61.2、pyquaternion 和项目环境中的 Navlie 依赖。

~~~powershell
$py='.\.venv\Scripts\python.exe'
$dir='imu-uwb-inekf/experiments/drift_scope'
& $py -B -X utf8 "$dir/summary.py"
~~~

外部数据使用 [Myhal 原仓库](https://github.com/Williamwenda/uwb_tdoa_sys_dataset/tree/f5697fe934ed4c3b653c2a21d274a92740466b0f) 的 uwb_csv_dataset，放在 E:/datasets/myhal/ 下。仅用 myhal_data_1 和 myhal_data_2 内的追踪器记录及 survey。筛去无效光学姿态，各流时间戳排序，同一时间留首项。按 general_param.txt 取杆臂 (0,0.03,0) m，主分析方差 0.025 m²，另核查 0.01 和 0.13。按 B 减 A 计算距离差。

[evidence/myhal_calibration.csv](evidence/myhal_calibration.csv) 为本项目之前用布局一第一场五台设备单独标定的冻结输入。用角速度匹配延迟与装配角，估计陀螺偏置及基于光学位置二阶差分的加计偏置。读取时光学时间减 lag，姿态右乘 q（xyzw），扣除以 SI 表示的 bg、ba。没有在本次五场上重拟合。光学位置近似 IMU 位置。第一场之外的旧实验也用过这些记录。

独立回放用 [Navlie](https://github.com/decargroup/navlie) 与 [pymlg](https://github.com/decargroup/pymlg) 的固定提交。仅在本机过程目录准备下列文件，不将依赖加入仓库。

~~~powershell
$ErrorActionPreference='Stop'
$tmp=New-Item -ItemType Directory -Force -Path 'agent/codex/drift_scope'
$rev=@{navlie='79c46466d09a69adfb4f879eb8f6ac531a059ec9';pymlg='8e6dc5ea61327ddfc2c8c1d16f276ae829f22db8'}
$hash=@{navlie='AF02E254A3D1B38C75BD17BCA404BD5C5BFFE6FF3197B8F8A22DE79D24C506DC';pymlg='2BCD9B0C8EA6EFF39DE20D4EDC7701D03F1C1E1BA03A90A9A70D640DD542AB8A'}
foreach ($r in 'navlie','pymlg') {
    $sha=$rev[$r]
    $z=Join-Path $tmp.FullName "$r.zip"
    if (!(Test-Path -LiteralPath $z)) {
        Invoke-WebRequest "https://codeload.github.com/decargroup/$r/zip/$sha" -OutFile $z -TimeoutSec 60
    }
    if ((Get-FileHash -LiteralPath $z).Hash -ne $hash[$r]) {throw "Archive differs for $r"}
    if (!(Test-Path -LiteralPath (Join-Path $tmp.FullName "$r-$sha"))) {
        Expand-Archive -LiteralPath $z -DestinationPath $tmp.FullName
    }
}
$py='.\.venv\Scripts\python.exe'
$dir='imu-uwb-inekf/experiments/drift_scope'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
foreach ($step in 'transfer','independent','pairs','dynamics','conditional','check_case','support','variance','summary') {
    & $py -B -X utf8 -u "$dir/$step.py"
    if ($LASTEXITCODE -ne 0) {throw $step}
}
~~~

图生成在 tex/drift_scope，在此目录用 XeLaTeX 编译 scope_zh.tex 两次。报告正文为人工撰写，统计表的精确数值见 CSV。

## 实验对应关系

- streams.py、panel.py 从记录的首个公共整秒起，每五秒生成一个不重叠窗。transfer.csv 有 299 × 5 行和两条 unscored，后者为 2-1 Emuman 的第 41、61 秒。按 session、device、start 关联。按窗估计，不按无线包数加权。
- [by_session.csv](evidence/by_session.csv) 汇总半秒自然角分组与换基结果。real 为原始世界基，mirror 为世界旋转 −2ψ₀。basis 为两次估计拉回后包角差绝对值，单位度。real_pos 为三维位置误差范数，单位米。group 为原群先验，physical 为物理独立先验，consistent_group、consistent 分别固定先验仅改观测导数，refresh 为 physical 逐无线包刷新缓存。原内核沿用上个事件在下一事件生效、常规预测间重复使用预测缓存的行为。评分取不晚于目标时刻的最后输出。末尾补 5 秒时标释放最后事件。原类对照见 direct.csv、case.csv 和 variance.py 中断言。前后按 capture_audit/inputs.py 校验备份摘要。
- [navlie.csv](evidence/navlie.csv) 使用原生 IMUState 左扰动、IMUKinematics、ExtendedKalmanFilter 及两个 RangePoseToAnchor 的差，仅自行定义量测差适配器，选 pymlg 自带 NumPy 后端。传播至实际事件时刻，持有上一条 IMU，NIS 99% 门控。保留独立时序、噪声实现与拒绝规则。半秒换基差可比较，不据精度差作算法优劣排序。
- [pairs.csv](evidence/pairs.csv) 和 [pair_comparison.csv](evidence/pair_comparison.csv) 仅用 physical、两种表达都接收前两包、两包间有 IMU 刷新的窗口。odd 为正侧增量减负侧增量的一半，toward 为原坐标增量乘初始角符号，负数表示初始转向朝零。pred 对应报告的 O，raw 是不扣除首包位移的预测，null_pred 只用其余四场半差中位数。方向统计不等同于恢复。by_session 的 negative、inward 按 −1e−8 度阈值抑制舍入噪声。
- [sensitivity.csv](evidence/sensitivity.csv) 中 stable 是通过分支和两步长检查的窗，matched 要求两时点皆合格，dense 要求该时点合格且每包的光学插值间隔均不超过 0.1 秒。full 表示完整位置导数最大奇异值，分支改变者仅保留原始差分。fixed、vary、tilted 的输入为各个原始 TDoA 时刻的光学几何，无门控。conditional 则按实际估计、缓存与门控路径冻结增益，使用群指数公式。实现极小角近似不作为精确指数等式的一部分。有限样本 alpha 和 log_norm 仅作描述，复根条件与渐近假设不能从短窗确立。
- [case.csv](evidence/case.csv) 为直接调用作者类的自然首窗核对。case_trace.csv 仅跟踪 physical 的条件递推。variance.csv 比较两种先验、三档方差下的半秒原行，记录了 299 × 2 × 3 行。原始传感器流、Navlie 源码和缓存未纳入提交。
