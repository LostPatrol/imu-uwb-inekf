# 批判性复现的独立贡献核验

[六页中文评估](../../../tex/critical_eval/audit_zh.pdf) · [优先权及反方意见](priority.md) · [初始范围](scope.md) · [追加覆盖记录](coverage.md)。仅评估正确实现，研究基线 ea2e8e2。复用 [basin_audit](../basin_audit/README.md)、[output_lift](../output_lift/README.md)、[group_moments](../group_moments/README.md) 的实测模型及档案。没有调用原作者的错误测量行，也没有修改旧滤波器。数据为回顾性使用，不构成外部盲测。新表与旧档案汇总分开。

## 结果入口

- [总体比较](evidence/flight.csv)、[72 条非手飞配对](evidence/flight_records.csv)、[每个角度](evidence/by_angle.csv)、[排名符号矩阵](evidence/signs.csv)、[布局敏感性](evidence/layouts.csv)。T、U、V 为 trial6、2、5，分别取四布局二协议，布局四取 traj1。这 24 条已在主组，另外 48 条见 [文件匹配](evidence/files.csv)。按本地 csv-data 下含 tdoa 且无 manual 的所有文件检查。初始 40 条与 72 条重叠 24 条，不能相加。全量非手飞按 4 个布局和 6 个 trial 形成 24 组。布局四每组有六条，其他每组两条。组内先平均，避免布局四过重。这里的分组是敏感性分析，不保证每组统计独立。
- [三档先验](evidence/widths.csv)。沿用 1、2、π rad 标准差与全部其余参数，三档各 72×15×2 个 20 秒回放。未针对任何场景选择最优参数。保留 180° 单点、±150°/±170°/180° 五点、30° 全圆网格与自然起点。主表 2 rad 另加 15° 移相网格得到 24 点全圆。±170° 不加入全圆。原 2 rad 比对 2160 行，达标相同，J 最大差 5.1e-12 以内。EE 和 L 均为原匹配一阶更新，由两套既有循环回放。width_check 中 cut=0 使所有观测走同一个解析行，数字 5 只选择加性位置与速度更新及其重置。6480 行中无中止或水平超 10 m 的轨迹。
- [40 条分层](evidence/grid.csv)、[逐条](evidence/records.csv)、[交互](evidence/factor.csv)、[逐条四格](evidence/factor_records.csv)。old 与 new 对应前轮 20 条和追加 20 条。M 取七条手飞，B 和 D 为同一批 Myhal 场次的不同追踪器。block 对 T/U/V 合并同布局 trial 的不同协议，对 B/D 合并同场设备，手飞各记一组。聚合的 24 个 block 和非手飞 24 个 trial 是不同集合。每次对分组或录制做一万次有放回抽样，报告差值的经验 2.5% 和 97.5% 分位，非总体保证，无多重性校正。半圈等子集有重合，不作独立样本。gain/loss 以格计，win/loss 对分组差值取符号，omit 为删一组极值。
- L 减 EE 代表一致群相对 ESKF 的差。capture 要求 50 Hz 连续 101 点航向误差 ≤15° 且水平 ≤0.20 m。J 是第 5 至 20 s 联合达标占比。stable 另要求末 250 点航向 RMS ≤30°、水平 RMS ≤0.5 m 且未中止。delay 为首次连续达标的末时刻，失败计 20 s。自然起点仅由传感器定姿，仍沿用 0.6 s 末的既有离线 IMU 插值。
- 四格中的 F、A、EF、EA 全部来自同阶积分档案，分别对应群/群、加性/群、群/加性、加性/加性，斜线前为观测积分的有限样本生成，后为注入和重置。obsG=F−A，obsE=EF−EA，retG=F−EF，retA=A−EA，interact=obsG−obsE。它们做事后分解，没有强行让每个时刻的物理后验相同。不同表达并非同时代表不同传感器信息。不要把非线性积分的差异等同于一阶增益的差异。
- [理论特例](evidence/exact.csv)、[先验分布核查](evidence/law.csv)、[汇总](evidence/distance_summary.csv)。真实输入在 L 轨迹的自然、半圈初态下各取首包以及 0.1、0.5、1、2、5、10 s 的下一次更新。对旋转和平移六维联合高斯及一个独立测量噪声维度使用两次独立扰动的 Sobol 点，首包各 131072，其余各 16384。对标量预测排序后在经验分布上计算二阶 Wasserstein 距离。noisy 在两表达中加入同一独立于状态的噪声点，排序后重新配对。repeat 为同一分布两次估计间距离取两个模型中较大值，不能当误差上界。首包 RMS 与距离单位均为该条配置的测量标准差。0.5 s 含噪声重复量级约 0.010，5、10 s 距离低于重复量级。这里没有根据观测真值挑选先验。
- 实现复查使用 [换基表](../basin_audit/evidence/checks.csv) 和 [Navlie 档案](../basin_audit/evidence/navlie.csv)。换基时正确行门控差为零。后者仅是四个半圈条件的独立软件核对，不等于复现完整的基线排名。两套主要回放循环共享数据、传播和重置代码。

## 复现

Windows PowerShell，在仓库根目录使用已有项目环境。前三个数据任务及宽度复算需要 [UTIL](https://utiasdsl.github.io/util-uwb-dataset/) 和 [Myhal](https://github.com/Williamwenda/uwb_tdoa_sys_dataset) 原始归档，路径分别为 E:/datasets/dataset/flight-dataset、E:/datasets/myhal/uwb_csv_dataset。若只核查结果与重绘，保留第二个循环即可。完整任务按录制报告进度，三档先验复算最耗时。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$dir='imu-uwb-inekf/experiments/critical_eval'
$py='.venv/Scripts/python.exe'
foreach ($job in 'grid_check','distances','complete_util','width_check') {
    & $py -B "$dir/$job.py"
    if ($LASTEXITCODE -ne 0) {throw $job}
}
foreach ($job in 'evidence_review','util_stats','robustness','plots') {
    & $py -B "$dir/$job.py"
    if ($LASTEXITCODE -ne 0) {throw $job}
}
~~~
