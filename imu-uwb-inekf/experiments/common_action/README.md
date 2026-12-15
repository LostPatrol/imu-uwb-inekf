# 共同位置偏移与不变误差

[九页推导与实测](../../../tex/common_action/action_zh.pdf) · [识别](evidence/detection.csv) · [修正计数](evidence/counts.csv) · [收益核验](evidence/value.csv) · [平滑对照](evidence/lag_results.csv) · [配对差](evidence/lag_pairs.csv)

**问题**　四个候选全都错时，能否只凭现有观测识别方向，并用同一平移改善每一路？这里的共同偏移指水平位置误差具有同方向的分量。没有为它指定唯一传感器故障来源。主分析每秒一次，不能与前轮 20 Hz 指标直接相减。

**发现**　固定读出时的四路候选，未来一秒的卡尔曼平滑加凸包投影让 InEKF 的共同超差从 179 降到 77，ESKF 从 173 降到 78。只把平滑最后的位置更新换成群回缩，结果为 80 和 78。过去一秒的群拟合在五个来源中只有 STAR 的平均最小收益为正。即使能识别高风险时刻，也不保证能猜对修正方向。实验没有修改生产估计器、原稿或作者备份。

## 工程入口

在项目根目录运行 Windows PowerShell，使用项目 .venv 的 Python 3.11、NumPy、SciPy、Numba、pandas、PyYAML、rosbags、Matplotlib 和微软雅黑。沿用 [radio_ambiguity](../radio_ambiguity/README.md) 在 E:/datasets 的五套输入、标定、标签、包筛选和时间基。UTIL 79 条与 Myhal 19 台次为 TDoA，STAR 17 条、UTIAS 17 条、AAU 11 条为 TWR。启动前缀 0.6 秒，四路等间隔航向，标称噪声、杆臂及不可重复标定段均承接原协议。均为自然录制，未人为注入位置偏差、创造失测或指定动作。项目多轮用过这些数据。

已有归档可直接执行以下命令重算汇总、图和恒等式检查。回放才需要原始数据。两个压缩 CSV 仅包含评估量。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$d='imu-uwb-inekf/experiments/common_action'
$py='.venv/Scripts/python.exe'
foreach ($script in 'summary','lag_summary','value','figures','check') {
    & $py -B "$d/$script.py"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
~~~

完整复查会重新生成过程数据、归档和汇总。本机主要回放约 42 秒，延迟对照含编译约 68 秒，其他步骤各自不超过一分钟，取决于缓存与机器。临时结果在 agent/codex/common_action/cache。仅加载自己生成的本地 pickle 文件。bank.py 先完成传感器回放，再另外保存评分用参考。中间文件不随仓库提交。

~~~powershell
foreach ($script in 'bank','align','score','blocks','coupling','lag') {
    & $py -B "$d/$script.py"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
foreach ($script in 'summary','lag_summary') {
    & $py -B "$d/$script.py" --archive
    if ($LASTEXITCODE -ne 0) { throw $script }
}
& $py -B $d/value.py
& $py -B $d/figures.py
& $py -B $d/check.py --raw
& $py -B $d/../radio_ambiguity/check.py --raw
& $py -B $d/../motion_transfer/check.py --raw
Push-Location tex/common_action
try {
    1..2 | ForEach-Object { & D:/Texlive/2026/bin/windows/xelatex.exe -halt-on-error -interaction=nonstopmode action_zh.tex }
} finally { Pop-Location }
~~~

## 读表与归因

- GG 与 EE 分别指 InEKF 和 ESKF 生成的候选组。沿用相同物理切空间的先验、传播、观测行和 Cauchy 尺度 2。有限均值回缩及重置各自匹配。两个组不共享候选位置和赢家，因此单看两组事件数不能归因。G、A 等拟合都交叉用于两套组。
- panel.csv.gz 的主键为 source / name / arm / t / case。start 5 是从 5 到 29 秒的整秒读出，start 30 是 AAU 追加段 30 到 59 秒。每组主段有 3,570 个有效时刻。h 是真值到四路水平凸包的距离，allerr 是最近候选误差，win 是当时赢家误差。时间原点是各传感器都就绪的时刻。每窗左开右闭，窗内冻结各路零偏。过去读数使用逆向中点积分，延迟条件另用未来实际 IMU 正向积分。历史与延迟共用工作数组，已验证过去读数不受未来输入改变影响。
- past05、past1、past2 分别取过去 0.5、1、2 秒。lag05、lag1 用前后各 0.5、1 秒。对照 past 仅用 (−2,−1] 秒、future 仅用 (0,1] 秒。jointPast 将前两秒分段拟合，jointLag 分别用前后一秒，均以两目标构成的线段作位置集合。所有读出独立，不写回原滤波器，无事后换分支。先检验历史拟合，再追加等总时长的延迟窗、分段、平滑及留一来源缩放。均为探索性分析。
- G 将整个候选组共同左乘并以位置和速度均值为中心，A 只给相同位置速度增量并共同旋转姿态。二者均为九参数，D 只估位置，V 再估计速度修正量，W 只对当前赢家做九参数拟合，C 用当前赢家标签的匀速模型拟合位置速度。C 不从未来取速度。所有目标只用于计算共同水平平移。G、A 与 V 之间的差异不能当成两个滤波器的差异。历史包被重复使用，拟合是输出重估，未更新协方差。相同观测在所有候选上的损失取平均，不按四份独立测量计。
- 以 G 为例，G 为拟合目标到候选凸包距离，G_sq 为平移后赢家的平方误差，G_target 为直接发布目标的平方误差，G_gain 为各支平方误差降幅的最小值。G_move 用 1 微米阈值，G_ok 用最小降幅大于 1e−10 m²，计数时再与移动取交。G_rem 表示修正后 h 仍超过 0.2 m。J 为水平误差不超过 20 cm 且航向误差不超过 15°，所有位置读出均保持原赢家航向。ga 为 G 和 A 的水平目标距离。空列代表相应对照未定义该项。
- counts 的 rescued 与 created 比较共同超差是否跨越阈值。它与每一路都变好的 ok 含义不同。detection 是来源内逐点 ROC AUC 与按相同分数合并的平均精确率 AP，分数小于等于 1 微米的修正均视作零。nis 是当前赢家该窗逐包 log(1+r²/(4S₀)) 均值。窗口相关，读数不构成独立样本。coupling 中 zrms、qrms 量化群作用的力臂离散和标签预测离散。torque 与 bound 为旋转梯度差范数及逐包柯西上界之和，first 是一步法方程的水平修正差。
- performance 和 paired 的 rmse 先对各录制求水平 RMSE，同一 Myhal 场次平均，再按来源等单元平均。paired 是方法减参考值。来源内对统计单元做一万次配对重抽样，不校正多重探索。value 的 pred 为平移长度平方，real 为实际最小降幅，ceiling 为真值到凸包的平方距离，单位 m²。alpha 使用其他四个来源的主段做等权学习，scaled 为缩放后的实际降幅。训练均值不能代替目标来源的条件期望。
- lag.py 只在 [已有递推](../motion_transfer/transport.py) 和 [四路入口](../radio_ambiguity/audit.py) 增加可选 lag 输出。每个完整整秒 t 在 t+1 收到最后一包后，把冻结状态的九维平滑增量写入 lag[t]，未完成时隙不填。这里“最后一包”指截止时刻已到达的全部包。lag.csv.gz 存 KA 加性和 KG 群回缩，lag_results 的 raw 后缀表示直接发布平滑位置，其他均先求公共平移。平滑与重拟合在相同延迟下比较，滤波器保留的早期信息不同。没有把实现称为完整的迭代非线性平滑器。
- check.py 枚举重复与共线候选，独立凸优化复核最近向量，验证额外信息的逐点上下界。--raw 在五来源各取一条、两种递推，核验有限群作用、非零旋转数值微分、未来隔离、增广 Joseph 平滑与回缩界。随机输入仅用于数学单元测试。全 143 条录制在 lag.py 中逐项复核诊断前后快照和赢家。

## 文献查新与主张范围

本轮检索覆盖公开论文、出版页、预印本和会议摘要，未做专利全检或付费全文穷举。以下先例约束了可主张范围。

- [原 IMU / UWB InEKF](https://doi.org/10.1109/RO-MAN60168.2024.10731434)、[群仿射误差](https://arxiv.org/abs/1410.1465)、[扩展位姿 IMU 传播](https://arxiv.org/abs/2003.03908)、[伽利略群预积分](https://openresearch-repository.anu.edu.au/entities/publication/fad9ba9d-0c5b-4646-8fed-d386323f13fe)已涉及群作用和惯性传播。[左右不变滤波的等价性](https://arxiv.org/abs/2506.01514)讨论一致坐标映射，不能拿它直接断言所有 ESKF 与 InEKF 整机相同。
- [残差式 UWB 故障剔除](https://www.sciencedirect.com/science/article/pii/S0263224121003456)、[UWB 惯导可观性](https://arxiv.org/abs/2107.14326)及 [PLANS 2027 会议预告摘要](https://www.ion.org/plans/abstracts.cfm?paperID=17763)涉及异常或共享先验故障。最后一项只作公开思路对照，尚未将其当作已发表验证结果。本文按位置误差定义事件，不识别具体锚点故障。
- [UWB 固定延迟跟踪](https://ieeexplore.ieee.org/abstract/document/7527974)、[不变平滑](https://arxiv.org/abs/1803.02076)、[含 IMU 偏置的平滑](https://arxiv.org/abs/2309.13903)和[不变 RTS](https://arxiv.org/abs/2403.00075)已有先例。延迟改善、本身使用群或投影都不宜单独宣称创新。
- [多梯度下降](https://doi.org/10.1016/j.crma.2012.03.014)、[不确定多目标下降](https://doi.org/10.1080/00036811.2024.2426219)、[有界测距定位](https://doi.org/10.1137/25M1750652)和 [Bregman 信息与风险关系](https://www.jmlr.org/papers/volume12/reid11a/reid11a.pdf)都有相关基础。此处从共同平移的平方误差导出精确的最小收益和信息增量，再用两套滤波器隔离梯度抵消与回缩效应。尚未确立这组结果的优先权，也没有获得跨来源可靠的实时抑制器。
