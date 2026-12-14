# 正确量测下的大航向初差捕获

[八页中文报告](../../../tex/basin_audit/basin_zh.pdf) · [查新和适用范围](prior_art.md) · [初始约定](protocol.md) · [剖面细则](extension.md) · [追加诊断](secondary.md) · [第二组留出预测](shift_protocol.md)

## 目的与范围

复核单标签 IMU/UWB TDoA 的距离差雅可比正确时，近真值优势解与单路递推恢复是否分离。复用 [capture_audit](../capture_audit/README.md)、finite_error_audit、heading_mechanisms 的失败记录与物理切空间思想。旧版有限误差和机制目录为本机历史资料，不是本实验依赖。原作者代码只作为上轮复现依据，没有把旧 ESKF（九维）作为强基线。

本轮重新统一初态、时间、噪声、杆臂、偏置、有限更新和评分。没有逐事件复刻作者的旧队列、初始真值位姿、无重置和重复预测缓存。表内每个新方法之间使用相同的原始测距队列及模型。结果不可与上轮原始类的数值直接作算法排名。

## 记录和观测合同

- C1、C2 为 UTIL const1-trial4-tdoa2、const2-trial4-tdoa3。M1–M3 为 const4-trial7-tdoa2-manual1/2/3。Tij 是 trial6，Uij 是 trial2，i 为布局、j 为 TDoA 协议，布局四选 traj1。B 是 Myhal 2-3 Batman，Bij 表示 Myhal 布局 i 第 j 场 Batman。各用一个连续窗口。六条开发记录、十二条第一批保留、八条第二批保留。数据此前在其他研究中看过，不能把它们当作新盲测。不同组有相同设备。光学数据仅用于评分、受控初始偏角和事后剖面诊断。
- [UTIL](https://utiasdsl.github.io/util-uwb-dataset/) 根目录 E:/datasets/dataset/flight-dataset。TDoA2 取官方环形链路，TDoA3 取全部，按时间稳定排序。Myhal 使用[上一轮已锁定的追踪器数据、杆臂与标定](../drift_scope/README.md)，时间重复留首条。原传感器的共同起点取第一条 IMU 各流与无线起点的最晚者，0.6 s 前缀用静止检查、重力和无线匀速拟合。原始无线传感器数据未写入 Git。
- 50 Hz 每步用中点插值 IMU 和按实际时标排序的所有后续无线包。包时刻的位置按末端速度补偿，姿态近似取末端。每步输出有最多 20 ms 的分组延迟。代码无状态钳制，保留所有失败。角度单位为度，标准差 sd 以 rad 计。guard=0 是与离线共同高斯代价相匹配的对照。guard=1 先 NIS 25 再 Huber 2。sigma 试验每组共同取 1、2、π，不按记录选优。
- E 为世界左姿态误差、加性速度位置、机体系两类偏置，旋转准确注入并使用 SO(3) 全阶微分。G 采用 SE₂(3) 左注入。第一字母决定均值，第二字母决定物理误差坐标中的重置。GN 保留群后验，不显式重置。GP、GX 仅在验证时替换传播。GG 的物理增益和微分是从群坐标拉回的等价计算，独立实现直接在群中更新。GE、EG 交叉组仅用于机制归因，不主张它们代表精确贝叶斯后验。
- capture 需连续 101 个评分点（2 秒）同时满足 15° 和 0.2 m。delay 为首次达到末点的相对时间，失败 20 s。J 分母为第 5 至 20 秒含端点的 751 点。fail 表示末 250 点航向 RMS 超 30° 或水平 RMS 超 0.5 m 或数值中止。diverged 为中止或任一水平误差大于 10 m。半圈组 ±150°、±170°、180° 与全圆组有交集，natural 没有真值角注入。保持同一条物理录制配对，按录制配对重采样 20000 次，相关角度不视为独立重复。blocks.csv 再把同布局 trial 的两种协议合并。

## 证据索引

1. [逐录制](evidence/per_record.csv)、[组汇总](evidence/summary.csv)、[交叉替换](evidence/contrasts.csv) 来自 online_dev 和 online_hold。trace 表按每 0.5 s 汇总，sd 是世界竖轴切向量标准差，conditional 是给定其余切向量的标准差，gain 是接收包的平均绝对竖轴增益，signed 和 magnitude 是竖轴旋转向量累加与绝对值累加，均非 Euler 航向置信区间。timing 表在 0.5 或 2 s 切换物理校正映射，传播表示保持与切换前相同，完整物理协方差连续。
2. [原始通道](evidence/channels.csv) 在光学路径上检验每包残差，剔除条件只使用锚距和方差。screened 表另跑 5 条存在越界包的记录，保留原在线结果。原始 C2 有 30 个超几何界再加五倍噪声标准差的包。profile_extra 仅在越界包存在时启用同步几何筛除，包含第一批保留全部及 C2 筛后。原始主回放不做此筛除。
3. [同模型剖面](evidence/matched_profile.csv) 的 pi、stress、circle 只对齐高斯回放。报告半圈五角汇总与全圆汇总分列。separation 表保留短窗与 C2 两种口径。far_robust 为描述性条件。自由角四个起点都要达到 GN 预计下降量 dec < 1e−7，代价极差 <0.01。固定角取双起点的已测较低值，未达容差的再以邻角轨迹重算。gap60 取最佳解相隔至少 60° 的网格及精算边界中最小差。数值未证明全局最优，固定角间可能切换轨迹分支。cost_mismatch 是原双起点间最大差，anti_branch 是反向附近两起点最大差。选取 far_robust 时没有声称所有固定角的两支都收敛到同一解。若再要求 cost_mismatch <0.01、无几何筛包，仅余 M3、T12、T22、T32。
4. [profile](evidence/profile.csv) 是开发组每个角的非线性多节点 GN 解。每时刻保留 15 个变量，协方差 Q 见 common.py，距离差函数、量测时差和预测与高斯回放一致。初始 roll 和 pitch 先验按欧拉角取值，姿态后续节点采用左切向量。陀螺积分初值和独立的自由优化最优候选构成两个固定角起点，位置速度初值取自然 EE 回放。refined 为追加精算。取 0.5 s 与 20 s 独立求解，无真值轨迹因子。grad 表示固定角解处的初始角梯度，GN 为干扰消元后信息矩阵的 Schur 补，score 为 grad 除其平方根，curvature 为最优点 ±2° 差分。anti_slope 和 anti_curv 为真值加半圈附近 ±1° 差分。prior_gap 仅比较两个候选加相同错航向先验后的代价差，未重求整个后验。nuisance 只将干扰初值先验标准差放大十倍做离线敏感性，不改主指标。
5. 数值限制按表保留。原始 C2 复算后仍有固定角未过容差。半秒部分自由角求解和静止 B21 的一个自由起点未收敛，不能以优势解位置断言可辨识。放宽干扰先验后有未收敛点，见 free_ok 和 edge_ok。early 为单起点前缀网格变化的补充诊断。各表中的位姿 RMS 由估计路径与光学参考计算。B12、T42 等多个固定角存在不同的局部解。
6. [预测核查](evidence/shift_score.csv) 对应另外八条录制。D 是半秒自然初态 GG 减 EE 的航向。方向分类使用受控初差，不可部署。hit 仅统计胜负分明的角，chosen 则按全部十二角估计若采用该判据会恢复的次数。shift_miss 与 original_miss 对应用事后 EE 成功集合移位与未移位的分类误差。没有用这八条记录再挑阈值。
7. [坐标和数值复核](evidence/checks.csv) 独立旋转世界 123°、机体绕向量 (0.4, −0.7, 1.2) rad 及二者同转，拉回检查状态、协方差和门控；另做两套传播等价、独立向量化代价、方向导数和有限差分验证。[Navlie 复算](evidence/navlie.csv) 使用其独立 EKF、IMUState 与量测模型，适配相同过程和时差。GN 直接用原生更新，GG 用其 plus_jacobian 再重置，未改库文件。四条记录的数值对照不能作为独立硬件证据。

## 复现

项目根目录 Windows PowerShell，项目 .venv，Python 3.11。仅重建统计和图运行 tables、figures 即可，随后在 tex/basin_audit 用 XeLaTeX 编译 basin_zh.tex 两遍。独立 Navlie 验证沿用 [drift_scope 说明](../drift_scope/README.md) 的两个固定源码归档，解压到 agent/codex/drift_scope。原作者备份只读。

~~~powershell
$py='.\.venv\Scripts\python.exe'
$dir='imu-uwb-inekf/experiments/basin_audit'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
$steps='filters.py dev','filters.py hold','profile_yaw.py','extend.py','refine.py','early.py','widths.py','timing.py','shift.py','nuisance.py','verify.py','independent_check.py','tables.py','figures.py','recheck.py'
foreach ($item in $steps) {
    $argList=($dir+'/'+$item).Split(' ')
    & $py -B -X utf8 -u @argList
    if ($LASTEXITCODE -ne 0) {throw $item}
}
~~~

recheck 重跑四条记录五个校正组的 180°、有无门控，以及四个 20 s 固定角剖面，并核对作者备份摘要。首次 JIT 有编译时间。refine 在原始 C2 的异常量测上会额外多次迭代。
