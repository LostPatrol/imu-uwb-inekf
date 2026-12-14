# 未知初始航向下的早期群校正

[八页中文报告](../../../tex/early_information/early_zh.pdf) · [查新](prior_art.md) · [主实验约定](protocol.md) · [网格与重启](supplement.md) · [运动窗复核](motion.md) · [倾角干预](tilt.md) · [时间对齐](timing.md)

**结论**　在相同原始数据上，估计器校正不能增加物理观测的辨识信息。前缀能检验即时输出是否近似整体旋转，能在部分实测数据上预报成功角集合的相对移动，但未得到能跨条件判断净增益的规则。运动中倾角严重失配是比单独大航向初差更值得排查的解释。没有改生产算法、原论文备份、正式稿件或默认参数。

## 实验边界

复用 [basin_audit](../basin_audit/README.md) 的 15 维正确行、同一物理传播与观测模型、偏置、噪声和全阶重置。E 对应 EE，G 仅前 25 步用 GX（群均值与群重置、同一物理传播），之后 EE。两组从相同先验开始，切换时各自保留全部状态和物理协方差。位置先验按传感器基角固定，用于对照各初始航向。有限转角下两种高斯局部近似并非同一个全局物理分布。实验测整个校正映射的差异。

- Uijk 是 UTIL 布局 i、trial j、TDoA 协议 k，布局四用 traj1。数据根 E:/datasets/dataset/flight-dataset。协议 2 为环形正向链路，协议 3 取全量。各布局同 trial 的两协议归一块。偶数 trial 为开发，奇数为验证。MijX 是 Myhal 布局 i、第 j 场、追踪器首字母 X。E:/datasets/myhal/uwb_csv_dataset，按[独立标定表](../drift_scope/evidence/myhal_calibration.csv)冻结时间、装配、偏置及杆臂，五场等权。原始数据曾在本项目其他任务中使用。首窗主检验与事后补充勿混作独立验证。
- 主实验取传感器共同起点后 0.6 s 初始化，再从基角每 15° 取 24 个航向，仅 k=0 表示未额外旋转。绝对起角完全不引用真值。重启先将原始流整体截去 20.6 或 41.2 s，重新取各传感器首个共同时间。重启不是真实开机，窗口间存在采样级起点差别。主传感器前缀与光学评分物理分离。IMU 插值分别在初始化、半秒、两秒及 20 s 截止处裁断，段内保留离线中点插值，包按末端最多 20 ms 分组。未测试实时算力。
- 半秒时刻是采集开始约 1.1 s。两秒结果仍仅前 0.5 s 改动校正，第二个终点从 2 s 起算。达标为窗口内连续 101 个 50 Hz 点同时航向误差 ≤15° 和水平误差 ≤20 cm。delay 记首次连续段末点，失败记 20 s。J 为 5–20 s 联合达标时间比例。fail 指末 250 点航向 RMS >30°、水平 RMS >0.5 m 或中止。diverged 记任一水平误差 >10 m 或中止。stable 为既达标又未发散且未末段失效。中止前的有效达标仍计入主事件，中止后缺测点均不达标。20 s 从初始化结束起算。按块配对重采样区间只表征当前小样本敏感性。
- 光学竖直方向的非部署干预只进入 tilt_only 系列表。传感器同步倾角另列 timing 系列。两者只改变初始倾角和由该初始姿态引出的坐标基，仍未知航向。对齐试验用去偏陀螺从早期加速度均值中心时刻搬运机体竖直方向。姿态积分有[已有研究](https://arxiv.org/pdf/1207.1550)，没有提出新对准算法。

## 证据与计算

1. [streams](evidence/streams.csv) 给出首窗可用数据时长和传感器间隙。cases.py 不读取当前轨迹光学通道，分别截断后断言所有前缀输入与回放一致。predict.py 先写 [预测表](evidence/predictions.csv)、[分支](evidence/branches.csv)、[剖面](evidence/profile.csv) 及 [SHA256](evidence/freeze.sha256)，然后 score.py 才读取参考。摘要统一换行，提供本次内容核对，不是第三方预注册或不可更改时间戳。独立计分递推与原回放逐个核对末状态、协方差、NIS。预测表仅保存传感器特征。岭回归在结果聚合时只使用开发标签，未利用验证标签训练。
2. profile 每个角固定初始 yaw，干扰初态先验以及每一过程节点共同优化。两个初值来自陀螺和第一遍最佳已测轨迹再旋转。按较低代价保留。ok 表示 GN 预计下降量 <1e−7，gap 为两个代价绝对差。体积项为带状 GN 分解计算的负对数对角和，yaw 固定哑元为 1。只近似计入一支局部后验体积，含干扰先验且不含递推门控。开发半秒、两秒分别 4、24 个角未过容差。主验证和 Myhal 首窗全部过容差，但这不保证全局性。Myhal 20.6、41.2 s 重启分别 7、5 个角未过容差，另有 UTIL 41.2 s 重启 24 个。所有结果含未收敛候选，强度不代表正确概率。
3. [records](evidence/records.csv) 与 [summary](evidence/summary.csv) 含逐记录和聚类均值。D 单位弧度，deg 为绝对角度，rho 为差角圆集中度，ceiling 为即时平均余弦差界。W/L 分别为 G 独赢/独输，raw、shift、best 是原始、半秒预报移位、事后最佳移位的不一致率。对同一录制先算绝对值再聚合，absnet 与总体净差的绝对值不同。[arc](evidence/arc.csv) 验证单弧几何公式，[geometry](evidence/geometry.csv) 还用半秒输出直接最小化输入移位弦距。[dense_summary](evidence/dense_summary.csv) 将首窗 24 个初值与新增 48 个合为 72 点，对参考间隙分层。
4. [policy](evidence/policy.csv) 中 record 给每条录制选一支，grid 允许每个初值独立选择，natural 只看 k=0。chosen 对所有实例评分，correct/pairs 为未加权的非平局原始计数，accuracy 是先聚类平均分子和分母再除。oracle 用事后达标上限，不能作为在线信息。dP、dNIS、dNLL 为 E 减 G，正值选 G。mix 比均匀起点的 logsumexp，conc 比圆集中度。dlap 与 dplain 分别用 Laplace 代理及单纯剖面方向评分。dgyro 是基角加陀螺方向的场地偏好对照。岭回归用开发组标准化特征和训练样本数作为惩罚系数，未调参。NIS 较小只作启发式。没有完整复刻 PX4 或 GNSS 多假设系统。
5. earlier_ 前缀为 Myhal 20.6 s，restart_ 前缀为 Myhal 和 UTIL 验证 41.2 s。[稳健性](evidence/robust.csv) 对有长参考缺口的轨迹整条筛除，[点级上下界](evidence/gaps.csv) 保留轨迹，把未知点评分分别视为全成功与全失败。[交叉替换](evidence/motion_metrics.csv) 与 [留一场](evidence/leaveone.csv) 仅在运动重启。参见 [参考倾角](evidence/tilt_summary.csv)、[陀螺同步](evidence/timing_summary.csv)、[递推前探针](evidence/proxy_summary.csv)。后两者为查看主表后的证据。不得把上百个角当作独立样本。

## 复现

项目根目录 PowerShell，项目 .venv Python 3.11。沿用 basin_audit 依赖、Windows Microsoft YaHei 与 XeLaTeX。已有 CSV 可直接从 analysis.py 那行开始（仍需此前实验模块与其 Python 依赖）。全回放会重新生成 CSV 及摘要，浮点尾数可能因环境不同而变化。源数据不随 Git 分发。

~~~powershell
$py='.\.venv\Scripts\python.exe'
$dir='imu-uwb-inekf/experiments/early_information'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
function Invoke-ResearchReplay([string]$step) {
    $items=($dir+'/'+$step).Split(' ')
    & $py -B -X utf8 -u @items
    if ($LASTEXITCODE -ne 0) { throw $step }
}
foreach ($step in 'cases.py','predict.py','score.py','restart.py predict','restart.py eval','dense.py','motion.py predict','motion.py eval','motion.py sensitivity','gaps.py','tilt.py','timing.py') { Invoke-ResearchReplay $step }
foreach ($step in 'analysis.py','dense.py tables','supplement.py','structure.py','tilt.py tables','timing.py tables','figures.py','check.py') { Invoke-ResearchReplay $step }
~~~

在 tex/early_information 下对 early_zh.tex 用 XeLaTeX 编译两次。图来自汇总表。主表、交叉组和光学干预保持分开。
