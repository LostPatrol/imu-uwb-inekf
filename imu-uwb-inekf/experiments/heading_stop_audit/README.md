# 无提示四路航向停止与交接核验

[五页 PDF](../../../tex/heading_stop_audit/stop_zh.pdf) · [比较约定](protocol.md) · [原始计数](evidence/counts.csv) · [分层统计](evidence/macro.csv) · [逐窗结果](evidence/events.csv) · [P99 主表](evidence/p99.csv) · [有损窗口](evidence/p99_losses.csv) · [事后时刻](evidence/timing_oracle.csv)

只分析已有轨迹。没有修改估计器、阈值、生产逻辑或论文。没有独立新盲测。权重和观测同步使用原记录，未测处理器实时时延。报告中的“交接”指在某时刻只采用最高权分支并检验其精度，不涉及外部设备控制。停止传播与向下游发布单解可以是两个不同决策。

## 查新记录

截至 2026-12-15，交叉检索公开论文、预印本、公开代码、标准统计框架与技术公开。中文词包括惯导初始对准、航向滤波器组、收敛判据、序贯检验。英文组合包括 initial heading + bank of filters + termination / MMAE，UWB / range-only + hypothesis pruning / convergence，MSPRT / sequential joint detection and estimation，integrity monitoring + ambiguity acceptance，sequential model confidence sets，early time classification + risk control，global localization + abstention。以下按相关性列举，未系统覆盖付费引文数据库。

|证据及定位|可以直接借鉴|不支持的推论|
|---|---|---|
|[Hoang，公开专利式 (3)，步骤 304–306](https://patents.google.com/patent/US20210325546A1/en)|有效分支数与最大权或加权航向|给出跨传感器的错误保证。专利仅作技术公开|
|[PX4 EKF-GSF 源码](https://github.com/PX4/PX4-Autopilot/blob/main/src/modules/ekf2/EKF/yaw_estimator/EKFGSF_yaw.cpp#L160-L176) 与 [common.h](https://github.com/PX4/PX4-Autopilot/blob/main/src/modules/ekf2/EKF/common.h#L353-L355)|合成方差、收敛检查|完整系统仅凭方差就永久删路。对照只迁移统计量，源码 main 可变|
|[Contreras 等，2025，§3.2–3.3](https://www.mdpi.com/2504-446X/9/3/169) 与 [Zhong 等，2025，§3](https://www.mdpi.com/1424-8220/25/9/2645)|多候选航向似然与运动对准|单标签原始 UWB 下可靠交接|
|[Chakraborty 等，ACC 2018，式 (21)](https://doi.org/10.23919/ACC.2018.8431743) 与 [Bianchi 和 Martinelli，TCST 2026](https://doi.org/10.1109/TCST.2026.3702254)|相对测距选路、距离 SLAM 中过早剪枝的风险|直接证明本项目独立分支之间的耦合|
|[Baum 和 Veeravalli，1994](https://vvv.ece.illinois.edu/papers/journal/mhyp.pdf)、[Reinhard 等，2024](https://arxiv.org/abs/2105.04828)|多假设停止及联合检测、估计损失|四路近似滤波的当前权重就是真实类别后验|
|[Teunissen，2007](https://gnss.curtin.edu.au/wp-content/uploads/sites/21/2016/04/Teunissen2007GNSS.pdf)、[解分离完整性监测](https://doi.org/10.1007/s10846-022-01692-3)|可拒绝的验收问题、失效假设和误差包络|不同初始化构成独立冗余传感器，或整周固定失败率等于已交接条件风险|
|[时间一致推断基础](https://arxiv.org/abs/2210.01948)、[Sequential model confidence sets，2026](https://doi.org/10.1093/jrsssb/qkag066)|在线移除预测表现差的模型|更小的测距预测损失必然意味着更准的航向|
|[选择性分类](https://arxiv.org/abs/1705.08500)、[Learn then Test](https://arxiv.org/abs/2110.01052)、[固定序列校准](https://www.mdpi.com/2571-905X/9/5/109) 与 [Ringel 等](https://arxiv.org/abs/2402.00857)|对完整停止规则做独立单元校准、比较早停和继续的差异|重叠时间点可独立校准，或迁移到新场地仍自动有保证|
|[Move First, Commit Later，2026 预印本](https://arxiv.org/abs/2607.17103)|选择性全局初始化与高分错误解|LiDAR 与 BIM 的验证条件可原样迁移到 IMU/UWB|

本次数字比较为可从现有记录还原的有限判据。没有将历史评分强行当作有校准似然的 MSPRT，没有以这些阈值替代完整外部方法的复现。通用统计路径仍值得作为对照，现有记录未提供独立同分布、覆盖多种场地的独立校准和盲测。有关原创性标准见 [FUSION 2027 征稿](https://www.fusion2027.org/call-for-papers)。

## 表格与复算

- current 采用 heading_unified 的宽分支，不引入历史提示。fixed 与 [上轮评估](../heading_review/README.md) 同源，另核对截止前后差异，不能合为新样本。main、tail、tag、alt、util、field 分列。首窗指每条录制最早的评分窗口；AAU 在 30 秒开始。first 不等于全部上电。按记录名聚类，Myhal 用场次。
- Commit5/10/20 为固定时刻，W95/99 为首达，P95/99 为持续 21 点，ESS 为有效分支数小于二，SD 为合成标准差低于 0.262 rad。触发时刻在 5 至 20 秒，允许持续证据始于 5 秒前，未触发则保留四路。P99 权重未做后验校准。
- events.csv 的 stop 为是否触发，at 是触发时间。labeled=0 表示两秒真值不完整，不纳入误交分母。yaw_bad、xy_bad、joint_bad 是入选分支当刻或随后两秒 RMSE 未达标，joint_any 表示四路中有任意一路通过，joint_mix 表示原软输出通过。strict_bad 要求 41 点逐点达标。空白不作成功。P99 后的 first、later 时刻字段依赖真值，仅作事后诊断。
- full 是原四路软输出联合达标时长比例，net 是停止后相对继续软输出的差，net_hard 将继续方式换成每刻选得分最好的一路，隔离失去改选机会的影响。固定分母 500 点，未停止差为零，未触发的 net_hard 在原始表留空。net_yaw 系列只看航向。changed 仅比较末刻，ever_flip 看后续任一次。缺真值时 J 沿用原口径计作未达标，不导致两种输出在该点产生差。work 按分支时长计算。
- counts 比较原始窗，macro 先平均同录制再数据集等权，风险为加权失败数除以加权可判定交接数。low、high 是主表 net 的分层录制配对重抽 20000 次区间，未校正多重比较。first_iid_sensitivity 是假设同分布独立样本时固定规则的单侧 95% Clopper–Pearson 上限，仅示意样本量。
- 补充的逐时硬选路、是否曾换路、后续可达时刻、病例图属于探索性分析。timing_oracle 的 later_lead 是在决定之后、20 秒前曾有当时领先分支符合联合条件，later_same 是原选分支以后曾达标，二者不要求同一时刻。时刻用真值回看，不能用于在线停止。不存在可判定标签的时刻无法判为达标。

使用项目环境在仓库根目录复算。只有第一步需要本机未全部跟踪的旧实验目录、标定数据及缓存。其余两步只需随附 CSV 和项目 Python。TeX 在 tex/heading_stop_audit 下用 XeLaTeX 编译。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$d = 'imu-uwb-inekf/experiments/heading_stop_audit'
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
& $py -B -X utf8 "$d/replay.py"
& $py -B -X utf8 "$d/tables.py"
& $py -B -X utf8 "$d/figures.py"
~~~
