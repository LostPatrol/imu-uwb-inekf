# 有符号 TDoA 的状态提升与有限群校正

[中文报告](../../../tex/output_lift/lift_zh.pdf) · [历史工作与文献](prior_art.md) · [主组约定](protocol.md) · [追加检查](extension.md) · [汇总](evidence/summary.csv) · [逐记录](evidence/records.csv)

2026-12-15。旧 Task06、机体系 CLIF 均是平方 TWR。现有数据不支持把简单的距离差线性化视为主要失败原因。固定 IMU 输入下的常系数显式提升限制、带分支隐式约束、有限群作用恒等式见报告。实验直接保留原始差分及其符号，不将含噪的隐式式子当作线性高斯观测。本次使用独立研究脚本，生产和作者备份没有改动。

## 数据与判据

完全继承 [basin_audit](../basin_audit/README.md) 的数据与 15 维匹配模型。Tij、Uij 对应 UTIL 布局 i、协议 j 的 trial6、trial2，布局四用 traj1，B 对应 Myhal 场次与 Batman 设备，见 common.py。主组 HOLD，追加 shift.NEW。光学参考只参与评分、代数检查和受控初差设定。自然启动不读参考设定初值，绝对初差最大 4.91°。所有记录均在其他工作中见过，追加为事后探索。全圆采样不能视为独立设备，也不能外推成真实未知航向分布的成功概率。

每条 20 s。capture 要求连续 101 个 50 Hz 点满足航向 ≤15° 且水平 ≤0.2 m。delay 取达标段末，失败计 20 s。J 是第 5 至 20 秒联合达标占比。diverged 指水平一度超过 10 m 或中止，fail 是末 250 点航向 RMS >30° 或水平 RMS >0.5 m 或中止。交叉 EF 在 B22 +150° 水平峰值 28.46 m，未删除。summary 中 gained/lost 为相对 ref 的得失格数，win/loss 为净得失录制数，omitted 是逐条剔除后的净差极值，非置信区间。main 含 T 与 B，U 单报。

## 脚本与证据

- study.py 的 L 使用一阶行，物理传播与原 GG 理论等价。tables.py 对照存档 GG，260 项 capture 和 J 均吻合，EE 是同批存档。D 仅保留距离函数，G 仅保留标签位移的群作用，F 同时保留两者。均值、方差与互协方差通过先验积分产生。natural、circle 为 D 五阶、G/F 按竖轴九阶其余二阶，后缀 check 分别为七阶、十七阶其余三阶。表格优先用高阶。每包重新传播统计量，保留门控路径变化。除 L 外积分方法计算量明显更高，未做实时性验证。
- extension.py 的 A 把同一切向高斯解释为指数旋转和世界加性平移，EA 同时改成 ESKF 注入及重置。early 仅前 25 步 F，此后退回 L。cross.py 在看到追加组结果后又做 EF，计算同一 F 观测模型但用 ESKF 注入与重置，并将追加组 F 升阶到 13×3^5。A、EA、EF、early 用 9×2^5，交叉项不是严格相同的有限物理先验。不同轨迹上的观测矩数值不相同。不可把 F 与 EA 之差单独归因于李群。
- probe.py 取 L 轨迹 7 个固定时点的下一原始包。对自然、180° 分别取样。one_packet、first_fine 是两次独立扰动的 Sobol 后验估算，以相同点线性代数解作控制变量。表中 DminusL 和 FminusL 是竖轴旋转向量后验均值差，单位度。linearMC 为抽样线性值减解析值，ess 为三种似然最小有效点数。algebra 对参考天线插值计算单平方和双平方等式误差，nearzero 是差值绝对值小于给定单包标准差的比例，opposite 用参考与观测符号对比，含时序和标定误差。verify.py 用独立旋转库和 18 点积分复核 84 个自然先验节点组的矩，最大绝对差约 1.2e-15 以内，仅证明同积分规则的计算一致。
- 主组 D/G/F 的成败无升阶差异。追加组 F 也无成败差异，J 最大绝对变化 0.016。A/EA/EF 未全量升阶。提取 J 时每个点按单个 50 Hz 网格时刻计。没有进行盲测或多重假设显著性推断。

## 复现

Windows PowerShell，仓库根目录项目 .venv，数据与依赖同 basin_audit。仅汇总已有结果运行最后一行。全量重做约数分钟，升阶最慢，进度按录制输出。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$dir='imu-uwb-inekf/experiments/output_lift'
$py='.venv/Scripts/python.exe'
foreach ($part in 'natural','natural_check','circle','circle_check') {
    & $py -B "$dir/study.py" $part
    if ($LASTEXITCODE -ne 0) { throw $part }
}
& $py -B "$dir/extension.py"
& $py -B "$dir/cross.py"
& $py -B "$dir/probe.py"
& $py -B "$dir/probe.py" fine
& $py -B "$dir/verify.py"
& $py -B "$dir/tables.py"
~~~
