# 测距约束变化下的群校正与联合估计

实验基于 431bded。沿用单标签 IMU/UWB 不变滤波的启动状态、历史提示、分支数、运动噪声、门控和发布规则。保留工程默认。参见[数学对照与四页实验报告](../../../tex/heading_reset/reset_zh.pdf)和[追加测试前的方案](protocol.md)。

## 复现

在项目根目录使用 PowerShell 和项目虚拟环境。仅用版本库内的窗口证据即可重算汇总、配对区间和图，依赖 numpy、pandas、matplotlib 与 Microsoft YaHei。上一轮 heading_observability/evidence 下的 phase、replication、primary、external、qdrone 和 qdrone_controls 提供历史对照。

```powershell
$exp='imu-uwb-inekf/experiments/heading_reset'
$python='./.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& $python -B -X utf8 "$exp/summaries.py"
& $python -B -X utf8 "$exp/figures_reset.py"
```

完整回放另需本机 E:/datasets 的原数据、历史窗口缓存、heading_adaptive 等未完整跟踪的模块及 scipy、numba。按下列顺序可覆盖本目录同名证据，重新生成后再运行上面的汇总命令。中文报告在 tex/heading_reset 运行两次 XeLaTeX。更换数据后需同步核对正文数值。

```powershell
foreach ($name in 'roster','recovery_study','candidates','checks_reset') {
    & $python -B -X utf8 "$exp/$name.py"
    if ($LASTEXITCODE) { throw $name }
}
foreach ($case in 'stress','repeat','natural') {
    & $python -B -X utf8 "$exp/validation_reset.py" $case
    if ($LASTEXITCODE) { throw $case }
}
foreach ($name in 'external_reset','cross_reset','online_reset') {
    & $python -B -X utf8 "$exp/$name.py"
    if ($LASTEXITCODE) { throw $name }
}
```

## 方法及检验

- [transport.py](transport.py) 复用原分支估计器及其测距线性化、鲁棒增益和不变传播。原 opportunity.condition 中的重置前更新提取为 correction。outdoors.windows 接受可选的估计器及对照映射。默认值仍指向历史方法。估计器不接收真值。新 trace 的 0–20 列与旧版同义，21–25 为水平二维协方差上三角和两个位置航向互协方差，26–30 为采样间隔内两个耦合块的相对幅度、转角、平移修正峰值和接收条数。仅分块干预启用幅度探针。
- GG 使用群指数均值和完整群微分。EE 为匹配 ESKF，使用物理加法平移和物理重置。GE 保留群均值并用物理重置。Moment 再增加群落点与物理条件中心之差的外积。误差偏移只有世界系速度、位置两块，所以乘 M_Y 后偏移不变。此处把二阶矩当作递推误差尺度，物理条件模型需接受数据检验。一般的流形重置背景见 [Ge、van Goor 与 Mahony](https://arxiv.org/abs/2309.06008)。项目对照继承 本机 heading_mechanisms 的几何实现。
- NoP、NoV、Diag 分别去除位置、速度或两处姿态耦合，Bounded 按诱导均方根与原块之比连续衰减。Split 仅把位置改为加法，Polar 使用半角旋转平移误差，Limit 对位置落点平滑插值并计算相应微分。Separate 在 Moment 上加入两种微分差的平移二阶矩，Inflate 将两项额外矩加在 GG 上。Schmidt 衰减姿态及偏置增益，PartialE 在 EE 上衰减，Protected 结合衰减与 Separate。均为探索对照。
- [数值检验](evidence/checks.csv) 覆盖 32 组独立差分与 11 组历史轨迹对照。核对 GG 与旧运行器、Moment 完整回放与截断到 8 秒的一致性、权重和、位置投影与联合矩阵正定性。[纯平移](evidence/translation.csv) 检验额外竖轴响应，[受控采样](evidence/moment_check.csv) 检验给定物理条件模型下的二阶矩。

## 实验口径与结果索引

| 文件 | 说明 |
|---|---|
| [分块](evidence/reset_blocks.csv)与[开发](evidence/development.csv) | 首批 9 来源 34 窗、32 单元，8–20 秒单链路，20–30 秒评分。分块除 GG、EE 外均仅在恢复时替换，开发是全程运行。 |
| [追加名单](evidence/new_units.csv)与[恢复结果](evidence/recovery.csv) | fresh 为 93 个此前未参加删测的单元，repeat 为历史追加 16 个单元。同一单元共享多种干预。单链路为 1.2–8 秒最频繁的单锚或无序锚对。8 秒起删测，恢复后评 10 秒。 |
| [配对差](evidence/effects.csv)与[来源等权](evidence/balanced.csv) | 先单元内平均，再按单元等权重采样 2 万次，给出候选减对照的 95% 百分位区间。开发表按窗平均，区间按单元，分母有别。来源等权另列，VIUNet 仅 1 单元。均未做多重校正。 |
| [事后敏感性](evidence/sensitivity.csv)与[极端录制](evidence/extremes.csv) | 逐一留出、配对超 1 m 精确检验、按 GG 排序同步去掉 0–2 条录制的水平 RMSE 均值。主表保留所有样本。 |
| [事后切换](evidence/timing.csv)与[覆盖分解](evidence/decomposition.csv) | 单链路下 GE_return、Moment_return 仅在第 18 秒后切换。先检查切换前 GG 发布轨迹一致，再交叉代入 GG 或 Moment 的发布误差与二阶矩。平均两种替换顺序，等分交互项。独立重采样会令区间末位有差异。 |
| [在线探索](evidence/trigger.csv)与[配对差](evidence/trigger_effects.csv) | 原 Recover 条件在既有 64 组条件上复现后，同一触发器改切 Moment 得到 Adaptive。length=0 是 93 个单元的自然窗，length=6/10 依次为全断测和单链路。结果产生后未替换冻结候选。 |
| [常规](evidence/ordinary.csv)与[已用场地](evidence/sites.csv) | 原 548 窗按 name、unit、dataset 逐层平均。sites 的 TWR、UTIL 仅取追加 93 个单元的原始自然窗。INSANE 仅列有完整参考的重启窗，QDrone 仅位置。外场选窗及局限见[前轮说明](../heading_observability/README.md)。 |

joint 为水平误差不超过 20 cm 且航向不超过 15° 的 20 Hz 时间占比。自然评分区间为 [5,30) 秒。无参考点计未达标，均方根、椭球与对数分数仅取有参考点的时刻。xy、yaw 先算每窗 RMSE，单位米与度，再求均值。joint95 将发布权重下分支内的二维水平与航向协方差、相对实际发布状态的离散二阶矩相加，以三自由度卡方 95% 阈值检验。角度差取主值。此指标受高斯近似、参考误差和多峰影响，不能直接给出保证。logscore 是相同矩阵下按米和弧度计算的平均高斯负对数密度。

单链路下，Moment 的覆盖率由 GG 的 41.70% 升至 51.74%，仍低于标称值。J 为 73.47%，低于 EE 的 75.22%。GG 最坏两条录制主导水平 RMSE 均值差。在线方案在全断测后达到 81.80% 的 J，单链路最坏仍为 34.72 m。对照固定旧版历史提示，全部为已用场地，无法据此推断全程递归交接、新场地或相对文献整机的优势。
