# 航向可信度、递归交接和外部迁移

沿用 `heading_unified` 在 a0b947e 的 IMU 运动模型。研究方案由四路全圆不变滤波、单条窄路及发布层组成。未改生产配置、作者备份和会议稿。完整分析见 `tex/heading_calibration/calibration_zh.tex` 和同名 PDF。

## 计算路径

1. `frozen_panel.py` 校验运动模型摘要。每次重启只用上一段结束前的实际姿态和同期四路分歧。旧方案只从四路拿姿态的单次交接，另做同输入比较。
2. `reobserve.py` 在当前时刻将四路姿态按扣除初始偏置的陀螺增量反推到 0.60 秒。对恢复的航向求损失加权圆均值，与提示比较。分支分裂或估计方差偏大时减弱该角度证据。只在发布层混合，不改运动噪声、单分支传播和观测更新。
3. `fit_confidence.py` 用正则化逻辑回归。按来源整组留出，LSY 和 UTIL 同组，STAR-loc 两个标签同组，第二标签不进训练。每次重启七个时刻总权重为一，原提示、正负 30°、正负 60° 权重为 0.75、0.10、0.10、0.025、0.025。90° 和 180° 只做评估。自然比例、均衡比例和删去反推特征的对照也保存。训练包含 34 个五组 0.65 秒代理标签。直接辨识评分只用 311 个 0.60 秒同刻标签。选型仍接触开发集统计，不应当作盲测。
4. `base_rate.py` 在每个外层训练集内部再按来源留出，用自然交接的预测拟合截距。它校正诊断概率，实际滤波不使用此截距。部署用 weights 和 intercept 的 External 行，内部留出模型按来源构造，不能在现场按数据集选择模型。
5. `calibrated_handoff.estimate(sensors, state, sd, coef, previous=None, gap=None, cue=None)` 返回 `((path, wide), info)`。下一段传入上次的 `(path, wide)` 和起点间隔秒数。也可以仅传入前缀末的绝对航向度数。无提示默认全圆四路。权重取增强训练对数分数扣除 log 2 后与有界旧分数的均值，再对严重失配的窄路衰减。风险判据采用误信代价为误拒两倍的假设。info 中 support 低于 2/3 触发诊断，mass 低于 1/2 表示实际更偏向全圆。自然概率由 `natural_probability(info["features"],coef,offset)` 给出。只验证顺序回放，没有硬件时延保证。

## 证据表

均在 `evidence/`。J 为 5 秒后航向误差不超过 15° 且水平误差不超过 20 cm 的时间占比。五组先在同一录制内平均，再对各数据集等权。Myhal 先按人再按场次。误判计数与校准为逐重启频率，UTIL 样本较多。

- `operating.csv`、`base_rate.csv`、`brier_effect.csv` 区分概率校准、风险判据和实际发布。10 秒时 311 个同刻标签，旧权重作概率的 Brier 为 0.1126，校准后 0.0614。风险判据识别 23/30 个坏提示并误报 26/281 个好提示，实际发布计数为 21/30 和 28/281。故障占多数时自然频率模型过信提示。
- `replay_summary.csv`、`effects.csv` 记录同输入比较和录制或场次层面的配对重采样。五组、UTIL 外加 ±30° 时平均提高 1.42、1.00 个百分点。自然窗口 J 近乎持平。调参和不同候选共用了相同开发来源，区间未校正模型选择。
- `chains.csv` 逐窗保留实际递归交接、自然与首次交接外加 ±30° 三种情形。超过 30 秒的间隔重新开始。后续交接 192 次，完整 30 秒 J 和截到下次重启的 active 分开保留。`rapid.csv` 为 UTIL 每 10 秒重启共 851 次，最长 11 次。评分区间 5 至 9.95 秒。每次都重新生成局部航向分支，首个故障不会在后续人为重复。
- `causality.csv` 对八组各选一条活动强度较高的录制，将历史截至交接前 50 ms，并把当前输入截到 8 秒。与完整输入在相同时间的发布和概率逐点一致。

## INSANE 外部数据

来自克拉根福大学 CNS 的 [INSANE 数据页](https://www.aau.at/en/smart-systems-technologies/control-of-networked-systems/datasets/insane-dataset/) 和 [数据说明](https://www.aau.at/wp-content/uploads/2022/10/brommer_insane_dataset.pdf)。公开压缩包由原站按字节范围读取，按 ZIP CRC 核验。许可与原始文件留在本机 E:/datasets/insane，仓库不附原始数据。过渡飞行只使用同坐标系的 transition_gt_in_moap.csv 评分。1、2 号仅用于估计时差与几何参数，3 号不参与拟合。各锚常偏及杆臂与锚坐标同时自由拟合触及约束，故仅拟合锚坐标。缺少独立完整杆臂和硬同步校验。室内 3 号取前 60 秒校准，后段为同录制诊断。两者均在本轮开发之外，现已看过结果。

`access.csv` 保留所有整数秒起点，0.6 秒内有三锚才初始化。过渡飞行 253 个起点中 57 个可启动，45 个可继承，17 个有完整参考。每次选择间隔 7 至 30 秒内最早的合格四路前窗。重叠起点只描述这一段飞行。无参考时在 field.csv 留下 coverage=0、joint=0 标记，正式外部统计只看 supported_field.csv，不能将缺测当作可评分失败。风险判据在过渡飞行误报 10/17 个正确自然提示。field_faults.csv 是冻结后单独的正负偏角诊断。radio_geometry.csv 和 oracle_only.csv 使用参考位置或姿态解释失败，绝不进入正式估计。

## 复现

项目根目录 PowerShell。仅重拟合与统计重绘需要本目录 CSV、NumPy、SciPy、pandas、Matplotlib 及微软雅黑。完整回放另需本机前序未全部跟踪的研究源码、数据、Numba 和 heading_unified 的 inputs、bank、expanded、faults 缓存。

```powershell
$py = '.\.venv\Scripts\python.exe'
$dir = 'imu-uwb-inekf/experiments/heading_calibration'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$jobs = @('fit_confidence','base_rate','scorecard','plot_calibration')
foreach ($job in $jobs) {
    & $py -B -X utf8 "$dir/$job.py"
    if ($LASTEXITCODE) { throw $job }
}
```

从传感器重跑时依次执行 calibration_samples、fit_confidence、base_rate、replay_calibration、chains、rapid_resets、verify_policy、insane_download、field_geometry、field_trial、field_faults、radio_audit、oracle_check、scorecard、plot_calibration，之后进入 TeX 目录用 XeLaTeX 编译两遍。
