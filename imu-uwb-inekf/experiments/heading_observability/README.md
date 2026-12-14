# 测距方向、运动激励与惯性定位恢复

研究实验基于 `a0b947e` 及 `90ab686` 的数据协议。保留原运动尺度、初始化、提示来源和分支预算。生产默认和投稿稿件不变。查看[中文公式和实验图](../../../tex/heading_observability/observability_zh.pdf)。

## 估计与对照

`opportunity.estimate(sensors,state,sd,cue=None,spread=None,method=BASE,kind=1)` 返回发布轨迹和完整分支。输入与 `heading_unified` 相同。IMU 为 100 Hz，单位 g、度每秒，测距单位米。先验航向是 0.60 秒末的绝对角度，单位度。20 Hz 输出的前 21 列沿用上一版，21–24 列是近期测距对位置、竖直轴转角、陀螺和加速度计偏置的归一化信息得分。25–30 列依次为距最近通过门控的测距时长、累计接收及到达条数、位置子块迹、分支水平标准差与未边缘化的水平最小特征值。发布层取分支加权均值，不能当作融合后验协方差。

- 复用 `invariant.advance` 和 `absolute.coupled_step`。每次预测把历史信息矩阵逆向换算到当前世界系物理切空间。保留 1 秒指数记忆，按通过鲁棒门限的观测行累积。按 15 维尺度归一化后求逆，控制量取上个 20 Hz 时点。该设计忽略了过程噪声和历史重线性化，不能代替严格非线性可观测性判定或实际误差界。
- Base 与旧版同条件。Guard 对弱方向缩减增益并补回后验协方差。Curve 近似距离 Hessian 偏差，Both 再用 Guard。Repeat 按同一链路近期重复次数折扣。Directional 再乘相应方向的已有信息比例平方。Speed 每整秒沿弱约束方向添加宽松的零均值速度先验，Unconditional 全向始终施加相同尺度，Combined 合并 Directional 与 Speed。速度建模仅为探索，有持续高速偏置风险。
- ESKF 使用相同传播、物理观测和初始化，切换到物理均值及重置。Physical 为 ESKF 加 Speed。Before、During、After 只在已知删测区间前、中、后改用物理校正。MeanOnly 和 ResetOnly 为恢复后交叉干预，均不作为可部署滤波器。Hybrid 在上一个评分时点水平得分不足 0.5 时改用物理校正。Recover 要求先达到 0.5，再连续 20 个发布点低于 0.5，切换持续至最近一次弱约束后 1 秒。后两者不读取删测时间或真值。

## 证据和限制

| 证据 | 口径 |
|---|---|
| [原始组](evidence/summary.csv) | 548 窗，348 次重启。按人或录制、单元、数据集逐级等权。重采样在数据集内按录制或场次成对进行。提示固定在旧版，未做新版本递归交接。 |
| [前瞻诊断](evidence/forecast.csv) | 每窗 5,7,…,27 秒读取指标，后续 2 秒、40 个参考点完整才记分。比较位置 RMSE 超过 20 cm 或 1 m、航向 RMSE 超过 15° 的排序 AUC。time_ 前缀表示在同一重启时长内算 AUC 后等权，单一类别的时点省略。 |
| [人工删测](evidence/matched.csv) | 9 类来源每类按文件名取每个单元最后一窗，再取最后 4 个单元，ISAS 仅 2 个。34 个样本包含共享录制的标签。8–20 秒保留在 1.2–8 秒出现最多的链路。对照在每 250 ms 原始包中随机等量抽取，种子 20261214。统计跨窗等权，两个条件下包内时刻、链路偏差可能不同。 |
| [分段替换](evidence/recovery.csv) | 同一批单链路压力窗，以 5–8、8–20、20–30 秒分段。wins、losses、ties 是相对 Base 恢复期联合达标率的逐窗变化。干预比较的是整段输出，无法割裂后续轨迹和分支选择。 |
| [追加删测](evidence/transfer.csv) | 按录制或场次排除首批用过的单元，不含辅助标签，每个来源按名称取前 3 个剩余单元的末窗，不足则全取。六类共 16 个单元。删测从 8 秒开始，恢复后 10 秒等窗平均。四个条件共享同一批单元，按 16 个单元配对自举。不能视为独立新场地。 |
| [INSANE](evidence/sites.csv) | 过渡 1、2 标定，3 号复测。室内 3 前 60 秒标定，后段仅供诊断。正文引用 restart 且 full 的窗口，其他含部分参考、无参考和冷启动全部保留。17 和 24 个窗口各自重叠。 |
| [QDrone](evidence/outdoors.csv) | 按公开锚点、原始 IMU 和测距每 30 秒无提示重启。保留首次 0.6 秒至少 3 锚、5–30 秒参考覆盖至少 95% 的完整窗口。未使用机载四元数、高度或逐记录真值拟合。天线杆臂未知设零，用棱镜位置近似，仅报水平误差。原始 24 个文件含失败录制，6 个室内文件缺所需重力约定，8 个无参考，10 条可评分录制含 74 个达标覆盖窗。覆盖不足另记 partial。 |

本批全为开发或历史数据复测。外部数据见 [INSANE](https://www.aau.at/en/smart-systems-technologies/control-of-networked-systems/datasets/insane-dataset/) 与 [QDrone](https://benchmark.qdrone.ausmlab.com/datasets/)。INSANE 室内 1、2 传感器压缩包目录无 UWB 表。MILUV 本轮下载返回 HTTP 403。尚无新场地独立盲测。理论背景见 [Goudar 等的可观测性分析](https://arxiv.org/abs/2107.14326)。

## 复核

在根目录用 Windows PowerShell 和项目虚拟环境。汇总仅需已提交的证据及上一版 CSV、NumPy、SciPy、pandas、Matplotlib 和微软雅黑。

```powershell
$py = '.\.venv\Scripts\python.exe'
$d = 'imu-uwb-inekf/experiments/heading_observability'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
foreach ($job in @('audit','figures')) {
    & $py -B -X utf8 "$d/$job.py"
    if ($LASTEXITCODE) { throw $job }
}
```

从传感器全量重算，先按上一版说明准备本机未全部跟踪的历史源码、输入与分支缓存，以及 E:/datasets 下的 INSANE 和 QDrone。重算顺序如下，最后重复汇总、绘图并在 tex/heading_observability 使用 XeLaTeX 编译两遍。重跑会更新本实验同名 CSV。

```powershell
foreach ($job in @('verify','observational_trials external','observational_trials',
                   'interventions','interventions velocity','interventions external','interventions recover',
                   'uncertainty','challenge','challenge controls','challenge recover','recovery','replication',
                   'outdoors','outdoors controls','outdoors recover','audit','figures')) {
    $parts = $job.Split(' ')
    $extra = @($parts | Select-Object -Skip 1)
    & $py -B -u -X utf8 "$d/$($parts[0]).py" @extra
    if ($LASTEXITCODE) { throw $job }
}
```

`verify.py` 检查离散逆传播的有限差分、单方向静止的零信息、Joseph 等价、对照分支与 8 秒截断前缀。`audit.py` 重新对齐旧版主表和 INSANE 基准。联合达标率 J 的完整分母为 5–29.95 秒，缺失参考按失败，RMSE 只计有效样本。主表未采用观察结果后的方案替换。
