# 航向先验可靠性与运动自适应不变滤波

研究目标是用同一套规则处理无提示启动、带提示重启和提示偏差。保留单标签 IMU/UWB 不变滤波与已有的位置初始化。沿用各传感器原标定、测距定义和观测噪声。当前工作只改研究实验，生产默认和投稿稿件保持原样。

## 入口

- `unified.estimate(sensors, state, sd, previous=wide, gap=seconds)` 接收前窗全圆轨迹和相邻窗口起点间隔，返回发布轨迹、当前全圆四路和诊断量。历史截至重启前 50 ms，按陀螺推至新前缀末。也可单独传 `cue`（0.60 秒末的绝对航向，单位度），其历史支持分为零。两者都省略时仅走四路。返回轨迹前 16 列为时间、位置、速度和行优先排布的旋转矩阵，混合后的内部诊断列不能当作联合后验协方差使用。
- `motion_filter.py` 从 IMU 尾随均值和指数均方根估算运动强度。传播噪声标准差倍数在 0.2 到 1 之间变化，启动前缀改变重力对齐和倾角先验。沿用 `invariant.advance/epoch`，各分支使用相同运动规则。输入为 100 Hz，角速度为度每秒，比力单位为 g。测距行支持绝对距离或 B 减 A 的距离差。
- `unified.resolve` 用历史两对宽分支分歧设置支持分，当前两对彼此一致时允许其抑制可疑窄路，再合并累计稳健创新损失。质量只影响发布，未做概率校准。检测时以窄路质量低于 0.5 表示偏向全圆解。
- 采用完整的前缀位置初始化状态，个别几何歧义延迟到 1.2 秒才发布。这里验证的是因果顺序回放。未实测硬件实时性能及多次递归继承。

## 结果与判读

`evidence/` 中 J 是 5 至 29.95 秒航向误差 ≤15° 且水平误差 ≤20 cm 的时间占比。T 是连续 41 点联合达标的首次末时刻，失败计 20 秒。按录制求均值后数据集等权，Myhal 先平均同场各人再平均五场。光学缺测在 J 中计失败，RMSE 只算有效参考。先看 `available.csv` 的全量使用情形，再看 `restart_summary.csv` 的自然继承子集。

| 数据 | 全量窗口 | 无历史用四路，有历史继承，旧 → 新 J | 仅继承重启，旧 → 新 J |
|---|---:|---:|---:|
| 五组绝对测距 | 161 | 76.56% → 77.11% | 87 窗，81.20% → 82.41% |
| UTIL | 310 | 79.52% → 81.63% | 231 窗，81.21% → 83.95% |
| Myhal | 46 | 67.28% → 70.52% | 27 窗，75.45% → 80.62% |
| STAR-loc 第二标签 | 9 | 81.32% → 81.05% | 3 窗，81.00% → 79.87% |
| AAU 105 标签 | 22 | 24.58% → 24.58% | 无可用交接 |

- `starts.csv` 分开给出无提示和名义零偏转两种启动。后者使用原始倾角基准的零偏转，与已有可靠航向不同。读取 CSV 时用 `keep_default_na=False` 保留字符串 None。Myhal 无提示四路最坏水平 RMSE 从 993.68 米降至 0.168 米。仅调对齐和传播仍有一窗 32.43 米，见 `traces.csv`。运动门限乘 0.8 或 1.2 的结果在 `control_summary.csv`。
- `paired.csv` 的 OldMix 沿用旧提示与旧运动模型，Fixed 保持旧提示与旧历史分歧，仅改变下游算法。KimCue、GBcue、Centered、MixCentered 沿用上一轮相同提示的文献适配和同输入消融。Unified 使用重算的提示，AdaptiveQ 在同一运动处理下保持两组初始等质量，Past 固定历史支持分，First 在当前分支分裂时仍惩罚不可信历史，EE 固定同一新提示和历史支持，用 ESKF 更新和重置。分支预算均为四宽加一窄，单窄、四宽和文献对照则按各自原配置。
- `separation.csv` 单列前后不重叠的 34 个五组重启，仅覆盖其中四个数据集。`effects.csv` 以录制或场次为配对单位分层重采样。任一层只有一个单位时不报区间。数据用于候选选择，区间只描述本批数据的不确定性。
- `endpoint_detection.csv` 和 `endpoint_scores.csv` 使用时刻匹配的 0.60 秒参考。五组有 53 个重叠窗口能从前窗参考复核，另 34 个仅有从 0.65 秒开始的缓存。UTIL 与 Myhal 分别用原始参考、固定标定后的光学插值。`detection.csv` 和重启分组沿用旧 0.65 秒口径，Myhal 错误数因此从同刻的 5 个变为 2 个。按 0.65 秒分组时，五组 17 个坏提示的分组等权收益主要受唯一的 LSY 窗影响。
- `decisions.csv` 与 `faults.csv` 为自然重启及六类外加偏角。仅更改提示，沿用原历史可信度。中等偏角仍难以排除，UTIL 自然重启也未追平单窄路。两类更新未拉开稳定差距。Myhal 已作为开发集，尚无新场地盲测或主动交付保证。
- `development.csv` 的首字母 N/D/P 分别表示窄路固定、历史分歧调宽、混合角标准差调宽，第二字母为历史特征，末位为权重幂次。`conflict.csv` 对比了当前分支协方差标准化分歧与历史支持分。最终采用两对分支角度一致性，所有试验共享原有参考，不能充当独立重复。

## 复现

在项目根目录使用 Windows PowerShell。仅复核主表、重采样与绘图时，当前目录提供的 CSV 已足够，依赖 NumPy、SciPy、pandas、Matplotlib 和微软雅黑。TeX 目录为 `tex/heading_unified`，用 XeLaTeX 编译两遍。

```powershell
$py = '.\.venv\Scripts\python.exe'
$dir = 'imu-uwb-inekf/experiments/heading_unified'
& $py -B -X utf8 "$dir/audit_unified.py"
& $py -B -X utf8 "$dir/plot_unified.py"
```

完整回放依赖本机既有 `heading_adaptive` 及其关联实验源码、首包时标缓存、旧基线证据和 E:/datasets 原始数据。之前的研究目录尚未全部纳入 Git，单独检出本轮文件只能复核表图。重跑改过标定或代码的实验要使用空的本地 results 缓存。下方顺序包含可选的候选分析和最终检查。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$jobs = @('streams_unified','trajectories','width_trial','fault_tracks','matched_controls',
          'cue_diagnostics','conflict_trial','motion_panel','evaluate_unified','field_checks',
          'endpoint_check','case_trace','check_unified','audit_unified','plot_unified')
foreach ($job in $jobs) {
    & $py -B -X utf8 "$dir/$job.py"
    if ($LASTEXITCODE) { throw $job }
}
```
