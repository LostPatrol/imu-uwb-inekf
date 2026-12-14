# 纯位置观测与航向边缘核查

[五页中文报告](../../../tex/reset_audit/audit_zh.pdf) · [主方案](protocol.md) · [追加方案](stationary_protocol.md) · [配对结果](evidence/pairs.csv)

在无传播、零杆臂及独立物理先验下，逐包群回缩对纯平移的微分产生位置与姿态相关。下一包测距的梯度在该相关方向有分量时，局部高斯航向边缘精度增加。一般风险见 [Ge 等，Remark 4.10](https://arxiv.org/pdf/2507.04568v2#page=8)。两次更新的闭式判据是本次推导，优先权未确立。已有联合更新能消除同帧顺序差。未建议改生产默认或按原题投稿。

## 检索范围

2026-12-15，公开论文、arXiv 文献检索、作者全文、期刊与会议页面、GitHub 公开源码。主要查询组合含 invariant EKF + covariance reset + spurious yaw / unobservable directions / Fisher information，sequential EKF + measurement order / batch，SE₂(3) + position attitude coupling，IMU UWB + order / heading / reset，中文“不变卡尔曼滤波 航向 不可观 静止 协方差重置”。随后从 [Berkane 教程](https://arxiv.org/pdf/2603.07143v3#page=26) 第 45 条引文返回 Ge 等全文，以标题、IEKF with reset 和 unobservability 继续检索。没有覆盖全部订阅数据库。不能以未检出精确重合证明首创。

| 文献或实现 | 直接相关点 |
|---|---|
| [Huang 等](https://people.csail.mit.edu/ghuang/paper/Huang2009IJRR.pdf)、[Brossard 等](https://arxiv.org/abs/1903.05384) | 已有虚假信息和对称性相容的分析。固定测站的航向条件独立与 SLAM 规范自由度不同。 |
| [Ge 等流形 EKF](https://arxiv.org/abs/2309.06008)、[Maurer 等定理 1](https://arxiv.org/abs/2506.01514)、[Ge 等期刊版](https://doi.org/10.1016/j.conengprac.2025.106656) | 微分传递和左右等价已有理论。Ge 等预印本 v2 第 8 页直接讨论重置把信息混入不可观方向。 |
| [分组更新](https://arxiv.org/abs/1503.02857)、[序贯 MEKF](https://www.mdpi.com/1424-8220/18/5/1414)、[Gramsch 等](https://arxiv.org/abs/2408.00417) | 分组、重线性化及批处理消除顺序差均有先例，应用对象有差异。 |
| [Oursland 原类](https://github.com/oursland/imu-uwb-inekf/blob/main/scripts/estimation/inekf.py)、[主循环](https://github.com/oursland/imu-uwb-inekf/blob/main/scripts/estimation/main.py) | Joseph 更新后没有完整重置。correct 读取 X_hat、P_hat，预测才刷新。连续调用与中间零时长预测分列。 |
| [i-ASL C++](https://github.com/i-ASL/Tightly_Coupled_UWB-IMU_Fusion/blob/374d272087030b581e8ff340ae1f9a358a6417e1/src/tightlyCoupledFusionLIEKF.cpp#L110-L130) | 8 维联合更新。逐条实验由本项目实施。 |

## 复核

项目根目录，Windows PowerShell 和项目 .venv。下列命令中 verify.py 仅用 NumPy、SciPy、pandas、Matplotlib、微软雅黑和所附 CSV 重建推导交叉检验、配对表与图。null_test.py --author-only 只读调用已跟踪的原作者类。TeX 在 tex/reset_audit 下用 XeLaTeX 两次编译。

```powershell
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$dir = 'imu-uwb-inekf/experiments/reset_audit'
& $py -B -X utf8 "$dir/null_test.py" --author-only
& $py -B -X utf8 "$dir/verify.py"
```

完整回放另需 E:/datasets/dataset/flight-dataset 与 E:/datasets/iasl-uwb-imu、Numba、rosbags、PyYAML 和前期本机模块 heading_mechanisms/{mechanism,panel}、heading_transfer/{protocol,absolute,streams,iasl_check,evaluate}。原有模块部分未纳入 Git，只有本次检出无法完整重放原始传感器。使用 -B 防止向备份目录写字节码。重跑会重建同名表，须核对正文。

```powershell
& $py -B -X utf8 "$dir/null_test.py"
& $py -B -X utf8 "$dir/observed.py" clocks
& $py -B -X utf8 "$dir/observed.py" flights
foreach ($job in 'static','dynamic','sensitivity','verify') {
    & $py -B -X utf8 "$dir/$job.py"
    if ($LASTEXITCODE) { throw $job }
}
```

## 证据与限制

- [null](evidence/null.csv) 和 [checks](evidence/checks.csv) 为解析与数值对照。author_stale 的零响应来自未传递后验，c=0 仅表示该例的输出，不代表联合更新。左右微分检验使用 SciPy 的矩阵指数 Fréchet 导数，避开滤波器里的级数实现。
- [clocks](evidence/clocks.csv) 在单条录制内部按原始浮点时标查重。[flights](evidence/flights.csv) 为三条 i-ASL 的 7 个先验、3 个策略，均比较同一消息正逆序。first_gap 为前缀后首帧无传播的角差，order_rms 为 5 至 44.95 秒的轨迹间航向差。首帧角差按主值，真值配准只影响 yaw、xy 等参考指标。fit1、fit2 采用前缀常速度模型形式协方差。不同先验均复用同一录制。
- [static](evidence/static.csv) 取所有 UTIL 开头 0.5 秒。静态试验固定倾角，仅世界竖轴转角与位置有先验方差。真实杆臂下参考后验按独立高斯噪声积分，以标签位置为积分变量，合并同向锚对充分统计量，局部最小二乘建议分布经密度比校正，三维 Gauss–Hermite 每轴 7、11 点和角度 56、88 点，比较后验圆均值。实际滤波沿用 Huber 和门控，参考模型不含这些处理，不能将差值全归于耦合。native 用原类、主循环的有向环形锚对筛选、预测调度和原始群对角先验，不能和其余全包列作受控比较。
- [dynamic](evidence/dynamic.csv) 是追加的完整 IMU 对照。首姿、位置来自首个 Vicon 样本，速度与偏置初始为零。使用加计和原测距事件时刻的并集，IMU 插值、相邻均值及既有离散噪声规则。分割步长会影响模型噪声。GG 完整群回缩，GX 只清除物理空间位置对姿态微分，EE 物理加性，EP 只将该耦合加回 EE。真实杆臂及运动不满足零信息假设。error 为相对窗口最后动捕样本的有符号航向误差，xy 为水平距离。均以度、米计。var_z 是局部竖轴旋转分量的方差。
- [sensitivity](evidence/sensitivity.csv) 为事后初值敏感性。每条每种宽度使用同一组 8 个九维标准正态样本及其相反数，按姿态右扰动、世界速度和位置标准差缩放，偏置不扰动。draw=0 复核未扰动结果，不混入其余 16 次。保持航向为直接沿用初始角。输入误差是人为采样，不是独立实测重启。
- pairs 的 delta 为 GG 减 reference。aligned_median 给出录制配对差的中位数，另列两组各自中位数。aligned 与 perturbed 统一比较平均绝对误差。每次以录制为单位抽取 78 条、共 2 万次，区间仅描述已用场地，未做多重校正。若激励、杆臂或相关先验带来真实航向信息，抑制修正也可能伤害估计。
