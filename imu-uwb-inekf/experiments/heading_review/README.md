# 未知航向多假设初始化核验

[中文五页报告](../../../tex/heading_review/review_zh.pdf) · [比较约定](protocol.md) · [主表](evidence/scores.csv) · [录制配对](evidence/paired.csv) · [逐数据集](evidence/by_dataset.csv) · [超米窗口](evidence/failures.csv)

无提示单标签 IMU/UWB。主实验沿用 heading_scope 的 143 个 TWR 窗口（五组、57 条录制）。另有同录制后段 18 窗和换标签 9、22 窗。主实验只验证历史协议，未改估计器。主表没有使用带上次航向提示的重启结果。

## 结果怎么读

- J 是第 5–29.95 秒航向误差 ≤15° 且水平误差 ≤0.20 m 的时间占比。early 是 0.65–4.95 秒，at5 是单个评分时刻，前导缺失算失败。confirm 用真值检测连续 41 个点均达标的首次末时刻，未在 20 秒内达到记 20 秒。J 不是整次启动成功概率。
- 分数先平均同录制，再等权数据集。paired.csv 中 delta 为 a 减 b，比例差乘 100 得百分点。数据集内按录制配对重抽 20000 次，种子 20261215，lo/hi 为百分位区间。正负次数按录制，权重与宏平均不同。分层只反映已有环境内的样本波动，未调整多重比较。与旧表微小区间差异来自随机种子。
- [GG0 与 EE0](evidence/windows.csv) 都调用 invariant.advance，GG 用完整群校正、重置，EE 用物理坐标右乘姿态、加性速度位置及对应重置。相同前端与输出使 EE 能检验两种更新，不能替代独立开发的 ESKF。Single 取零度和全圆宽度；四路、十二路同时改了分支数和局部先验方差。均为单次运行预算，GGavg、EEavg 分别平均三个网格相位得分，不合并轨迹。
- DiagEE 用单种子稳健前缀均值和固定速度位置协方差。PrefixEE 和 PrefixGG 换为前缀联合协方差。GG0 和 EE0 再加几何多种子和延迟复核。wait 仅表示完整方案在该案例触发等待。选定种子后会回放验证段，首发前不用未来观测。各步效果依赖加入顺序。
- [简化组](evidence/simple.csv) 为主复跑后的探索。既有 Cell 初始化保留 R 与杆臂的位置变换，不加切向速度和杆臂交叉协方差。26 表示均匀扇区标准差约 26°，45 表示半间距，只借用宽度规则。两组都保留项目的前缀均值、鲁棒更新和评分，仍属内部对照。
- [统一选路核验](evidence/selector.csv) 为追加诊断。RangePick 将外部四起点的在线测距选路规则用于 GG，起算时刻随各系统首发变化。Hard 按本身的累计创新评分逐时改选。Commit5 从首次达到 5 秒起固定一路。P95、P99 需同一路连续 21 点满足对应权重，未触发则仍保留四路。work 是回放推算的传播量。changed 是选定路与末时刻最高权路不一致，不能当误交率。[旧串行计时](evidence/timing.csv) 不含编译、磁盘、最初粗解和评分。
- [历史文献对照](evidence/legacy.csv) 复用原结果。GB4 为 [SFUISE](https://arxiv.org/abs/2301.09033) 加强移植，Kim4 为 [i-ASL Python 核](https://github.com/i-ASL/Tightly_Coupled_UWB-IMU_Fusion/blob/374d272087030b581e8ff340ae1f9a358a6417e1/scripts/esekf.py) 适配。均为本地四起点扩展。后缀 best 均用真值逐窗选整条，不能用于线上。reference_xy_le1 按参考方法事后筛窗，仅诊断极端样本。
- [相位极差](evidence/phase_span.csv) 是事后统计量。相位 0、30、60 度不改变传感器或真值，只改变网格起点。按首评分时刻参考航向绝对值划分 near 和 far，阈值 15 度。zero 只表示数据片段 start=0，未必对应设备上电。场地构成不同，不能直接以两层作因果对比。
- [当前统一版](evidence/wide_scores.csv) 复用 heading_unified 的 starts 中 source=None 和 no_cue_controls 中 EE。TWR 包含后段，Myhal 按场次聚类。另存 [原生 TDoA](evidence/tdoa.csv)，原作者类使用传感器初始化，和公开示例从真值构造初值的条件不同。

## 查新结论

全圆候选及基于创新的融合见 [PX4](https://github.com/PX4/PX4-Autopilot/blob/main/src/modules/ekf2/EKF/yaw_estimator/EKFGSF_yaw.cpp) 和 [技术公开](https://patents.google.com/patent/US20210325546A1/en)。同行评审的多姿态对准见 [Zhong 等](https://www.mdpi.com/1424-8220/25/9/2645)，测距相对方位分支见 [Chakraborty 等](https://doi.org/10.23919/ACC.2018.8431743)。[UWB 几何歧义](https://isprs-annals.copernicus.org/articles/V-1-2020/317/2020/index.html)和[旋转投影均值](https://doi.org/10.1137/S0895479801383877)亦有先例。任务和输入差异见报告第 3 页。没有找到完全等同的公开系统，不能据此认定首次。相同起点数没有保证同算力和同等调参。[FUSION 2027](https://www.fusion2027.org/call-for-papers) 接受原创系统和应用，当前证据不足以证明本组合领先成熟通用多假设方法。

## 复算

在根目录用项目 Python 执行。已有 CSV 即可复算统计及作图，作图用微软雅黑。TeX 用 XeLaTeX 在 tex/heading_review 下编译两次。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$d = 'imu-uwb-inekf/experiments/heading_review'
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
& $py -B -X utf8 "$d/summarize.py"
& $py -B -X utf8 "$d/figures.py"
~~~

完整回放还需本机未全部纳入版本管理的 heading_scope、heading_field、heading_support 等依赖、原校准窗口和轨迹缓存。依次运行 recheck.py、simple.py、selector.py、summarize.py --snapshot、figures.py。首个脚本复跑 192 窗并核对六组历史轨迹指标，第三个脚本校验缓存的软输出与 5 秒决策。--snapshot 从已有实验重取外部基线与统一版等表，本轮未重新编译或运行外部文献优化器。
