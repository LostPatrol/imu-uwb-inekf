# 大初差捕获的全轨迹复核

[七页中文报告](../../../tex/capture_audit/capture_zh.pdf) · [原始对照方案](protocol.md) · [追加的机制检验](mechanism.md) · [排名](evidence/ranks.csv) · [原类 180°](evidence/published.csv)

核心问题是原论文中较小的航向误差能否归因于坐标无关的航向辨识能力。仅新建实验和文档。作者备份和生产实现均未修改。

## 复现入口

从仓库根目录运行 Windows PowerShell。仅从入库 CSV 验证统计和重绘，用最后一行即可。完整实验依赖项目 Python 3.11 环境、原作者备份、已入库的 strong_recovery/oursland/fast_original.py 以及 E:/datasets/dataset/flight-dataset 下 csv-data 和 survey-results。输入与作者源码摘要见 data.csv 和 inputs.py。中间的逐事件数组与绘图检查文件写入根目录 agent/codex/capture_audit。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
$py='.\.venv\Scripts\python.exe'
$dir='imu-uwb-inekf/experiments/capture_audit'
& $py -B "$dir/inputs.py"
& $py -B "$dir/oracle.py"
& $py -B "$dir/run.py" warm validate native common factor middle
& $py -B "$dir/published.py"
& $py -B "$dir/check_loss.py"
foreach ($study in 'mechanism','ledger','conjugacy','information','stability') {
    & $py -B "$dir/$study.py"
    if ($LASTEXITCODE -ne 0) {throw $study}
}
& $py -B "$dir/summarize.py"
~~~

报告源码在 tex/capture_audit，进入该目录后用 XeLaTeX 编译 capture_zh.tex 两次。内附图以 Microsoft YaHei 绘制。

## 数据和复核范围

- M1–M3 是全三条 const4-trial7-tdoa2-manual。原生队列按实际源代码取环形链路，IMU 时刻插值陀螺仪，第 k-1 个时刻的观测在 k 时刻更新。三条 IMU 与 TDoA 没有重合事件；保留原类连续测距重用上次预测的行为。使用 Vicon 辅助初始化，非自主冷启动。全程按事件统计，和上轮 45 秒、20 Hz 评分不同。旋转变换后的结果先拉回原坐标。
- native / common 各 192 行。E 是 9 维 ESKF，I 是 15 维 InEKF。offset 为输入初始扰动角，frame 为坐标表达角，单位均为度。native 用原程序初值，common 用相同左旋姿态和物理先验。factor 固定左旋，先验、行、门控全因子 96 行，其中 12 行与 common 重叠。row 0/1 是原行/一致行，gate 0/1 是原始/随行门控。middle 追加原基之外十个中间角共 60 行。bounded 是事后敏感性分析，要求四个结果位置 RMSE 全部低于 10 m。未剔除失败来计算主表。
- 原类对照由 oracle 和 published 直接调用备份类。validate 为首批六例，published 另补 M2/M3 原 ESKF 及一个半圈对数敏感点。主批量使用 Numba 等式核，ESKF 用旋转矩阵积、单位四元数梯度等价式、原程序上一时刻缓存的加速度旋转、原有无 IMU 两种传播分支。InEKF 复用旧等式核。没有逐次运行完整绘图主程序。批量 log_z/log_all 采用 trace/sin 对数，超出 π+1e-5 时改用稳定旋转向量，计 log_outside。published 为原类输出按主程序旋转向量处理，包角 yaw_deg 不依赖该对数。loss 为额外原类复核的 M2、135° 发散例。
- conjugacy 记录同时旋转世界与机体轴的独立检查。将陀螺、加计、杆臂、偏置块和先验一并变换。max_delta 为与等价表达的全程位置和矩阵元素最大差。行 0 的比较基准是相对转角相同的世界单转，行 1 的比较基准是原坐标。每次重新从原数据递推。
- mechanism 有 41 条 TDoA2 启动记录 × 5 对坐标角 × 4 组。linear 和 static 是物理独立先验下的两包理论与非线性位置检查，重复列只在 physical 行解释。native 为原群先验，physical 为独立物理先验，transport 和 consistent 分别对 physical 做位置协方差表达干预与观测行替换。连续展开的两侧增量半差称奇部。对原群先验有十对首两包一侧被拒，保留真实后续序列；两包定量结论只用全部通过的 physical。此处 beta 表示两侧初估在各自新坐标系里的绝对航向大小，不是旋转同一物理姿态造成的初差。
- ledger 为三条开发例，panel 为全部 41 条的交叉行分解，terms 为两侧半差逐列中位数。分项是给定已实现路径的代数分解，分项中位数一般不加和。0.1、0.5、1、2、5 s 采用第一个达到时刻的事件。transport 仅移除位置更新造成的新交叉项，协方差变化会改变后继增益和轨迹，不是可用的修复。极端干预出现多圈旋转，不能把展开角直接当作物理误差。
- information 的两个条件使用实际释放时间不晚于阈值的观测。参考轨迹来自 Vicon，首真值前以首帧延拓，数量见 before_gt。测距标准差取 sqrt(0.13)，独立同分布。含位置辅助先验的后验、真实重尾/相关误差下的成功率都不由此表给出。stability 是固定姿态下水平线性齐次递推，前半秒的链路几何只使用一次。另用首八条梯度周期性重复以校验渐近指数，循环结果没有计为新实测样本。

## 研究边界

原论文 [RO-MAN 2024](https://doi.org/10.1109/RO-MAN60168.2024.10731434) 与[公开实现](https://github.com/oursland/imu-uwb-inekf)分开审视。相关文献见报告第七页，检索涉及原论文题名、作者及 heading recovery、coordinate equivariance、Jacobian mismatch、UWB IMU observability、spurious yaw、covariance reset 等。未证实首创。两包符号和固定角指数各自有受限前提，不能推成完整滤波器捕获定理。所有数据都存在项目历史暴露，无跨设备盲测结论。
