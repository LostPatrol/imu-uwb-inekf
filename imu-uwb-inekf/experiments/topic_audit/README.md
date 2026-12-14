# 大初差恢复和解析候选核查

[中文报告](../../../tex/topic_audit/audit_zh.pdf)附公式、逐条结果和文献。见 [protocol.md](protocol.md) 的样本选择和追加顺序。未改滤波器、优化器或旧稿。

从仓库根目录执行。只重建统计和图时执行最后一行即可，逐行数值已入库。前三步需要本地 UTIL 数据及 split_handoff/oursland 的项目环境、作者备份和本地依赖。脚本校验原类文件的 SHA256。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$dir='imu-uwb-inekf/experiments/topic_audit'
.\.venv\Scripts\python.exe -B "$dir/author_pair.py"
.\.venv\Scripts\python.exe -B "$dir/author_pair.py" --manual
.\.venv\Scripts\python.exe -B "$dir/first_packet.py"
.\.venv\Scripts\python.exe -B "$dir/tables.py"
~~~

- author_pair 和 author_manual 每行是一次 45 s 运行。log_offset 为 SO(3) 对数第三分量附加量，physical_yaw 为相对初始真值的实际有符号角，frame 为额外世界基旋转，单位均为度。初态先构造再换基。未重现原文全程统计。
- first_packet 在两条 trial4 的首包前按原队列预测。sweeps 使用同一先验的 360 个坐标表达，每个只调用一次原类更新。fd_error 检查预测量测对负左扰动的数值导数，disagree 检查实际与一阶残差比是否大于 1 的分类。
- archived_trial2 从本机 finite_error_audit/evidence/world_frame_additional.csv 抽取相关列。geometry 0 / 1 为作者行 / 一致行，均有一致门控和物理航向 2 rad 先验。这是历史独立实现对照，原始历史实验目录未随本次提交。
- B 输入为相邻 radio_inertial_models 下 evidence/paired_acquisition 的 delft_new_objective_seeds、qdrone_window_controls 两表和 flight_seed_timing 的 paired_window_ms、summary 两表。missed_cases 的正 delta_xy_m 表示解析候选比普通起点误差大。QDrone 用棱镜代理，评估次数按原表 raw_nfev，不与 Delft 的 total_nfev 横比。

查新按题名、作者及 InEKF UWB TDoA heading recovery、world-frame equivariance、4-DOF relative pose distance yaw、range-only polynomial lifting、inertial initialization 等组合核查。区分[原文](https://doi.org/10.1109/RO-MAN60168.2024.10731434)和[原类](https://github.com/oursland/imu-uwb-inekf/blob/main/scripts/estimation/inekf.py#L275-L309)。[2019 年四自由度测距方程](https://pmc.ncbi.nlm.nih.gov/articles/PMC6832560/)式 (14) 为现稿常平移情形的直接先例。查新不能证明不存在同类工作。
