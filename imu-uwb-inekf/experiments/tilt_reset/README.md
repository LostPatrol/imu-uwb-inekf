# 联合姿态失准与群重置

[七页中文报告](../../../tex/tilt_reset/tilt_zh.pdf) · [查新与适用边界](prior_art.md) · [主试验](protocol.md) · [同时间预算及全段核查](extra.md) · [追加时段](followup.md)

研究针对已有 Myhal 运动截流回放的正例。固定使用 [上一轮](../early_information/README.md) 的真实传感器流、校准、时间与切换方式。对照只在独立研究脚本运行，未更改生产算法和作者备份。仅讨论单标签 IMU/UWB 原始 TDoA。没有新采集的故障数据或新的独立盲测场地。

## 记录和口径

- MijX 为 Myhal 布局 i 第 j 场、追踪器首字母 X，使用 1-2、1-3、2-1、2-2、2-3。外部目录 E:/datasets/myhal/uwb_csv_dataset，沿用 [第一场标定](../drift_scope/evidence/myhal_calibration.csv)，安装角和延时只用于参考，已知 IMU 常值偏置先扣除。Uij 取 UTIL 布局 i 的 trial7 manual j，全部七条手飞，目录 E:/datasets/dataset/flight-dataset。布局三 1、2 及布局四均为 TDoA2，其余为 TDoA3。协议二仅正向环形链路，协议三全量。两套设备与运动不同，不能隔离硬件本身的效应。标定与数据在其他任务已接触。
- 共同起点后截去 0、20.6、41.2 s，取剩余三流首样本中最晚者再加 0.6 s，作为回放零点。原始组为 26 个首窗和 52 个截流运动窗。延伸组从 61.8 s 起以同一步长取全部剩余能覆盖 20.6 s 的段，共 26 窗，Myhal 仅两场八条。每次时标因传感器采样略有偏差。截止后无数据进入初态，当前光学参考仅用于事后评分。时间间隙来自排序后输入，不能检测全部软硬件复位。
- 沿用 [basin_audit](../basin_audit/README.md) 的 50 Hz 同一物理传播、NIS 25 与 Huber 2，统一 15 维先验，倾角和航向标准差 0.08、2 rad。EE 为 ESKF，GG 前 25 步群校正、之后共用 ESKF，保留各自后验。GE 只换均值，EG 只换重置。两者只作中介检查。每次干预同时应用于双方，位置速度、杆臂、偏置等相同。其余技术约定见前轮。
- sensor 模式只用传感器给定初值。除 Full06 和 Full3 外只换倾角，保留旧基角、位置和速度，未采用 VQF 的自由航向。circle 是以此基角为起点每 15° 一格的等权数值积分。24 个角并非独立样本。cap 需 0.5–20 s 之间连续 101 个 50 Hz 点达到航向 ≤15°、水平 ≤20 cm，delay 为该段末时，失败 20 s。angle 用完整 SO(3) 角距替换航向。J/Jso 是 5–20 s 时间达标率。div 指水平误差一度大于 10 m 或中止，fail 指末 250 点航向 RMS >30° 或水平 RMS >0.5 m 或中止，stable 要求曾达标且无上述失败。缺口上界和下界对跨越 >0.1 s 光学帧空档的点以全成功和全失败作界定。所有中止保留。平均净差是 G 减 E。
- 同场先平均设备和窗口，再平均场次。UTIL 按录制等权。summary 的 n 为窗口数，blocks 为场次或录制数，Lo/Hi 为 20000 次按块配对重采样分位数。omitMin/Max 为留一块后的最小/最大净差。flipP 枚举所有块符号，依赖对称与独立假设，不处理多重比较。strata 和 pathway 描述事后分层，用逐窗口等权，不能替代按场的主结果。

## 证据与限制

1. [inventory](evidence/inventory.csv) 包含传感器起点、频率、间隙和时长。study.py 生成 [starts](evidence/starts.csv) 和摘要，evaluate.py 负责 [参考核查](evidence/audit.csv) 与回放。Old 用段首加速度均值。Fresh 是从最近 0.6 s 开始的官方 VQF 6D，History 从录制开始连贯处理。仅 200 Hz 采样率作为输入，未调默认方向滤波参数。过往窗口的姿态、位置或真值均未直接馈入。extra.py survey 对整段做相邻的 0.6 s 检查，连续分支跨段保留状态，每段输入仅在段内插值。与对同一终点重采样整段的 History 有微小重采样差别。[片段汇总](evidence/survey_summary.csv) 不估计重启发生概率。
2. align.py 将 [Wu 与 Pan 的位置积分思路](https://arxiv.org/abs/1207.1550) 适配为直接的短时 TDoA 目标。先在各段求无线快照，消去常数和线性项，SVD 解出 Wahba 姿态，再加四个 VQF 倾角与相隔 90° 的末端方向，逆积分回起点作为优化种子。200 Hz 中点积分，不估计该小段内的偏置变化。各包按实际时标线性插值位移，杆臂包含在位移内。固定每次最多 70 次求值，保留最低已测鲁棒代价。局部收敛不等于全局可辨识。Tilt3 仅取 3 s 拟合的倾角，Full3 同时给位置、速度和全姿态。两者多使用 2.4 s 历史。补充的 Tilt06、Full06 严格只用 0.6 s，不对该输出额外撒角。各起点终止与候选差见 [fits](evidence/fits.csv)、[短窗](evidence/short_fits.csv) 与 [延伸](evidence/more_fits.csv)。短窗有四个起点未达终止条件，但各窗最低代价候选均正常结束。
3. [summary](evidence/summary.csv)、[分时刻](evidence/by_clock.csv)、[分场](evidence/blocks.csv) 和 [逐记录](evidence/records.csv) 由 pair_stats.py 汇总。主回放为 main、old，短窗为 short，延伸为 more。wide 是前轮的共同宽先验 0.32 rad，iso 直接使用世界物理水平等方差，gaussian 用原核关闭拒包和降权。后者是在查看路径和交叉组后追加的条件敏感性核查，无单独门控因果解释。contrasts 给出相同窗口中 Fresh 净差再减去各替代条件净差。
4. [交叉组](evidence/pooled_terms.csv) 为 Myhal 初始两个运动截流点。local.py 对未撒角 E 轨迹每个接收包单独换一次重置，再在下一原始包处终止干预；不跨出 0.5 s 观察窗。比较姿态分子和接受时的增益差，保留拒包，按窗求增量差均方根后聚合。方向正负是下一包相对 E 的倾角余弦差。局部 [计数](evidence/local_summary.csv) 搭配 [高失准子组](evidence/strata.csv) 和 [轨迹](evidence/pathway.csv) 阅读。轨迹表的 unused 包含中止后无法使用的包，缺失角度按 180°，位置超差不计达标，escaped 表示该时刻误差 >10 m 或中止。该路径图用了全部 24 个角，和局部试探的单初值不同。
5. [checks](evidence/checks.csv) 含累计 912 对上轮达标和时间率复算、四录制物理截断后初值复算、有限差分、解析分子差与增益差、事件边界与配对完整性。SHA256 统一换行，供归档核查，不能充当外部预注册。

## 复现

项目 Windows PowerShell，Python 3.11 项目 .venv。已有证据时仅需运行最后一组的 pair_stats.py 与 figures.py，即可重建汇总和图。全量回放及 verify.py 另需原始传感器数据与 VQF。本机把官方 wheel 解到项目过程目录，未修改现有环境。若需要恢复，在项目根目录执行以下代码一次。

~~~powershell
$ErrorActionPreference='Stop'
$tmp='agent/codex/tilt_reset'
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$pkg=(Invoke-RestMethod -Uri https://pypi.org/pypi/vqf/2.1.2/json).urls | Where-Object {$_.filename -eq 'vqf-2.1.2-cp311-cp311-win_amd64.whl'}
Invoke-WebRequest $pkg.url -OutFile "$tmp/vqf.zip" -UseBasicParsing
if ((Get-FileHash "$tmp/vqf.zip").Hash -ne '99eceab93e1cd671bdadbd344bd7115dc12d4b14ac99c64287a1f4cd02fd0211') {throw 'wheel SHA256'}
Expand-Archive -LiteralPath "$tmp/vqf.zip" -DestinationPath "$tmp/vendor"
~~~

完整复算会重写相应证据。环境差异可能造成末位浮点差或迭代次数变化。

~~~powershell
$dir='imu-uwb-inekf/experiments/tilt_reset'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
function Invoke-TiltReplay([string]$step) {
    $items=($dir+'/'+$step).Split(' ')
    & .\.venv\Scripts\python.exe -B -X utf8 -u @items
    if ($LASTEXITCODE -ne 0) {throw $step}
}
foreach ($s in 'study.py','evaluate.py audit','evaluate.py main','evaluate.py old','evaluate.py cross','evaluate.py iso','extra.py starts','extra.py outcomes','extra.py survey','local.py','extend.py starts','extend.py main','extend.py wide','pathway.py','gaussian.py') { Invoke-TiltReplay $s }
foreach ($s in 'pair_stats.py','figures.py','verify.py') { Invoke-TiltReplay $s }
~~~

图、TeX 和 PDF 在 tex/tilt_reset，使用 XeLaTeX 编译两次。
