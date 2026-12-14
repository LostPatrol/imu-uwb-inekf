"""Regenerate report graphics from the portable evidence alone."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"evidence"
TEX = ROOT.parents[2]/"tex/heading_calibration"
TEX.mkdir(exist_ok=True,parents=True)
INK,BLUE,GREEN,RUST,GRAY = "#163349","#356DA7","#007567","#B14728","#718698"
plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10,"text.color":INK,
                     "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.spines.bottom":False,"axes.unicode_minus":False})


def panel(ax,title,axis="y"):
    ax.set_axisbelow(True)
    ax.set_title(title,loc="left",fontweight="bold",fontsize=11,pad=10,color=INK)
    ax.tick_params(length=0,pad=5)
    ax.grid(axis=axis,color="#DCE6EC",linewidth=.75)


def finish(fig,name):
    fig.savefig(TEX/(name+".png"),dpi=220,bbox_inches="tight",pad_inches=.09)
    plt.close(fig)


def diagnosis():
    fig,(a,b) = plt.subplots(1,2,figsize=(10,2.9))
    fig.subplots_adjust(wspace=.24)
    panel(a,"自然重启的 Brier 分数 · 越低越好")
    frame = pd.read_csv(OUT/"base_rate.csv").query("fault==0")
    for key,color,tag in [("old",GRAY,"旧窄路权重"),("score",BLUE,"故障增强训练"),
                          ("adjusted",GREEN,"自然频率校准")]:
        df = frame[frame.method==key]
        a.plot(df["at"],df.brier,"o-",label=tag,color=color,markersize=4,lw=2)
    a.set_xticks([2,5,10,15,20,25,29.95],["2","5","10","15","20","25","30"])
    a.set_xlabel("重启后时间（秒）")
    a.set_ylim(0,.2)
    a.legend(frameon=False,ncol=3,bbox_to_anchor=(.45,-.24),loc="upper center",
             fontsize=8.5,handlelength=1.5,columnspacing=.9)
    panel(b,"第 10 秒的在线告警 · 311 次同刻核验")
    d = pd.read_csv(OUT/"operating.csv").query("test=='natural' and at==10 and group=='all'")
    x = np.arange(2)
    for i,(key,col,tag) in enumerate([("old",GRAY,"上一版"),("confidence",BLUE,"风险判据"),("pooled",GREEN,"实际偏向全圆")]):
        row = d[(d.method==key)&((d.method!="confidence")|(d.cut>.6))].iloc[0]
        bars = b.bar(x+.24*(i-1),[row.detected,row.rejected],.21,color=col,label=tag)
        b.bar_label(bars,padding=3,color=col,fontweight="bold")
    b.set_ylim(0,36)
    b.set_xticks(x,["识别坏提示 / 30","误拒好提示 / 281"])
    b.legend(frameon=False,ncol=3,bbox_to_anchor=(.5,-.24),loc="upper center",
             fontsize=8.5,handlelength=1.2,columnspacing=.9)
    finish(fig,"diagnosis")


def chains():
    fig,(a,b) = plt.subplots(1,2,figsize=(10,3.05),gridspec_kw={"width_ratios":[1.,1.25]})
    fig.subplots_adjust(wspace=.32)
    panel(a,"相对上一版的联合达标率变化","x")
    df = pd.read_csv(OUT/"effects.csv")
    cases = [("single","TWR","medium","五组 ±30°"),("single","UTIL","medium","UTIL ±30°"),
             ("later","TWR","natural","五组后续"),("later","UTIL","natural","UTIL 后续"),
             ("rapid","UTIL","natural","UTIL 频繁重启")]
    a.axvline(0,color=GRAY,lw=1.)
    for i,(src,g,test,label) in enumerate(cases):
        row = df[(df.source==src)&(df.group==g)&(df.test==test)].iloc[0]
        col = GREEN if row.lo>0 else BLUE if row.gain>=0 else RUST
        a.plot([100*row.lo,100*row.hi],[i,i],lw=2,color=col)
        a.scatter(100*row.gain,i,zorder=5,color=col,s=40)
    a.set_yticks(range(len(cases)),[case[3] for case in cases])
    a.set_ylim(4.5,-.5)
    a.set_xlim(-1.6,2.45)
    a.set_xlabel("百分点，横线为配对 95% 区间")
    panel(b,"UTIL 每 10 秒重启 · 联合达标率（%）")
    f = pd.read_csv(OUT/"rapid_summary.csv")
    for mode,color,label in [("Old",GRAY,"上一版"),("Pooled",GREEN,"本轮方案")]:
        s = f[(f.method==mode)&(f.fault==0)]
        b.plot(s.depth,100*s.joint,"o-",color=color,lw=1.9,label=label,ms=4)
    b.set_xticks(range(1,12))
    b.set_xlabel("同一次飞行内的交接序号")
    b.set_ylim(60,91)
    b.legend(frameon=False,loc="lower right",ncol=2,fontsize=9)
    finish(fig,"chains")


def field():
    f = pd.read_csv(OUT/"supported_field.csv").query("method=='Pooled'")
    fig,(a,b) = plt.subplots(1,2,figsize=(10,2.85),gridspec_kw={"width_ratios":[1.2,1.]})
    fig.subplots_adjust(wspace=.24)
    panel(a,"可评分的重启窗口 · 时间达标率（%）")
    x = np.arange(2)
    g = f.set_index("site").loc[["transition_3","indoor_3"]]
    for i,(col,label,c) in enumerate([("yaw_ok","航向 ≤15°",BLUE),("xy_ok","水平 ≤20 cm",RUST),
                                      ("joint","联合达标",GREEN)]):
        bars = a.bar(x+.25*(i-1),100*g[col],.22,color=c,label=label)
        a.bar_label(bars,fmt="%.1f",padding=2,color=c,fontsize=9)
    a.set_ylim(0,116)
    a.set_xticks(x,["过渡飞行 · 17 窗","室内后段 · 24 窗"])
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.18),frameon=False,ncol=3,fontsize=9)
    panel(b,"单帧三锚的水平误差尺度分布")
    df = pd.read_csv(OUT/"radio_geometry.csv")
    for site,col,title in [("transition_3",RUST,"过渡飞行"),("indoor_3",BLUE,"室内后段")]:
        h = np.sort(df[df.site==site].horizontal)
        b.step(h,np.arange(1,len(h)+1)/len(h),color=col,lw=2,label=title,where="post")
    b.set_xscale("log")
    b.set_xlim(.1,5)
    b.set_xticks([.1,.2,.5,1,2,5],["0.1","0.2","0.5","1","2","5"])
    b.set_xticks([],minor=True)
    b.tick_params(which="minor",length=0)
    b.set_ylim(0,1.04)
    b.set_yticks([0,.25,.5,.75,1],["0%","25%","50%","75%","100%"])
    b.set_xlabel("由测距方向矩阵估算的水平标准差（米）")
    b.axvline(.2,color=GRAY,ls=":",lw=1.2)
    b.legend(frameon=False,loc="lower right",fontsize=9)
    finish(fig,"field")


if __name__=="__main__":
    diagnosis()
    chains()
    field()
