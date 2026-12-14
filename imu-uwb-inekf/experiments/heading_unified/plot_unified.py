"""Recreate the three figures using the portable evidence tables only."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
OUT = HERE/"evidence"
TEX = HERE.parents[2]/"tex/heading_unified"
TEX.mkdir(parents=True,exist_ok=True)
INK,GRAY,BLUE,GREEN,RUST = "#14314A","#708496","#326DB0","#00786B","#B04929"
plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10,"text.color":INK,
                    "xtick.color":INK,"ytick.color":INK,"axes.labelcolor":INK,
                    "axes.spines.top":False,"axes.spines.right":False,
                    "axes.spines.left":False,"axes.spines.bottom":False,
                    "axes.unicode_minus":False})


def panel(ax,title,axis="y"):
    ax.tick_params(length=0,pad=4)
    ax.grid(axis=axis,color="#DCE6EC",linewidth=.7)
    ax.set_axisbelow(True)
    ax.set_title(title,loc="left",fontweight="bold",fontsize=11,pad=12,color=INK)


def save(fig,name):
    fig.savefig(TEX/(name+".png"),dpi=220,bbox_inches="tight",pad_inches=.1)
    plt.close(fig)


def main():
    df = pd.read_csv(OUT/"restart_summary.csv").query("condition=='all'")
    frame = df.pivot(index="group",columns="method",values="joint")*100.
    intervals = pd.read_csv(OUT/"effects.csv").query("case=='restart' and method=='Unified' and reference=='OldMix'").set_index("group")
    fig,(a,b) = plt.subplots(1,2,figsize=(10,2.9),gridspec_kw={"width_ratios":[1.4,1]})
    fig.subplots_adjust(wspace=.33,bottom=.22)
    panel(a,"重启后联合达标率（%）")
    panel(b,"相对上一版的变化（百分点）","x")
    sets = ["TWR","UTIL","Myhal"]
    labels = ["原五组","UTIL","Myhal"]
    x = np.arange(3)
    for offset,(method,name,color) in enumerate([("OldMix","上一版",GRAY),("AdaptiveQ","仅运动自适应",BLUE),("Unified","统一方案",GREEN)]):
        val = frame.loc[sets,method].to_numpy()
        bars = a.bar(x+(offset-1)*.25,val,width=.222,color=color,label=name)
        a.bar_label(bars,fmt="%.1f",color=color,padding=2,fontsize=9)
    a.set_xticks(x,labels)
    a.set_ylim(0,100)
    a.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,-.36),ncol=3,fontsize=9,
             columnspacing=1.0,handlelength=1.2)
    b.axvline(0,color=GRAY,lw=1.)
    for i,g in enumerate(sets):
        row = intervals.loc[g]
        mid,lo,hi = 100*np.array([row.delta,row.lo,row.hi])
        b.plot([lo,hi],[i,i],color=GREEN,lw=2.4)
        b.scatter([mid],[i],color=GREEN,s=46,zorder=4)
        b.text(mid,i-.18,f"+{mid:.2f}",ha="center",color=GREEN,fontweight="bold")
    b.set_yticks(x,["五组 · 52 条","UTIL · 79 条","Myhal · 5 场"])
    b.set_xlim(-.3,11)
    b.set_ylim(2.48,-.55)
    b.set_xticks(np.arange(0,11,2))
    b.set_xlabel("按录制或场次配对重采样的 95% 区间",labelpad=8,fontsize=9)
    save(fig,"comparison")


def motion():
    data = pd.read_csv(OUT/"traces.csv")
    fig,axes = plt.subplots(2,2,figsize=(10,3.65),sharex=True,sharey="row",
                          gridspec_kw={"height_ratios":[1,2.5]})
    fig.subplots_adjust(wspace=.13,hspace=.17)
    titles = ["先静止后运动 · L1S2 / Antman / 0 s","运动中启动 · L2S1 / Emuman / 30 s"]
    for i,(_,g) in enumerate(data.groupby("file",sort=False)):
        a,b = axes[:,i]
        panel(a,titles[i])
        a.set_ylim(.1,1.15)
        a.set_yticks([.2,1],["0.2","1"])
        a.fill_between(g.t,.2,g.scale,color=BLUE,alpha=.17)
        a.plot(g.t,g.scale,color=BLUE,lw=1.4)
        b.set_yscale("log")
        b.set_ylim(.006,2000)
        b.set_yticks([.01,.1,1,10,100,1000],["0.01","0.1","1","10","100","1,000"])
        b.yaxis.set_minor_locator(NullLocator())
        b.tick_params(length=0)
        b.grid(axis="y",color="#DCE6EC",linewidth=.7)
        b.axhline(.20,color=GRAY,linestyle=":",lw=1.2)
        for col,color,label in [("Frozen",GRAY,"上一版"),("AdaptiveQ",RUST,"动态传播与倾角对齐"),
                                ("Unified",GREEN,"再调整初始倾角方差")]:
            b.plot(g.t,g[col],color=color,label=label,lw=1.1)
        b.set_xlim(0,30)
        b.set_xlabel("时间（秒）")
    axes[0,0].set_ylabel("噪声倍数")
    axes[1,0].set_ylabel("水平误差（米）")
    axes[1,0].legend(frameon=False,loc="lower center",bbox_to_anchor=(1.05,-.59),ncol=3,fontsize=9)
    save(fig,"motion")


def reliability():
    df = pd.read_csv(OUT/"endpoint_detection.csv").query("fault==0 and signal=='score'")
    stress = pd.read_csv(OUT/"fault_summary.csv").query("method=='Unified'")
    fig,(a,b) = plt.subplots(1,2,figsize=(10,2.9))
    fig.subplots_adjust(wspace=.19,bottom=.22)
    panel(a,"同刻航向偏差超过 15° 的辨识 AUC")
    panel(b,"提示注入偏差后的联合达标率（%）")
    offsets = sorted(stress.fault.unique())
    for group,name,color in [("TWR","原五组",BLUE),("UTIL","UTIL",RUST),("Myhal","Myhal",GREEN)]:
        g = df[df.group==group]
        a.plot(g["at"],g.auc,"o-",color=color,label=name,markersize=4,lw=1.8)
        v = stress[stress.group==group].sort_values("fault")
        b.plot(range(len(offsets)),v.joint*100,"o-",color=color,markersize=4,lw=1.8)
    a.set_xticks([2,5,10,20,29.95],["2","5","10","20","30"])
    a.set_ylim(.38,1.02)
    a.set_yticks([.4,.6,.8,1])
    a.set_xlabel("重启后时间（秒）")
    b.set_xticks(range(len(offsets)),[f"{v:+d}°" if v else "0°" for v in offsets])
    b.set_ylim(55,86)
    b.set_yticks([60,70,80])
    b.set_xlabel("外加偏角（各档等距显示）")
    a.legend(loc="lower center",bbox_to_anchor=(1.08,-.57),frameon=False,ncol=3,fontsize=9)
    save(fig,"reliability")


if __name__=="__main__":
    main()
    motion()
    reliability()
