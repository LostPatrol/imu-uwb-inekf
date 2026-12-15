"""Rebuild all report plots from public summaries."""
from dataflow import OUT, np, pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

DEST = OUT.parents[3]/'tex/link_time'
navy,teal,red,blue,grey = '#153549','#007769','#b1451c','#30649b','#657887'
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':10.5,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.labelcolor':navy,'axes.titlecolor':navy,
                     'text.color':navy,'xtick.color':grey,'ytick.color':grey,
                     'axes.edgecolor':'#a8bdc5','axes.titleweight':'bold'})
order = ['UTIL','STAR','UTIAS','Myhal','AAU']


def done(fig,name):
    for a in fig.axes:
        a.grid(axis='y',color='#e2ebed',linewidth=.8)
        a.set_axisbelow(True)
    fig.tight_layout(pad=.5,w_pad=1.)
    fig.savefig(DEST/(name+'.png'),dpi=210,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)


def geometry():
    d = pd.read_csv(OUT/'geometry.csv').query('arm=="GG"')
    fig,axes = plt.subplots(1,2,figsize=(9.6,3.15))
    for ax,col,title in zip(axes,['plainRetain','plainFraction'],['消去锚点常值后保留的比例','保留量中由不同锚对额外贡献的比例']):
        for color,source in zip([teal,blue,red],['TDoA2','TDoA3','Myhal']):
            part = d[d.protocol==source]
            ax.plot(part.H,100*part[col],color=color,marker='o',ms=6,lw=2,label=source)
        ax.set_xticks([1,2,4])
        ax.set_xlabel('历史窗口长度  (s)')
        ax.set_ylabel('水平灵敏度平方和占比  (%)')
        ax.set_title(title,loc='left')
        ax.set_yscale('log')
    axes[1].legend(loc='center right',frameon=False)
    done(fig,'geometry')


def controls():
    d = pd.read_csv(OUT/'paired.csv').query('start==5 and method=="R" and ref=="B"')
    fig,axes = plt.subplots(1,2,figsize=(9.6,3.4))
    x = np.arange(len(order))
    for ax,col,scale,title in zip(axes,['rms_xy','bad'],[1000,100],['水平 RMSE 变化  (mm)','共同超差占比变化  (百分点)']):
        ax.axhline(0,color=navy,lw=.9)
        for off,arm,color in [(-.11,'GG',teal),(.11,'EE',blue)]:
            q = d[(d.arm==arm)&(d.metric==col)].set_index('stratum').loc[order]
            ax.errorbar(x+off,q.delta*scale,yerr=np.array([q.delta-q.low,q.high-q.delta])*scale,
                        fmt='o',color=color,capsize=3,ms=6,label='InEKF' if arm=='GG' else 'ESKF')
        ax.set_xticks(x,order)
        ax.set_title(title,loc='left')
    axes[1].legend(loc='upper right',frameon=False)
    done(fig,'paired')


def detection():
    d = pd.read_csv(OUT/'detection.csv')
    d = d[(d.signal=='R')&(d.arm=='GG')].set_index('stratum').loc[order]
    fig,axes = plt.subplots(1,2,figsize=(9.6,3.1))
    x = np.arange(len(order))
    a,b = axes
    a.bar(x-.18,100*d.trueAlerts/d.alerts,.35,label='精确率',color=navy)
    a.bar(x+.18,100*d.trueAlerts/d.positive,.35,label='召回率',color=grey)
    a.set_title('报警能否识别共同超差',loc='left')
    a.legend(frameon=False,ncol=2,loc='upper center')
    a.set_ylim(0,75)
    b.bar(x-.18,100*d.correctDirection/d.alerts,.35,label='方向正确',color=blue)
    b.bar(x+.18,100*d.allImprove/d.alerts,.35,label='实际四路受益',color=teal)
    b.set_title('报警后施加共同平移',loc='left')
    b.set_ylim(0,131)
    b.legend(frameon=False,loc='upper center',ncol=2)
    b.set_yticks([0,25,50,75,100])
    for ax in axes:
        ax.set_xticks(x,order)
        ax.set_ylabel('比例  (%)')
    done(fig,'alarm')


def fail():
    d = pd.read_csv(OUT/'breakdown.csv').query('arm=="GG"')
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.15))
    for m,co in [('B',navy),('R',red)]:
        y = d[d.method==m]
        a.plot(y.t,y.h50,label=m,color=co,lw=2,ls='-' if m=='B' else '--')
    a.axhline(.2,ls=':',color=grey)
    a.set_yscale('log')
    a.set_ylabel('每秒共同偏移中位数  (m)')
    a.set_title('快速转动后两套结果同时发散',loc='left')
    a.legend(frameon=False)
    b.plot(y.t,y.rmsJac,color=teal,lw=2)
    b.set_yscale('log')
    b.set_ylabel('测距差水平雅可比行范数的均方根')
    b.set_title('位置越远，距离差方向越接近',loc='left')
    for ax in (a,b):
        ax.set_xlabel('录制时间  (s)')
        ax.axvspan(40,48,alpha=.08,color=red)
    done(fig,'breakdown')


if __name__=='__main__':
    geometry()
    controls()
    detection()
    fail()
