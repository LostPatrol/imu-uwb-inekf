"""Draw diagnostic figures from the checked-in paired tables."""
from summarize import E, ROOT, np, pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = ROOT.parents[2]/'tex'/'heading_review'
OUT.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#C4D3D8','text.color':'#17374C',
                     'xtick.color':'#385160','ytick.color':'#17374C'})
sea,ink,rust = '#007973','#17374C','#A3411B'


def effects():
    p = pd.read_csv(E/'paired.csv').query("subset=='main' and metric=='joint'").set_index(['a','b'])
    fig,ax = plt.subplots(figsize=(9,3.26))
    fig.subplots_adjust(left=.265,right=.975,top=.96,bottom=.21)
    keys = [('RangePick','GB4','同选路　对 SFUISE 四路'),('GG0','Single','对单路宽先验'),
            ('GG0','Commit5','对 5 秒固定一路'),('GG0','CellEE26','对简化四路 EE'),
            ('GG0','Hard','对逐时选路'),('GG0','EE0','对匹配四路 EE'),('GG0','Twelve','对十二路')]
    ax.axvline(0,color=ink,lw=1)
    for i,(a,b,label) in enumerate(keys):
        r = 100*p.loc[(a,b),['delta','lo','hi']]
        c = sea if r.lo>0 else (rust if r.hi<0 else ink)
        ax.plot([r.lo,r.hi],[i,i],color=c,lw=2.3)
        ax.plot(r.delta,i,'o',ms=7,color=c)
        ax.text(30.4,i,f'{r.delta:+.2f}',color=c,va='center',ha='left',fontweight='bold')
    ax.set(yticks=np.arange(len(keys)),yticklabels=[x[-1] for x in keys],xlim=(-6,35),ylim=(6.6,-.6),
           xlabel='联合达标占比差（百分点）　　正值有利于四路 GG')
    ax.grid(axis='x',alpha=.23)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)
    fig.savefig(OUT/'effects.png',dpi=230)
    plt.close(fig)


def phase():
    z = pd.read_csv(E/'phase_span.csv')
    fig,axes = plt.subplots(1,2,figsize=(9,3.12))
    fig.subplots_adjust(left=.075,right=.98,bottom=.21,top=.84,wspace=.26)
    table = pd.read_csv(E/'scores.csv').set_index('method')
    for mode,c in [('GG',sea),('EE',rust)]:
        ys = [100*table.loc[mode+str(phase),'joint'] for phase in [0,30,60]]
        axes[0].plot([0,30,60],ys,'o-',lw=2,color=c,label=mode)
        for x,y in zip([0,30,60],ys):
            axes[0].text(x,y+(.72 if mode=='EE' and x!=60 else -.85),f'{y:.1f}',color=c,ha='center',va='center')
        v = np.sort(z[z.method==mode].span.to_numpy()*100)
        axes[1].step(np.r_[0,v],np.arange(len(v),-1,-1),where='post',color=c,lw=2)
    axes[0].set(title='同一批数据，四个起点整体平移',xticks=[0,30,60],xlim=(-6,66),
                xlabel='网格相位（度）',ylabel='J（%）',ylim=(64,77))
    axes[0].legend(frameon=False,ncol=2,loc='lower left',fontsize=10)
    axes[1].set(title='同一窗口，三种相位的最好与最差之差',xlim=(0,90),ylim=(0,150),
                xlabel='差距阈值（百分点）',ylabel='超过阈值的窗口数')
    axes[1].axvline(20,ls=':',color=ink)
    axes[1].text(24,58,'超过 20 个百分点',fontsize=10)
    axes[1].text(24,43,'GG 29 窗  /  EE 36 窗',fontsize=10)
    for ax in axes:
        ax.grid(axis='y',alpha=.2)
        ax.tick_params(length=0)
    fig.savefig(OUT/'phase.png',dpi=230)
    plt.close(fig)


if __name__=='__main__':
    effects()
    phase()
