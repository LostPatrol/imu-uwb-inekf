"""Rebuild the Chinese figures from the archived summaries."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from tables import OUT,pd,np

DEST = OUT.parents[3]/'tex/orbit_recovery'
cyan,blue,red,navy,grey = '#007769','#30649b','#b1451c','#153549','#657887'
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':10.5,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.labelcolor':navy,'axes.titlecolor':navy,
                     'text.color':navy,'xtick.color':grey,'ytick.color':grey,
                     'axes.edgecolor':'#a8bdc5','axes.titleweight':'bold'})
DEST.mkdir(exist_ok=True,parents=True)


def done(fig,name):
    for a in fig.axes:
        a.grid(axis='y',color='#e2ebed',linewidth=.8)
        a.set_axisbelow(True)
    fig.tight_layout(pad=.55,w_pad=1.3)
    fig.savefig(DEST/(name+'.png'),dpi=210,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)


def gates(table):
    fig,axes = plt.subplots(1,2,figsize=(9.4,3.05))
    for phase,a,title in zip(['first','later'],axes,['5 至 30 秒  ·  143 条','30 至 60 秒  ·  136 条']):
        d = table[(table.phase==phase)&(table.arm=='GG')&(table.source=='ALL')].set_index('mode')
        x = np.arange(3)
        q = d.loc[['finite','reset','unique']]
        a.bar(x,q.flag,color='#d4dfe4',width=.60,label='全部报警')
        a.bar(x,q.hit,color=cyan,width=.60,label='共同超差')
        for j,(_,r) in enumerate(q.iterrows()):
            a.text(j,r.flag+.028*q.flag.max(),f'{r.hit} / {r.flag}',ha='center',weight='bold')
        a.set_xticks(x,['原四路','加重置对照','再加局部解'])
        a.set_title(title,loc='left',pad=7)
        a.set_ylim(0,1.25*q.flag.max())
        a.set_ylabel('命中 / 报警次数')
        a.legend(frameon=False,loc='upper right')
    done(fig,'gates')


def breadth():
    e = pd.read_csv(OUT/'episodes.csv').query('threshold==0.2 and arm=="GG"')
    fig,(a,b) = plt.subplots(1,2,figsize=(9.5,3.2))
    m = e.groupby('source').detected.agg(['size','sum']).sort_values('size',ascending=False)
    x = np.arange(len(m))
    a.bar(x,m['size'],width=.6,color='#d4dfe4',label='持续至少 1 秒')
    a.bar(x,m['sum'],width=.6,color=cyan,label='段内触发')
    for j,(_,r) in enumerate(m.iterrows()):
        a.text(j,r['size']+1,f"{r['sum']} / {r['size']}",ha='center')
    a.set_xticks(x,m.index)
    a.set_ylim(0,50)
    a.legend(frameon=False)
    a.set_title('共同超差段的检出覆盖',loc='left')
    q = pd.read_csv(OUT/'records.csv').query('mode=="finite" and arm=="GG"')
    for dx,phase,c,label in [(-.18,'first',blue,'主段'),(.18,'later',red,'后段')]:
        g = q[q.phase==phase].copy()
        g['net'] = g.winfix-g.winharm
        g = g.groupby('source').net.sum().reindex(m.index)
        b.bar(x+dx,g,width=.33,color=c,label=label)
    b.axhline(0,lw=.8,c=navy)
    b.set_xticks(x,m.index)
    b.legend(frameon=False)
    b.set_title('发布位置净修复点数（20 Hz）',loc='left')
    done(fig,'breadth')


def trajectories():
    df = pd.read_csv(OUT/'decisions.csv.gz').query('arm=="GG"')
    fig,axes = plt.subplots(1,2,figsize=(9.5,3.15))
    for a,idx,lim,title in zip(axes,[17,34],[(13,24),(37,59)],['1-2 Antman','2-3 Dogman']):
        d = df[df.record==idx]
        old = d[d['mode']=='bank'].set_index('t').first_err
        for key,label,c in [('bank','旧赢家',grey),('local','局部初值',red),('finite','独立初值',cyan)]:
            z = d[d['mode']==key].set_index('t')
            y = z.first_err.where(z.active==1,old)
            a.plot(y.index,y,color=c,label=label,lw=1.55,marker='o',ms=3)
        a.axhline(.2,ls='--',lw=1,color=blue)
        a.set_xlim(*lim)
        a.set_yscale('log')
        a.set_xlabel('启动后时间（秒）')
        a.set_ylabel('水平误差（米，对数轴）')
        a.set_title('Myhal  /  '+title,loc='left')
        if idx==17:
            a.set_ylim(.01,2.)
            a.legend(frameon=False,ncol=3,fontsize=8.6,loc='upper center',columnspacing=.6)
    done(fig,'trajectories')


if __name__=='__main__':
    gates(pd.read_csv(OUT/'results.csv'))
    breadth()
    trajectories()
