"""All plots come from portable evidence tables."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from inputs import OUT, HERE, np, pd

DEST = HERE.parents[2]/'tex/motion_transfer'
DEST.mkdir(exist_ok=True,parents=True)
ink,green,red,blue,grey = '#153549','#007769','#b1451c','#30649b','#58707d'
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':10,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.labelcolor':ink,'axes.titlecolor':ink,
                     'text.color':ink,'xtick.color':grey,'ytick.color':grey,
                     'axes.edgecolor':'#a8bdc5','axes.titleweight':'bold'})


def finish(fig,file):
    for ax in fig.axes:
        ax.grid(axis='y',alpha=.20)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=.8,w_pad=1.3)
    fig.savefig(DEST/(file+'.png'),dpi=210,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)


def tail():
    p = pd.read_csv(OUT/'packets.csv')
    p = p[p.t.between(133.75,147.26)]
    fig,axs = plt.subplots(2,1,figsize=(9,4.7),height_ratios=[.85,2])
    a,b = axs
    t = p.t.unique()
    a.vlines(t,0,.68,color=green,lw=1.3)
    a.axvspan(t[-1],159.758,color='#f9e6db')
    a.text(140.5,.83,'同一锚点连续 48 笔',ha='center',color=green)
    a.text(153.5,.4,'无有效包 12.50 秒',ha='center',color=red)
    a.set(yticks=[],ylim=(0,1.12),xlim=(133,160),xlabel='相对 IMU 开始的时间（秒）')
    a.spines['left'].set_visible(False)
    for arm,c in [('EE',blue),('GG',red),('GN',green),('EN',grey)]:
        z = p[p.arm==arm]
        b.plot(z.t.unique(),z.groupby('t').delta.median()*100,
               label=arm,marker='.' if arm in ['GG','EE'] else None,
               color=c,lw=1.3,ls='--' if arm=='EN' else '-')
    b.set(yscale='symlog',ylabel='条件信息变化（%）',xlabel='同一段的逐包放大（秒）',
          xlim=(133.55,147.5),yticks=[-10,-1,0,1,10,100],yticklabels=['−10','−1','0','1','10','100'])
    b.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.),frameon=False)
    finish(fig,'tail')


def pair():
    m = pd.read_csv(OUT/'motion.csv')
    s = pd.read_csv(OUT/'series.csv.gz')
    fig,axs = plt.subplots(1,3,figsize=(9.4,3.0))
    for name,c,lab in [('loop-2d_s3',blue,'普通'),('loop-2d-fast_s3',red,'快速')]:
        d = m[(m.name==name)&(m.t<=11)]
        axs[0].plot(d.t,d.dist,color=c,lw=2,label=lab)
        axs[1].plot(d.dist,d.rad_info.clip(lower=.01),color=c,lw=2)
        v = s[(s.name==name)&(s.t<=11)&(s.t>=3)&(s.arm=='GG')]
        axs[2].plot(v.t,v.yaw,color=c,lw=1.5)
    axs[0].legend(loc='upper left',frameon=False)
    axs[0].set(xlabel='时间（秒）',title='水平累计路程（米）')
    axs[1].set(xlabel='累计路程（米）',yscale='log',xlim=(0,3.8),title=r'参考轨迹局部信息（$\mathrm{rad}^{-2}$）')
    axs[2].set(xlabel='时间（秒）',title='GG 航向绝对误差（度）')
    axs[2].axhline(15,color=grey,ls='--',lw=1)
    finish(fig,'pair')


def startup():
    s = pd.read_csv(OUT/'scores.csv')
    a = pd.read_csv(OUT/'audit.csv')
    fig,axs = plt.subplots(1,2,figsize=(9.4,3.0))
    order = ['EE','GG','EN','GN','EP','GP']
    x = np.arange(6)
    for j,(src,c) in enumerate([('UTIL',blue),('STAR',green)]):
        v = s[(s.source==src)&(s['mode']=='bank')].set_index('arm').loc[order]
        axs[1].bar(x+.34*(j-.5),v.J*100,width=.33,label=src,color=c)
    axs[1].set(xticks=x,xticklabels=order,ylim=(0,100),title='联合达标时间占比（%）')
    axs[1].legend(loc='upper right',ncol=2,frameon=False)
    for j,arm in enumerate(order):
        vals = np.sort(a[a.arm==arm].peak)
        lo,mid,hi = np.percentile(vals,[5,50,95])
        axs[0].plot([j,j],[lo,hi],lw=5,color=red if j<2 else green,alpha=.6)
        axs[0].scatter(j,mid,color=ink,zorder=3)
    axs[0].axhline(1,ls='--',lw=1,color=grey)
    axs[0].set(xticks=x,xticklabels=order,title='分支峰值信息比（中位数与 5%–95%）',ylim=(.85,2.85))
    finish(fig,'startup')


if __name__=='__main__':
    tail()
    pair()
    startup()
