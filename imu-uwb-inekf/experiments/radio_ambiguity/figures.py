"""Rebuild paper figures from aggregate and per-recording evidence only."""
from analyze import np,pd,OUT
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

DEST = OUT.parents[3]/'tex/radio_ambiguity'
DEST.mkdir(exist_ok=True,parents=True)
navy,teal,red,blue,grey = '#153549','#007769','#b1451c','#30649b','#627581'
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':10,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.labelcolor':navy,'axes.titlecolor':navy,
                     'text.color':navy,'xtick.color':grey,'ytick.color':grey,
                     'axes.edgecolor':'#a8bdc5','axes.titleweight':'bold'})
ORDER = ['UTIL','STAR','UTIAS','Myhal']


def finish(fig,name):
    for a in fig.axes:
        a.grid(axis='y',alpha=.22)
        a.set_axisbelow(True)
    fig.tight_layout(pad=.7,w_pad=1.35)
    fig.savefig(DEST/(name+'.png'),dpi=205,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)


def bank():
    d = pd.read_csv(OUT/'density_summary.csv').query("arm=='GG'").set_index(['count','source'])
    fig,axes = plt.subplots(1,2,figsize=(9.4,3.25))
    x = np.arange(4)
    for j,(col,title) in enumerate([('absent','所有候选水平误差均超过 20 cm'),('failure','实际发布水平误差超过 20 cm')]):
        for k,c,label in [(4,blue,'4 路'),(8,'#6bb2ae','8 路'),(16,teal,'16 路')]:
            y = d.loc[k].loc[ORDER,col+'_rate']*100
            axes[j].bar(x+([4,8,16].index(k)-1)*.24,y,width=.23,color=c,label=label)
        axes[j].set(xticks=x,xticklabels=ORDER,ylim=(0,21),title=title,ylabel='检查点占比（%）')
        axes[j].legend(ncol=3,loc='upper center',frameon=False,fontsize=9)
    finish(fig,'bank')


def ranks():
    d = pd.read_csv(OUT/'rank.csv').query("arm=='GG' and direction=='forward' and signal=='risk20'")
    fig,axes = plt.subplots(1,3,figsize=(9.2,3.35),sharey=True)
    for a,model,label in zip(axes,['raw','offset','slope'],['名义测量','消去链路常偏','消去常偏和线性漂移']):
        z = d[d.model==model].pivot(index='source',columns='H',values='mean').loc[ORDER]
        a.imshow(z,cmap='RdBu',vmin=-.5,vmax=.5,aspect='auto')
        a.set(title=label,xticks=[0,1,2],xticklabels=['1 s','2 s','4 s'],yticks=np.arange(4),yticklabels=ORDER)
        for (i,j),value in np.ndenumerate(z.to_numpy()):
            a.text(j,i,f'{value:+.2f}',ha='center',va='center',color='white' if abs(value)>.28 else navy)
        a.tick_params(length=0)
    fig.tight_layout(pad=.8,w_pad=1.5)
    fig.savefig(DEST/'rank.png',dpi=205,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)


def tail():
    d = pd.read_csv(OUT/'tail_paired.csv').query("metric=='xy' and ref=='base'")
    fig,axes = plt.subplots(1,2,figsize=(9.4,3.65),sharey=True)
    for a,arm,title in zip(axes,['GG','EE'],['InEKF（GG）','ESKF（EE）']):
        x = d[d.arm==arm].copy()
        x['phase'] = np.where(x.start==30,'AAU 后段',x.source)
        x = x.set_index('phase').loc[ORDER+['AAU','AAU 后段']]
        a.axvline(0.,linestyle='--',color=grey,lw=1)
        for j,row in enumerate(x.itertuples()):
            c = teal if row.high<0. else red
            a.plot([100*row.low,100*row.high],[-j,-j],lw=2.3,color=c)
            a.scatter(100*row.delta,-j,color=c,s=28,zorder=3)
        a.set(yticks=-np.arange(len(x)),yticklabels=x.index,title=title,xlabel='Cauchy 减原方法（厘米）')
    axes[1].tick_params(labelleft=True)
    lim = [min(a.get_xlim()[0] for a in axes),max(a.get_xlim()[1] for a in axes)]
    for a in axes:
        a.set_xlim(lim)
    finish(fig,'robust')


if __name__=='__main__':
    bank()
    ranks()
    tail()
