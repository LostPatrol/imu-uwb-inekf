"""Reproduce illustrations for the stopping audit from the portable CSVs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tables import E, HOME, np, pd

OUT = HOME.parents[2]/'tex'/'heading_stop_audit'
OUT.mkdir(parents=True,exist_ok=True)
SEA, INK, RUST, BLUE = '#00766e','#17374C','#aa431c','#5d85ae'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#c4d3d8','text.color':INK,'axes.titlecolor':INK,
                     'xtick.color':INK,'ytick.color':INK,'axes.labelcolor':INK})


def cases():
    q = pd.read_csv(E/'examples.csv')
    fig,axes = plt.subplots(2,2,figsize=(9.15,4.55),height_ratios=[1,2.45],sharex='col')
    fig.subplots_adjust(left=.095,right=.978,top=.865,bottom=.216,hspace=.13,wspace=.23)
    names = ['ISAS  /  walk2   起点 0 秒','STAR-loc  /  ell_s3   起点 75 秒']
    for i,f in enumerate(['main_walk_walk2_0','main_star75_ell_s3_75']):
        a = q[q.file==f]
        cut = a.cut.iloc[0]
        head,body = axes[:,i]
        head.set_title(names[i],fontsize=11,pad=11,fontweight='bold')
        head.plot(a.t,a.weight,color=INK,lw=1.5)
        head.set(ylim=(-.09,1.09),yticks=[0,1])
        body.plot(a.t,a.fixed,color=RUST,lw=1.75)
        body.plot(a.t,a.online,color=SEA,lw=1.5,ls='--')
        body.plot(a.t,a.best,color=BLUE,lw=1,ls=':')
        body.set(ylim=(0,[58,187][i]),xlim=(4.8,30),xticks=[5,10,15,20,25,30],
                 yticks=[[0,15,30,45],[0,45,90,135,180]][i])
        body.axhspan(0,15,color=SEA,alpha=.09)
        body.axhline(15,color=SEA,alpha=.48,lw=.75)
        head.text(cut+.40,.46,f'{cut:.2f} 秒',ha='left',va='center',fontsize=9,
                  bbox=dict(facecolor='white',alpha=.86,edgecolor='none',pad=1))
        for ax in (head,body):
            ax.axvline(cut,color=INK,ls=':',lw=1)
            ax.tick_params(length=0,pad=4)
            ax.grid(axis='y',lw=.5,alpha=.32)
    axes[0,0].set_ylabel('入选路权重')
    axes[1,0].set_ylabel('航向绝对误差（度）')
    fig.text(.52,.117,'启动后时间（秒）',ha='center',fontsize=10)
    fig.legend([Line2D([],[],color=c,lw=1.8,ls=l) for c,l in [(RUST,'-'),(SEA,'--'),(BLUE,':')]],
               ['入选分支','四路持续软输出','各时刻最小误差（真值诊断）'],loc='lower center',
               frameon=False,ncol=3,fontsize=10)
    fig.savefig(OUT/'cases.png',dpi=220)
    plt.close(fig)


def decomposition():
    c = pd.read_csv(E/'counts.csv').query("bank=='current' and panel=='main' and subset=='all'").set_index('rule')
    seq = ['Commit5','ESS','SD','P95','P99','Commit20']
    labels = ['固定 5 秒','有效分支数 < 2','合成标准差 < 0.262','持续 95%','持续 99%','固定 20 秒']
    z = c.loc[seq]
    fig,ax = plt.subplots(figsize=(9.2,3.08))
    fig.subplots_adjust(left=.21,right=.965,top=.95,bottom=.215)
    offset = np.zeros(len(z))
    for values,color,title in [(z.stop-z.yaw_bad,SEA,'入选路达标'),(z.yaw_other,RUST,'另有达标分支'),
                               (z.yaw_none,'#c99456','四路均未达标'),(z.windows-z.stop,'#dce6ec','未触发')]:
        ax.barh(np.arange(len(z)),values,left=offset,height=.68,color=color,label=title)
        for i,v in enumerate(values):
            if v:
                ax.text(offset[i]+v/2,i,str(int(v)),va='center',ha='center',
                        color=INK if color in ('#dce6ec','#c99456') else 'white',fontsize=9,fontweight='bold')
        offset += values.values
    assert (offset==143).all()
    ax.set(yticks=np.arange(len(z)),yticklabels=labels,xticks=[],xlim=(0,143),ylim=(5.6,-.6))
    ax.tick_params(length=0,pad=6)
    ax.spines['bottom'].set_visible(False)
    fig.legend(loc='lower center',ncol=4,frameon=False,fontsize=10)
    fig.savefig(OUT/'decisions.png',dpi=220)
    plt.close(fig)


if __name__=='__main__':
    decomposition()
    cases()
