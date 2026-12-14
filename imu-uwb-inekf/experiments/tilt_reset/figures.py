"""Diagnostic figures from saved scores. Units of replication are sessions or flights."""
from study import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out = ROOT/'tex/tilt_reset'
navy,teal,rust,gold = '#17374C','#007973','#AD451D','#A47523'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
    'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,
    'axes.edgecolor':'#91A8B2','axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.titlesize':11,'axes.titlepad':10,'axes.axisbelow':True})

def finish(fig,name):
    fig.savefig(out/(name+'.png'),dpi=210,bbox_inches='tight')
    plt.close(fig)

def effects():
    s = tab('summary').query("mode=='circle' and domain=='Myhal' and set=='main'").set_index('method')
    s = s.loc[['Old','Fresh','Wide','History','Tilt3','Gaussian']]
    labels = ['原加速度均值','短窗 VQF','短窗 VQF 宽先验','连续 VQF','3 s 位置积分倾角','短窗 VQF 高斯']
    fig,(ax,bx) = plt.subplots(1,2,figsize=(9.4,3.35),layout='constrained',gridspec_kw={'width_ratios':[1.3,1]})
    n = np.arange(len(s))
    for i,(_,o) in enumerate(s.iterrows()):
        ax.plot([o.capEE*100,o.capGG*100],[i,i],color='#9FB5BD',lw=2.5)
        for value,col,label,m in [(o.capEE,navy,'E','o'),(o.capGG,teal,'G','D')]:
            ax.scatter(value*100,i,c=col,marker=m,s=35,label=label if i==0 else None,zorder=3)
        bx.errorbar(o.net*100,i,xerr=[[100*(o.net-o.netLo)],[100*(o.netHi-o.net)]],
                    color=teal if o.net>0 else rust,fmt='o',capsize=3,lw=1.6)
        bx.text(o.netHi*100+.85,i,f'{o.net*100:+.2f}',va='center',fontsize=9)
    ax.legend(ncol=2,frameon=False,loc='lower right',borderpad=0)
    ax.set_yticks(n,labels)
    bx.set_yticks([])
    bx.axvline(0,color=navy,lw=.9,ls='--')
    ax.set_title('A   全圆联合恢复覆盖（%）')
    bx.set_title('B   G 减 E（百分点）')
    for k in [ax,bx]:
        k.grid(axis='x',alpha=.25)
        k.set_ylim(len(s)-.45,-.5)
    ax.set_xlim(62,100)
    bx.set_xlim(-6,22)
    finish(fig,'effects')

def scatter():
    x = tab('records').query("mode=='circle' and method=='Fresh'")
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.55),layout='constrained')
    for (domain,label,c1,c2),ax in zip([('Myhal','Myhal 手持',teal,navy),('UTIL','UTIL 手飞',rust,gold)],(a,b)):
        z = x[x.domain==domain]
        ax.axhline(0,color='#6E8793',ls='--',lw=1)
        for phase,cc,m,lab in [('main',c1,'o','主组'),('extra',c2,'^','延伸组')]:
            q = z[z.set==phase]
            ax.scatter(q.tilt,100*q.net,c=cc,marker=m,s=39,alpha=.85,edgecolors='white',linewidths=.5,label=f'{lab} {len(q)} 窗')
        ax.set_title(label)
        ax.set_ylim(-56,58)
        ax.set_xlabel('参考倾角初差（°）')
        ax.grid(alpha=.2)
        ax.legend(frameon=False,loc='upper left',fontsize=9)
    a.set_xlim(-2,80)
    b.set_xlim(-.3,max(10,1.15*x[x.domain=='UTIL'].tilt.max()))
    a.set_ylabel('全圆覆盖净差（百分点）')
    finish(fig,'windows')

def timeplot():
    q = tab('pathway').query('startTilt>30').groupby(['arm','t']).mean(numeric_only=True)
    fig,axes = plt.subplots(1,3,figsize=(9.6,3.25),layout='constrained')
    for ax,col,label,scale in zip(axes,['tilt','goodP','unused'],['A   倾角误差（°）','B   水平位置达标率（%）','C   区间未利用的包（%）'],[1,100,100]):
        for arm,color,m,desc in [('EE',navy,'o','E'),('EG',gold,'^','只换重置'),('GG',teal,'D','G')]:
            z = q.loc[arm]
            ax.plot(z.index,z[col]*scale,marker=m,ms=4.5,lw=1.75,c=color,label=desc)
        ax.set_xscale('log')
        ax.set_xticks([.1,.5,1,2,5],['0.1','0.5','1','2','5'])
        ax.minorticks_off()
        ax.axvline(.5,ls='--',lw=1,c='#799CA5')
        ax.set_xlabel('回放时间（s）')
        ax.grid(axis='y',alpha=.25)
        ax.set_title(label)
    axes[0].legend(frameon=False,fontsize=8.5,loc='lower left')
    finish(fig,'pathway')

if __name__=='__main__':
    effects()
    scatter()
    timeplot()
