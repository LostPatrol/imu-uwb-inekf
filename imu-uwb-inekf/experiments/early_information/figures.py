"""Publication figures from saved evidence only."""
from analysis import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

out = HERE.parents[2]/'tex/early_information'
navy,teal,rust,gold = '#17374C','#007973','#AE461C','#C9994E'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
    'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,
    'axes.edgecolor':'#91A8B2','axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.titlesize':11,'axes.titlepad':9,'axes.axisbelow':True})

def finish(fig,name):
    fig.savefig(out/(name+'.png'),dpi=210,bbox_inches='tight')
    plt.close(fig)

def sets():
    fig,axes = plt.subplots(3,1,figsize=(9,4.6),layout='constrained')
    for ax,(prefix,name,title) in zip(axes,[('','U212','近似平移，覆盖相同'),
                                           ('','U433','转角预测反而增大不一致'),
                                           ('restart_','M21E','运动重启，覆盖扩大')]):
        o = tab(prefix+'records').query('name==@name and t==0.5').iloc[0]
        z = tab(prefix+'outcomes').query('name==@name').sort_values('k')
        e,g = z.capE.to_numpy(),z.capG.to_numpy()
        x = np.stack([e,np.roll(e,-int(o.kshift)),g])
        ax.imshow(x,aspect='auto',interpolation='nearest',cmap=ListedColormap(['#E5ECEF',teal]),vmin=0,vmax=1)
        ax.set_xticks(np.arange(0,N,2),[str(i*15)+'°' for i in range(0,N,2)])
        ax.set_xticks(np.arange(.5,N-.5),minor=True)
        ax.set_yticks([0,1,2],['E','预报移位的 E','G'])
        ax.set_yticks([.5,1.5],minor=True)
        ax.set_axisbelow(False)
        ax.grid(which='minor',color='white',lw=1.2)
        ax.tick_params(which='both',length=0)
        ax.set_title(f'{name}    {title}       D = {np.degrees(o.D):+.1f}°        E  {e.sum()}/24     G  {g.sum()}/24')
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1].set_xlabel('相对传感器基角的初值偏移，绿色为达标，灰色为失败')
    finish(fig,'maps')

def decomp():
    z = tab('arc_summary').set_index(['domain','offset'])
    fig,(l,r) = plt.subplots(1,2,figsize=(9,3.1),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]})
    ids = [('Test',0),('Test',41.2),('Myhal',0),('Myhal',20.6),('Myhal',41.2)]
    q = z.loc[ids]
    y = np.arange(len(q))
    left = np.zeros(len(q))
    for k,label,col in [('aligned','移位可消除',teal),('abswidth','净覆盖差绝对值',rust),('excess','余项',gold)]:
        a = 100*q[k].to_numpy()
        l.barh(y,a,left=left,height=.6,label=label,color=col)
        left += a
    l.set_yticks(y,['UTIL 首窗','UTIL 41.2 s','Myhal 首窗','Myhal 20.6 s','Myhal 41.2 s'])
    l.invert_yaxis()
    l.legend(ncol=3,fontsize=8,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.12))
    l.set_title('A   事后分解成功集合不一致率（%）')
    l.grid(axis='x',alpha=.25)
    robust = tab('robust').query('screen==False').set_index(['domain','offset']).loc[ids]
    for i,(_,o) in enumerate(robust.iterrows()):
        s = o.net
        r.errorbar(100*s,i,xerr=[[100*(s-o.netLo)],[100*(o.netHi-s)]],
                   fmt='o',capsize=3,color=teal if s>=0 else rust,lw=2)
        r.text(100*o.netHi+1,i,f'{100*s:+.1f}',va='center',fontsize=9)
    r.set_yticks([])
    r.set_xlim(-8,35)
    r.set_ylim(l.get_ylim())
    r.axvline(0,color=navy,lw=.8,ls='--')
    r.grid(axis='x',alpha=.25)
    r.set_title('B   有符号净收益及块重采样区间（百分点）')
    finish(fig,'decomposition')

def sensitivity():
    fig,(l,r) = plt.subplots(1,2,figsize=(9.1,3),layout='constrained')
    z = tab('motion_metrics')
    for ax,t in [(l,20.6),(r,41.2)]:
        q = z[z.offset==t].set_index('arm').loc[['E','GE','EG','G','wideE','wideG']]
        xx = np.arange(6)
        ax.bar(xx,100*q.cap,color=[navy,gold,gold,teal,navy,teal],width=.68)
        ax.set_title(f'Myhal    {t} s 重启')
        ax.set_xticks(xx,['E','仅均值','仅重置','G','宽 E','宽 G'])
        ax.axvline(3.5,color='#90A5AD',ls='--')
        ax.set_ylim(0,100)
        for i,v in enumerate(q.cap):
            ax.text(i,v*100+2,f'{v*100:.1f}',ha='center',fontsize=9)
        ax.grid(axis='y',alpha=.2)
    l.set_ylabel('联合恢复覆盖（%）')
    finish(fig,'motion')

if __name__=='__main__':
    sets()
    decomp()
    sensitivity()
