"""Plots from retained summaries, including negative cases."""
from tables import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
out=HERE.parents[2]/'tex/basin_audit'
navy,teal,rust,gold='#17374C','#007973','#AE461C','#C9994E'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
    'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,
    'axes.edgecolor':'#91A8B2','axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.titlesize':11,'axes.titlepad':10,'axes.axisbelow':True})
def finish(fig,name):
    fig.savefig(out/(name+'.png'),dpi=225,bbox_inches='tight')
    plt.close(fig)
def curves():
    fig,axes=plt.subplots(1,3,figsize=(10,3.25),layout='constrained')
    m=tab('curves')
    for ax,n,title in zip(axes,['B21','T12','T22'],['A   B21   静止，代价近乎平坦','B   T12   两种递推均失败','C   T22   群校正恢复']):
        z=m[(m.name==n)&(m.sec==20)].sort_values('error')
        x,y=z.error.to_numpy(),z.relative.to_numpy()
        ax.plot(np.r_[x[-1]-360,x,x[0]+360],np.r_[y[-1],y,y[0]],color=teal,lw=1.8)
        ax.scatter(x,y,s=10,color=teal)
        ax.axvline(0,ls=':',color=rust,lw=1.1)
        ax.set_title(title)
        ax.set(xlim=(-180,180),ylim=(-1,40),xticks=[-180,-90,0,90,180],xlabel='初始航向相对真值（°）')
        ax.grid(axis='y',color='#E3ECF0')
    axes[0].set_ylabel('剖面代价相对最低已测值')
    axes[0].text(0,8,'全圆极差约 0.10',ha='center',color=rust)
    finish(fig,'profiles')
def show_trace():
    m=tab('trace_hold')
    m=m[(m.guard==1)&(m.angle=='180')]
    fig,axes=plt.subplots(2,2,figsize=(9,4.6),sharex=True,layout='constrained')
    for j,n in enumerate(['T12','T22']):
        a,b=axes[:,j]
        for tag,label,c in [('EE','匹配 ESKF',navy),('GG','完整群校正',rust)]:
            z=m[(m.name==n)&(m.arm==tag)]
            a.plot(z.t,z.yaw.abs(),label=label,color=c)
            b.plot(z.t,z.sd,color=c)
        for ax in [a,b]:
            ax.axvspan(0,2,color='#E1F3F0',zorder=-1)
            ax.grid(axis='y',color='#E3ECF0')
        a.set_title(n+('    两者均未恢复' if j==0 else '    初始两秒的校正改变结果'))
        a.axhline(15,color=teal,lw=1,ls='--')
        a.set(ylim=(0,188),yticks=[0,45,90,135,180])
        b.set(ylim=(0,120),xticks=[0,2,5,10,15,20],xlabel='前缀结束后（s）')
    axes[0,0].legend(loc='lower right',fontsize=9,frameon=False)
    axes[0,0].set_ylabel('绝对航向误差（°）')
    axes[1,0].set_ylabel('竖轴切向标准差（°）')
    finish(fig,'traces')
def map_plot():
    x=tab('online_hold')
    x=x[(x.guard==1)&x.arm.isin(['EE','GG'])]
    x=x[~x.angle.isin(['-170','170','natural'])].copy()
    x['angle']=x.angle.astype(int)
    a,b=[x[x.arm==name].pivot(index='name',columns='angle',values='capture').astype(int) for name in ['EE','GG']]
    F=a+2*b
    fig,ax=plt.subplots(figsize=(8.9,4.35),layout='constrained')
    colors=['#E7EDF1',navy,rust,teal]
    ordered=['T12','T13','T22','T23','T32','T33','T42','T43','B12','B13','B21','B22']
    ax.imshow(F.loc[ordered],aspect='auto',interpolation='nearest',cmap=ListedColormap(colors),vmin=0,vmax=3)
    ax.set_xticks(range(len(a.columns)),[str(k)+'°' for k in a.columns])
    ax.set_yticks(range(len(a)),ordered)
    ax.set_xticks(np.arange(-.5,12,1),minor=True)
    ax.set_yticks(np.arange(-.5,12,1),minor=True)
    ax.set_axisbelow(False)
    ax.grid(which='minor',color='white',linewidth=1.3)
    ax.tick_params(which='both',length=0)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['均未恢复','仅 ESKF','仅群校正','均恢复'])],
              loc='lower center',bbox_to_anchor=(.5,1.0),ncol=4,frameon=False)
    finish(fig,'grid')
if __name__=='__main__':
    out.mkdir(exist_ok=True,parents=True)
    curves()
    show_trace()
    map_plot()
