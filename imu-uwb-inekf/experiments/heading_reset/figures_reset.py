"""Rebuild the Chinese figures solely from the archived evidence."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summaries import np, read, ROOT

TEX = ROOT.parents[2]/'tex/heading_reset'
TEX.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
                     'axes.unicode_minus':False,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'axes.axisbelow':True,
                     'axes.labelcolor':'#193A50','text.color':'#193A50',
                     'xtick.color':'#29465A','ytick.color':'#29465A',
                     'xtick.major.size':0,'ytick.major.size':0})
BLUE,TEAL,RUST,SLATE = '#234866','#00796C','#BB5027','#648098'
PALETTE = dict(GG=RUST,Moment=TEAL,EE=BLUE,GE=SLATE)


def save(fig,name):
    fig.savefig(TEX/(name+'.png'),dpi=220,bbox_inches='tight',pad_inches=.05,facecolor='white')
    plt.close(fig)


def swap():
    panel = read('reset_blocks').set_index('method').loc[['GG','NoV','NoP','Diag','GE','Moment','EE']]
    fig,axes = plt.subplots(1,2,figsize=(10,2.65),layout='constrained',sharey=True)
    y = np.arange(len(panel))[::-1]
    for ax,key,title in zip(axes,['joint','joint95'],['恢复期联合达标率  (%)','联合椭球覆盖率  (%)']):
        vals = panel[key]*100
        ax.barh(y,vals,height=.58,color=[PALETTE.get(i,'#7798A9') for i in vals.index])
        for t,v in zip(y,vals):
            ax.text(v+1,t,f'{v:.1f}',va='center',fontsize=9)
        ax.set_yticks(y,labels=['GG　全程','仅去速度块','仅去位置块','两块均去','GE　恢复后','Moment　恢复后','EE　全程'])
        ax.set_xlim(0,70 if key=='joint' else 46)
        ax.set_xticks(np.arange(0,61 if key=='joint' else 41,10))
        ax.grid(axis='x',color='#DDE5EC')
        ax.set_title(title,loc='left',weight='bold',fontsize=11)
    save(fig,'blocks')


def transfer():
    effects = read('effects')
    fig,axes = plt.subplots(1,2,figsize=(10,2.8),layout='constrained',sharey=True)
    y = [6,5,4,2,1,0]
    for ax,key,title in zip(axes,['joint','joint95'],['联合达标率变化  (百分点)','联合椭球覆盖率变化  (百分点)']):
        ax.axvline(0,color='#A0B1BF',lw=1)
        for j,h in enumerate(y):
            ref = ['GG','EE','GE'][j%3]
            label = 'fresh_10_1_all' if j<3 else 'fresh_6_0_all'
            row = effects.query("panel==@label and reference==@ref and method=='Moment' and metric==@key").iloc[0]
            lo,v,hi = 100*row[['lo','delta','hi']].to_numpy(float)
            ax.plot([lo,hi],[h,h],color=PALETTE[ref],lw=2,solid_capstyle='round')
            ax.scatter(v,h,s=41,color=PALETTE[ref],edgecolors='white',linewidth=.7,zorder=3)
            ax.text(hi+.65,h,f'{v:+.1f}',va='center',fontsize=9)
        ax.set_xlim(-6,21.5)
        ax.set_ylim(-.6,6.6)
        ax.set_yticks(y,labels=['单链路 10 秒   对 GG','对 EE','对 GE','全断测 6 秒   对 GG','对 EE','对 GE'])
        ax.set_xticks([-5,0,5,10,15,20])
        ax.axhline(3,color='#DBE6EC')
        ax.grid(axis='x',color='#E4EBF0')
        ax.set_title(title,loc='left',fontsize=11,weight='bold')
    save(fig,'paired')

def breakdown():
    cross = read('cross')
    timing = read('timing').set_index('method')
    x = cross.pivot(index='file',columns='method',values='xy')
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.24),layout='constrained',width_ratios=[1.55,1])
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.plot([.04,2.5],[.04,2.5],color='#8398A7',ls='--',lw=1)
    ax.axhline(1.,color='#B5C3CD',lw=.8)
    ax.axvline(1.,color='#B5C3CD',lw=.8)
    ax.scatter(x.GG,x.Moment,s=22,alpha=.76,c=np.where(x.GG>1.,RUST,TEAL),edgecolors='white',linewidth=.4)
    ax.set_xlim(.04,200.)
    ax.set_ylim(.04,2.6)
    ax.set_xticks([.05,.1,.2,.5,1.,2.,5.,10.,20.,50.,100.],
                  labels=['0.05','0.1','0.2','0.5','1','2','5','10','20','50','100'])
    ax.set_yticks([.05,.1,.2,.5,1.,2.],labels=['0.05','0.1','0.2','0.5','1','2'])
    ax.grid(color='#E6EDF2')
    ax.set_xlabel('GG 水平 RMSE  (米)')
    ax.set_ylabel('Moment 水平 RMSE  (米)')
    ax.set_title('单链路恢复  /  每点一个单元，双对数轴',loc='left',weight='bold',fontsize=11)
    for _,item in x.nlargest(2,'GG').iterrows():
        dx,dy = (-5,-15) if item.GG>100 else (-5,9)
        ax.annotate(f'{item.GG:.1f} → {item.Moment:.2f}',xy=(item.GG,item.Moment),ha='right',
                    xytext=(dx,dy),textcoords='offset points',fontsize=9,color=RUST)
    a = 100*timing.loc[['GG','Moment'],['using_GG','using_Moment']].to_numpy()
    from matplotlib.colors import LinearSegmentedColormap
    colors = LinearSegmentedColormap.from_list('blend',['#E9F2F0','#00796C'])
    bx.imshow(a,vmin=40,vmax=53,cmap=colors,aspect='auto')
    for i in range(2):
        for j in range(2):
            bx.text(j,i,f'{a[i,j]:.2f}%',ha='center',va='center',fontsize=14,weight='bold',
                    color='white' if a[i,j]>48 else BLUE)
    bx.set_xticks([0,1],labels=['GG','Moment'])
    bx.set_yticks([0,1],labels=['GG','Moment'])
    bx.set_ylabel('实际误差来源')
    bx.set_xlabel('椭球矩阵来源')
    bx.set_title('交叉评分  /  联合覆盖率',loc='left',weight='bold',fontsize=11)
    save(fig,'breakdown')


if __name__=='__main__':
    swap()
    transfer()
    breakdown()
