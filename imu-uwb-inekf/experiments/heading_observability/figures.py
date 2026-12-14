"""Regenerate the report plots using the compact audited tables."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
from audit import ROOT, read, joined, np

TEX = ROOT.parents[2]/'tex/heading_observability'
TEX.mkdir(exist_ok=True,parents=True)
NAVY,BLUE,SEA,RUST,GRAY = '#15344a','#3d71ac','#00796c','#b54727','#62798e'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'text.color':NAVY,
                    'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,
                    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                    'axes.spines.bottom':False,'axes.unicode_minus':False})


def panel(ax,title,axis='y'):
    ax.set_axisbelow(True)
    ax.set_title(title,loc='left',fontweight='bold',fontsize=12,pad=10,color=NAVY)
    ax.tick_params(length=0,pad=4)
    ax.grid(axis=axis,color='#dae5ec',linewidth=.8)


def save(f,name):
    f.savefig(TEX/(name+'.png'),dpi=210,bbox_inches='tight',pad_inches=.08)
    plt.close(f)


def pairs():
    df = read('challenge').query("method=='Base'")
    f,axes = plt.subplots(1,2,figsize=(10,3.05))
    f.subplots_adjust(wspace=.28)
    for ax,key,title in zip(axes,['pos','outage'],['水平最弱方向的信息得分','退化时段的水平 RMSE（米，对数轴）']):
        panel(ax,title)
        a = df.pivot(index='file',columns='policy',values=key)[['Mixed','Single']].to_numpy()
        ax.plot([0,1],a.T,color='#abc1cb',lw=1,alpha=.75)
        for j,col in enumerate([SEA,RUST]):
            ax.scatter(np.full(len(a),j),a[:,j],s=15,color=col,alpha=.5,zorder=4)
            mid = np.median(a[:,j])
            ax.plot([j-.07,j+.07],[mid,mid],color=NAVY,lw=2.7,zorder=6)
            ax.text(j+.11*(2*j-1),mid,f'{mid:.3f}',ha='right' if j==0 else 'left',va='center',
                    fontweight='bold',color=col)
        ax.set_xticks([0,1],['分散抽取','单一链路'])
        ax.set_xlim(-.48,1.48)
        if key=='outage':
            ax.set_yscale('log')
            ax.set_yticks([.05,.1,.2,.5,1,2,5])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
            ax.minorticks_off()
        else:
            ax.set_ylim(-.025,1.02)
    save(f,'pairs')


def sites():
    f,(a,b) = plt.subplots(1,2,figsize=(10,2.95))
    f.subplots_adjust(wspace=.26)
    panel(a,'INSANE 过渡飞行 · 17 个重叠交接窗')
    panel(b,'QDrone 室外 · 超过 1 米的窗口数')
    d = read('sites').query("site=='transition_3' and restart and full").set_index('method')
    labels = ['Base','Guard','Speed','Unconditional']
    x = np.arange(4)
    for i,key in enumerate(labels):
        h = d.loc[key,'median']
        a.bar(i,h,width=.60,color=[GRAY,RUST,SEA,BLUE][i])
        a.text(i,h+.2,f'{h:.2f}',ha='center',fontweight='bold')
    a.set_xticks(x,['原版','增益衰减','方向速度','全向速度'])
    a.set_ylabel('水平 RMSE 中位数（米）')
    a.set_ylim(0,8.6)
    df = read('outdoors').query("method=='Speed'").set_index('site').loc[['bridge','building','field','tunnel']]
    b.bar(x,df.n,color='#dae6ec',width=.62,label='可评分窗')
    b.bar(x,df.over1,color=RUST,width=.62,label='超过 1 米')
    b.set_xticks(x,['桥下','楼旁','开阔地','隧道'])
    for j,(_,r) in enumerate(df.iterrows()):
        b.text(j,r.n+1,f'{int(r.over1)} / {int(r.n)}',ha='center',fontweight='bold')
    b.set_ylim(0,46)
    b.legend(loc='upper left',frameon=False,fontsize=10)
    save(f,'sites')


def phase():
    d = read('phase').groupby('method').mean(numeric_only=True)*100
    f,(a,b) = plt.subplots(1,2,figsize=(10,3.0))
    f.subplots_adjust(wspace=.30)
    panel(a,'两种校正方式的分段联合达标率（%）')
    keys = ['early','loss','return']
    for i,key in enumerate(['Base','ESKF']):
        x = np.arange(3)+(.19 if i else -.19)
        h = d.loc[key,keys]
        a.bar(x,h,width=.35,color=[SEA,BLUE][i],label=['InEKF','ESKF'][i])
        for j,v in zip(x,h):
            a.text(j,v+2,f'{v:.1f}',ha='center',fontsize=10)
    a.set_xticks([0,1,2],['退化前','单链路','恢复后'])
    a.set_ylim(0,104)
    a.legend(ncol=2,loc='upper right',fontsize=10,frameon=False,columnspacing=1)
    panel(b,'分段替换与在线切换的恢复期达标率（%）','x')
    keys = ['Base','Before','During','After','Recover','ESKF']
    y = np.arange(len(keys))
    vals = d.loc[keys,'return']
    b.barh(y,vals,height=.62,color=[SEA,GRAY,GRAY,GRAY,RUST,BLUE])
    b.set_yticks(y,['全程群校正','退化前替换','单链路替换','恢复后替换','在线切换','全程 ESKF'])
    b.invert_yaxis()
    b.set_xlim(0,max(vals)*1.23)
    for j,v in enumerate(vals):
        b.text(v+1,j,f'{v:.1f}',va='center',fontsize=10)
    save(f,'phase')


def transfer():
    f,(a,b) = plt.subplots(1,2,figsize=(10,3.1))
    f.subplots_adjust(wspace=.40)
    d = read('transfer')
    k = ['3 秒断测','6 秒单链路','12 秒单链路','12 秒双链路']
    panel(a,'恢复后 10 秒联合达标率（%）')
    x = np.arange(4)
    for i,(name,colour,label) in enumerate([('Base',GRAY,'原版'),('Recover',SEA,'在线切换'),('ESKF',BLUE,'ESKF')]):
        h = d[d.method==name].sort_values(['length','links']).joint.to_numpy()*100
        a.bar(x+.26*(i-1),h,width=.235,color=colour,label=label)
    a.set_xticks(x,['3 秒\n断测','6 秒\n单链路','12 秒\n单链路','12 秒\n双链路'])
    a.set_ylim(0,105)
    a.legend(loc='upper right',ncol=3,fontsize=9,frameon=False,columnspacing=1)
    panel(b,'在线切换相对原版的变化（百分点）','x')
    b.axvline(0,lw=1.1,color=GRAY)
    h = d[d.method=='Recover'].sort_values(['length','links'])
    for i,row in enumerate(h.itertuples()):
        col = SEA if row.delta>=0 else RUST
        b.plot([row.lo*100,row.hi*100],[i,i],linewidth=2,color=col)
        b.scatter(row.delta*100,i,s=42,color=col)
        b.text(row.delta*100,i-.12,f'{row.delta*100:+.1f}',ha='center',va='bottom',color=col)
    b.set_xlim(-21,41)
    b.set_ylim(3.45,-.65)
    b.set_yticks(x,k)
    save(f,'transfer')


if __name__=='__main__':
    pairs()
    sites()
    phase()
    transfer()
