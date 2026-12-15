"""Regenerate the Chinese figures from the compact tables."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from policy import OUT,pd,np

DEST = OUT.parents[3]/'tex/common_guard'
DEST.mkdir(exist_ok=True,parents=True)
cyan,blue,red,navy,grey = '#007769','#30649b','#b1451c','#153549','#657887'
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':10.5,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.labelcolor':navy,'axes.titlecolor':navy,
                     'text.color':navy,'xtick.color':grey,'ytick.color':grey,
                     'axes.edgecolor':'#a8bdc5','axes.titleweight':'bold'})


def done(fig,name):
    for a in fig.axes:
        a.grid(axis='y',color='#e2ebed',linewidth=.8)
        a.set_axisbelow(True)
    fig.tight_layout(pad=.55,w_pad=1.4)
    fig.savefig(DEST/(name+'.png'),dpi=210,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)


def overview():
    df = pd.read_csv(OUT/'results.csv').query('arm=="GG" and phase=="both"')
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.12))
    allrows = df[df.source=='ALL'].set_index('mode').loc[['shared','count','info','info_gate']]
    x = np.arange(len(allrows))
    a.bar(x,allrows.act,width=.6,color='#d3dfe4',label='全部动作')
    a.bar(x,allrows.safe,width=.6,color=cyan,label='联合成功')
    for j,(_,r) in enumerate(allrows.iterrows()):
        a.text(j,r.act+1,f'{r.safe} / {r.act}',ha='center')
    a.set_xticks(x,['固定距离','按包数','方向尺度','再验预测'])
    a.set_title('动作次数与实际成功次数',loc='left')
    a.set_ylim(0,50)
    a.legend(frameon=False,loc='upper right',ncol=2,fontsize=9)
    q = df.query("mode=='info_gate' and source!='ALL'").sort_values('risk',ascending=False)
    x = np.arange(len(q))
    b.bar(x,q.risk,width=.6,color='#d3dfe4',label='需要识别')
    b.bar(x,q.hit,width=.6,color=blue,label='已命中')
    for j,(_,r) in enumerate(q.iterrows()):
        b.text(j,r.risk+3,f'{r.hit} / {r.risk}',ha='center')
    b.set_xticks(x,q.source)
    b.set_title('方向尺度加预测检验的覆盖',loc='left')
    b.legend(frameon=False,fontsize=9)
    b.set_ylim(0,145)
    done(fig,'overview')


def physics():
    x = pd.read_csv(OUT/'physics.csv').sort_values('width')
    fig,(a,b) = plt.subplots(1,2,figsize=(9.5,3.2))
    j = np.arange(len(x))
    a.bar(j-.18,x.inertial*100,.36,color=blue,label='原始预积分')
    a.bar(j+.18,x.inertial_fit*100,.36,color=red,label='估计偏置后')
    a.legend(frameon=False,fontsize=9)
    a.set_title('参考运动下的轨迹偏差（厘米）',loc='left')
    a.set_ylim(0,24)
    b.bar(j,x.inflation-1,width=.6,bottom=1,color=cyan)
    b.axhline(1,color=navy,lw=.8)
    for k,y in enumerate(x.inflation):
        b.text(k,y+.025,f'{y:.2f}',ha='center')
    b.set_title('放松共享旋转后，位置尺度放大倍数',loc='left')
    b.set_ylim(.93,2.04)
    for ax in (a,b):
        ax.set_xticks(j,x.source)
    done(fig,'physics')


def feasibility():
    q = pd.read_csv(OUT/'disks.csv').query("arm=='GG' and variant=='shared' and budget>1e-8")
    q = q.merge(pd.read_csv(OUT/'windows.csv')[['source','record','t']],on=['record','t'])
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.35))
    for (name,g),color in zip(q.groupby('source'),[red,cyan,blue,'#95622a','#724780']):
        a.scatter(g.budget*50,g.required*100,label=name,color=color,s=17,alpha=.78)
    a.plot([0,8],[0,8],color=navy,ls='--',lw=1)
    a.set_title('删链路解能否包住真值',loc='left')
    a.set_ylabel('真值至新凸包距离（厘米）')
    a.set_xlabel('预留的误差半径（厘米）')
    a.legend(frameon=False,ncol=2,fontsize=8.3)
    x = pd.read_csv(OUT/'results.csv').query("source=='ALL' and phase=='both' and arm=='GG'").set_index('mode')
    x = x.loc[['shared','whole','info_gate','disk_gate']]
    j = np.arange(4)
    b.bar(j-.16,x.hold_fix,width=.32,color=cyan,label='修复')
    b.bar(j+.16,x.hold_harm,width=.32,color=red,label='误伤')
    b.set_yscale('log')
    b.set_ylim(.8,1450)
    for k,(_,r) in enumerate(x.iterrows()):
        b.text(k-.16,r.hold_fix*1.2,str(r.hold_fix),ha='center')
        b.text(k+.16,r.hold_harm*1.2,str(r.hold_harm),ha='center')
    b.set_xticks(j,['最短接近','整段移完','尺度+预测','圆盘+预测'])
    b.set_title('将修正保持一秒的后果（20 Hz 点数）',loc='left')
    b.legend(frameon=False,ncol=2,fontsize=8.5,loc='upper right')
    done(fig,'conditions')


def dynamics():
    data = pd.read_csv(OUT/'survey.csv')
    q = data[data.arm=='GG']
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.25))
    tau = np.arange(20)*.05
    for mask,name,color,ls in [(0,'原递推',navy,'-'),(1,'钳制速度',cyan,'-'),
                                (2,'钳制姿态',red,'--'),(4,'钳制偏置','#bf8d35',':'),
                                (7,'三者都钳制','#8b669a','--')]:
        vals = q[q.clamp==mask][[f'hi{i*5}' for i in range(20)]].to_numpy()
        a.plot(tau,100.*(vals<0).mean(0),color=color,lw=2.,ls=ls,label=name)
    a.set_ylim(-4,107)
    a.set_title('所有水平方向均反向的比例（%）',loc='left')
    a.set_xlabel('距干预时间（秒）')
    a.legend(frameon=False,fontsize=8,loc='upper left')
    z = data[data.clamp==0].copy()
    z['all'] = z.high<0
    rates = z.groupby(['source','arm'])['all'].mean().unstack()*100
    j = np.arange(len(rates))
    b.bar(j-.18,rates.GG,width=.36,color=cyan,label='InEKF')
    b.bar(j+.18,rates.EE,width=.36,color=blue,label='ESKF')
    b.set_xticks(j,rates.index)
    b.set_ylim(0,126)
    b.set_title('0.95 秒时各来源比例（%）',loc='left')
    b.legend(frameon=False,ncol=2,fontsize=9)
    done(fig,'dynamics')


if __name__=='__main__':
    dynamics()
    overview()
    physics()
    feasibility()
