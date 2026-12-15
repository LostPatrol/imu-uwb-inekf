"""Small reproducible figures and additional paired checks for the technical note."""
from geometry import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                     'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#bdcad0','axes.titleweight':'bold','text.color':'#13344b',
                     'axes.labelcolor':'#13344b','xtick.color':'#37536a','ytick.color':'#37536a'})
teal,orange,blue = '#007769','#c35124','#316793'


def save(fig,name):
    for ax in fig.axes:
        ax.grid(axis='y',alpha=.19)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2)
    fig.savefig(FIG/(name+'.png'),dpi=230,bbox_inches='tight')
    plt.close(fig)


w = pd.read_csv(OUT/'witness.csv').sort_values('sep')
assert np.allclose(w.radio_rms,w.D*.1/np.sqrt(w.n))
assert (w.worst+1.e-8>=w.sep).all() and np.max(abs(w.worst-w.hit))<1.e-7
assert len(w)==16 and w.fit.all()
fig,(a,b) = plt.subplots(1,2,figsize=(9,3.25))
x = np.arange(1,17)
a.bar(x,1000*w.radio_rms,color=blue)
a.set(title='前 5 秒  |  单包预测差 RMS（毫米）',xlabel='录制序号，按右图原输入分歧排序',xticks=[1,4,8,12,16])
b.bar(x,w.sep,color=teal,label='原 IMU 输入')
b.scatter(x,w.worst,c=orange,label='相同运动预算下的极值',s=19)
b.set(title='再积分 10 秒  |  两个终点的距离（米）',xlabel='与左图一一对应',xticks=[1,4,8,12,16])
b.legend(frameon=False,loc='upper left',fontsize=9)
save(fig,'pairs')

scores = pd.read_csv(OUT/'scores.csv')
t = scores.query("task=='main' and prior==1")
panels = []
for noise,h in t.groupby('noise'):
    e = h.pivot(index='scene',columns=['method','policy'],values='worst')
    delta = e.xs('Robust',axis=1,level=1)-e.xs('Idle',axis=1,level=1)
    delta['interaction'] = delta.InEKF-delta.ESKF
    panels.append(delta.assign(noise=noise))
audit = pd.concat(panels)
audit.to_csv(OUT/'interaction.csv')
print(audit.groupby('noise').mean())

raw = pd.read_csv(OUT/'flight.csv.gz')
q = pd.read_csv(OUT/'flight_plan.csv').set_index('scene')
assert (raw.groupby(['scene','method','act']).size()==96).all()
flight = raw.groupby(['scene','act','method']).err.apply(lambda x:np.sqrt(np.mean(x*x))).unstack()
print(flight.groupby('act').mean())
flight.to_csv(OUT/'flight_scores.csv')
active = flight.loc[[(i,r.selected) for i,r in q.iterrows()]].droplevel(1)
delta = active-flight.xs('hover',level=1)
print('flight',delta.describe(),(delta<0).sum())
fig,axes = plt.subplots(1,3,figsize=(9.4,3.1),sharey=True)
for ax,h,label in zip(axes,[audit.query("noise=='white'"),audit.query("noise=='mixed'"),delta],
        ['独立转台 · 白噪声','独立转台 · 混合噪声','推力耦合 · 白噪声']):
    ax.axhline(0,c='#556a7b',lw=.9)
    for name,col,x0 in [('ESKF',orange,0),('InEKF',teal,1)]:
        ax.scatter(x0+np.linspace(-.14,.14,len(h)),h[name],c=col,s=19,alpha=.75)
        ax.plot([x0-.28,x0+.28],[h[name].mean()]*2,c=col,lw=2.5)
    ax.set(xticks=[0,1],xticklabels=['ESKF','InEKF'],xlim=(-.55,1.55),title=label)
axes[0].set_ylabel('机动减静止的终点 RMSE（米）')
save(fig,'interaction')

real = pd.read_csv(OUT/'real.csv')
offset = pd.read_csv(OUT/'offset.csv')
assert len(offset)==79*3*4
f = real.pivot(index='name',columns='method',values='err')
z = offset.pivot(index=['name','delta'],columns='method',values='err')
assert np.allclose(z.xs(0.,level=1)[['EE','GG']],f[['ESKF','InEKF']])
fig,(a,b) = plt.subplots(1,2,figsize=(9.1,3.5))
for name,c in [('ESKF',orange),('InEKF',teal)]:
    sub = real[real.method==name]
    a.scatter(sub.robust,sub.err,s=14,c=c,label=name,alpha=.65)
a.set(title='自然初值  |  模型能否排出风险高低？',xlabel='鲁棒评分（米）',ylabel='失测 6 秒后的位置误差（米）')
a.legend(frameon=False)
for j,d in enumerate([-.55,0.,.55]):
    h = z.xs(d,level=1)
    diff = (h.GG-h.EE).sort_values()
    b.scatter(j+np.linspace(-.22,.22,len(h)),diff,s=9,c=np.where(diff<0,teal,orange))
    b.plot([j-.28,j+.28],[diff.mean()]*2,c='#12344b',lw=2)
b.axhline(0,c='#556a7b',lw=.9)
b.set(title='初始附加偏航  |  79 条配对误差差值',xticks=[0,1,2],xticklabels=['-0.55','0','+0.55'],
      xlabel='附加角（弧度）',ylabel='InEKF 减 ESKF（米）')
save(fig,'field')
