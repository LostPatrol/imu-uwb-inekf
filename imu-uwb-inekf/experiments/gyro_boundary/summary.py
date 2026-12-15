"""Rebuild grouped results and figures from unrounded row tables."""
from panel import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def table(s,n):
    x=pd.read_csv(OUT/(s+'.csv'))
    assert len(x)==n and not x.isna().all(axis=1).any()
    return x
f=table('replay',408)
b=table('batch',96)
s=table('sensitivity',96)
a=table('ablation',240)
w=table('witness',144)
p=table('priors',192)
assert b.ok.all() and f.name.nunique()==24 and f.min_eig.min()>-1e-12
assert not f.duplicated(['name','source','method']).any()
assert set(f.name)==set(w.name)==set(b.name)
assert w[w.prior=='physical'].success.all()
assert f.rmse.notna().all() and f[f.site!='DELFT'].angle.notna().all()
assert np.allclose(f[f.method=='frozen'].sort_values('name').rmse,a[(a.arm=='E')&a.freeze].sort_values('name').rmse)
rows=[]
def pair(group,scenario):
    for site,x in group.groupby('site'):
        for metric in ['angle','rmse','retro']:
            z=x.pivot(index='name',columns='method',values=metric)
            if z.isna().all().all(): continue
            for control in ['E','SE','TFG']:
                delta=z.TG-z[control]
                rows.append(dict(scenario=scenario,site=site,metric=metric,control=control,n=len(delta),
                    TG_median=z.TG.median(),control_median=z[control].median(),win=(delta < -1e-8).sum(),
                    tie=(delta.abs()<=1e-8).sum(),
                    delta_median=delta.median(),delta_mean=delta.mean(),abs_delta_median=delta.abs().median(),
                    minimum=delta.min(),maximum=delta.max()))
for i,x in f.groupby('source'): pair(x,i)
for i,x in p.groupby('yaw_sd'): pair(x,'yaw_'+str(i))
pair(a[a.freeze].drop(columns='method').rename(columns={'arm':'method'}),'freeze')
pd.DataFrame(rows).to_csv(OUT/'pairs.csv',index=False,float_format='%.11g')
f.groupby(['site','source','method'])[['rmse','angle','retro','virtual','robust','packets']].median().to_csv(OUT/'panel.csv')
figdir=HERE.parents[2]/'tex/gyro_boundary'
figdir.mkdir(exist_ok=True)
ink='#16384D';blue='#137A79';rust='#BB5027'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.right':False,
    'axes.spines.top':False,'axes.edgecolor':'#90A4AE','text.color':ink,'axes.labelcolor':ink,
    'xtick.color':ink,'ytick.color':ink,'axes.unicode_minus':False})
fig,(ax,ay)=plt.subplots(1,2,figsize=(10.1,3.6),width_ratios=[1,1.18],layout='constrained')
for site,col,m in [('DELFT','#757398','s'),('ISAS',rust,'D'),('UTIL',blue,'o')]:
    z=s[(s.source=='near')&(s.site==site)]
    ax.scatter(z.delta,z.remainder,c=col,label=site,s=37,marker=m)
ax.set(xscale='log',yscale='log',xlabel='更换零偏后的姿态变化 (°)',ylabel='一阶变分余项 (°)',xlim=(2.5,160),ylim=(.0002,110))
ax.annotate('Walk3',(119,22.17),xytext=(-45,0),textcoords='offset points')
ax.legend(frameon=False,loc='upper left')
ax.grid(alpha=.17); ax.set_title('15 秒纯积分 · 邻接相对历史',loc='left')
u=b[b.site=='UTIL'].pivot(index='name',columns='source',values='drift10')[['near','joint','history','zero']]
for i,row in enumerate(u.values): ay.plot(range(4),row,color='#92ACB5',alpha=.55,lw=1)
ay.plot(range(4),u.median(),'-o',lw=2.4,color=blue)
for j,v in enumerate(u.median()): ay.text(j,v+.65,'%.2f°'%v,ha='center',color=ink,weight='bold')
ay.set_xticks(range(4),['邻接','联合','历史','零向量'])
ay.set(ylabel='后 10 秒相对姿态误差 (°)',ylim=(0,14),xlim=(-.26,3.26))
ay.set_title('UTIL · 每条灰线为一次录制，粗线为中位数',loc='left')
fig.savefig(figdir/'drift.png',dpi=210)
fig,(ax,ay)=plt.subplots(1,2,figsize=(10,3.65),layout='constrained',width_ratios=[1.3,1])
t=f[(f.site=='UTIL')&(f.source=='history')].pivot(index='name',columns='method',values='angle')
delta=t.TG-t.E
ax.bar(np.arange(16),delta,color=[blue if x<0 else rust for x in delta])
ax.axhline(0,lw=.9,color=ink)
ax.set_xticks(np.arange(16),[''.join(v[j] for j in [5,12,18]) for v in delta.index],rotation=60)
ax.set(ylabel='切群减 ESKF 的终点姿态误差 (°)',xlabel='布局 / 试次 / TDoA 协议',ylim=(-88,32))
ax.set_title('逐条配对 · 负值表示切群误差更小',loc='left')
for k in [3,11]: ax.text(k,delta.iloc[k]+(2 if k==3 else -7),'%+.1f'%delta.iloc[k],ha='center')
sub=pd.DataFrame(rows).query("site=='UTIL' and metric=='angle' and control=='E'").set_index('scenario').loc[['yaw_0.26','yaw_0.52','history','freeze']]
ay.bar(range(4),sub.win,color=[blue,blue,blue,'#838AA9'],width=.6)
for i,v in enumerate(sub.win): ay.text(i,v+.4,f'{v}/16',ha='center')
ay.set_xticks(range(4),['15°','30°','60°','60° 冻结'])
ay.set(ylabel='切群姿态误差更小的录制数',ylim=(0,16),xlabel='航向先验标准差（约）')
ay.axhline(8,color=ink,ls=':',lw=1.)
ay.set_title('改变先验或冻结陀螺仪零偏',loc='left')
fig.savefig(figdir/'pair.png',dpi=210)
