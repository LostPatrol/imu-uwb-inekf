from evidence_review import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=HERE.parents[2]/'tex/critical_eval'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False})
green='#00786D'
red='#B34528'
blue='#2A5682'
def prepare(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#dce4e6',lw=.8)
    ax.tick_params(length=0)
    ax.spines[['top','bottom','right','left']].set_visible(False)
def ranks():
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.45),width_ratios=[1,1.2])
    x=read('flight')
    x=x[(x['sample']=='all')&(x.unit=='name')].set_index('region').loc[['single','half','circle','natural']]
    r=np.arange(4)
    for i,(m,c,label) in enumerate([('L',green,'一致 InEKF'),('EE',blue,'匹配 ESKF')]):
        y=r+.35*(i-.5)
        a.barh(y,100*x[m],height=.34,color=c,label=label)
        for pos,p in zip(y,x[m]):
            a.text(1+p*100,pos,f'{100*p:.1f}',va='center',color=c,size=10)
    a.set_yticks(r,['180° 单点','半圈附近 5 点','全圆 24 点','传感器起点'])
    a.invert_yaxis()
    a.set_xlim(0,101)
    a.legend(frameon=False,ncols=2,loc='upper left',bbox_to_anchor=(0,-.075))
    a.set_title('72 条非手飞记录的恢复率（%）',loc='left',pad=13)
    xx=read('flight_records')
    g=xx.pivot(index='name',columns='region',values='diff')
    z=pd.crosstab(np.sign(g.half),np.sign(g.circle))
    for i in range(3):
        for j in range(3):
            count=z.loc[1-i,j-1]
            color=green if j==2 else red if j==0 else blue
            b.add_patch(plt.Rectangle([j,i],1,1,color=color,alpha=.06+.47*count/28,lw=0))
            b.text(j+.5,i+.5,str(count),va='center',ha='center',fontsize=17,color='#122D43',weight='bold')
    b.set(xlim=(0,3),ylim=(3,0))
    b.set_xticks([.5,1.5,2.5],['全圆落后','全圆相同','全圆领先'])
    b.set_yticks([.5,1.5,2.5],['半圈领先','半圈相同','半圈落后'])
    b.set_title('同条记录前后比较（InEKF 相对 ESKF）',loc='left',pad=13)
    for ax in (a,b):
        prepare(ax)
    b.grid(False)
    fig.tight_layout(w_pad=2.4)
    fig.savefig(root/'rank.png',bbox_inches='tight',dpi=190)
def laws():
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.35),width_ratios=[1.25,1])
    s=read('distance_summary')
    for c,col,label in [(red,'paired','同随机点 RMS'),(green,'marginal','无噪声 $W_2$'),(blue,'noisy','含噪声 $W_2$')]:
        a.semilogy(s.slot,s[col],'.-',c=c,ms=11,lw=2,label=label)
    a.semilogy(s.slot,s.noisy_repeat,'--',color='#7b7f8b',lw=1.5,label='含噪声重复差')
    a.set_xticks(range(7),['首包','0.1','0.5','1','2','5','10'])
    a.set_yticks([.003,.01,.03,.1,.3,1],['.003','.01','.03','.1','.3','1'])
    a.set_xlabel('冻结一阶轨迹的取样时刻（s）')
    a.set_ylim(.0019,2.1)
    a.set_title('观测差异中位数（单位为噪声标准差，对数轴）',loc='left',pad=12,fontsize=11)
    a.legend(frameon=False,fontsize=9,ncols=2,loc='upper right')
    v=read('factor')
    v=v[(v.unit=='block')&(v.region=='grid')&(v.metric=='capture')&(v.term=='interact')].set_index('panel').loc[['old','new','all','T','U','V','M','B','D']]
    for j,row in enumerate(v.itertuples()):
        c=blue if j<3 else green if row.value>=0 else red
        b.hlines(j,100*row.low,100*row.high,color=c,lw=2)
        b.scatter(row.value*100,j,color=c,s=28)
    b.set_yticks(range(9),['前轮','追加','合并','试飞 6','试飞 2','试飞 5','手飞','Batman','Dogman'])
    b.invert_yaxis()
    b.axvline(0,color='#A8B3BB',lw=.9)
    b.set_title('观测表达与注入的交互（百分点）',loc='left',pad=12)
    b.set_xlabel('分组重采样的 2.5% 至 97.5% 分位数')
    for ax in (a,b):
        prepare(ax)
    fig.tight_layout(w_pad=1.8)
    fig.savefig(root/'law.png',dpi=190,bbox_inches='tight')
def curve():
    a=read('width_raw')
    a=a[(a.sd==2)&(~a.angle.isin(['-170','170','natural']))]
    b=pd.concat([read('grid_extra').query('name.str[0] in ["U","V","T"]',engine='python'),read('extra')])
    b=b[b.angle.isin(list(map(str,range(-165,180,30))))]
    j=pd.concat([a,b])
    j['angle']=j.angle.astype(int)
    assert len(j)==72*24*2 and not j.duplicated(['angle','arm','name']).any()
    t=j.groupby(['angle','arm']).capture.sum().unstack().sort_index()
    save(t.reset_index(),'by_angle')
    assert t.L.sum()==724 and t.EE.sum()==891
    fig,ax=plt.subplots(figsize=(11.5,3.25))
    for key,c,label in [('L',green,'一致 InEKF'),('EE',blue,'匹配 ESKF')]:
        ax.plot(t.index,100*t[key]/72,'o-',color=c,label=label,ms=5,lw=2)
    ax.set_ylim(0,100)
    ax.set_xticks(np.arange(-150,181,30))
    ax.set_ylabel('联合恢复率（%）')
    ax.set_xlabel('人工初始航向误差（度）')
    ax.legend(frameon=False,ncols=2,loc='upper right')
    prepare(ax)
    fig.tight_layout()
    fig.savefig(root/'angles.png',dpi=190,bbox_inches='tight')
if __name__=='__main__':
    curve()
    ranks()
    laws()
