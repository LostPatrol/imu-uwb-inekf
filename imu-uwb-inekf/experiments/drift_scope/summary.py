"""Rebuild tables and figures from committed numerical evidence only."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
E = HERE/'evidence'
OUT = HERE.parents[2]/'tex/drift_scope'
KEY = ['session','device','start']
navy, sea, rust = '#18384C','#027B74','#B3481C'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
    'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,
    'axes.edgecolor':'#91A8B2','axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.titlesize':11,'axes.titlepad':10,'axes.axisbelow':True})

def read(name):
    return pd.read_csv(E/(name+'.csv'))

def save(rows,name):
    df = pd.DataFrame(rows)
    df.to_csv(E/(name+'.csv'),index=False,float_format='%.10g')
    return df

def panel():
    a=read('transfer')
    m=pd.concat([a[a.method!='unscored'],read('navlie')],ignore_index=True)
    assert not m.duplicated(KEY+['method']).any()
    assert m.groupby(KEY).size().eq(6).all()
    m['big']=m.yaw0.abs()>90
    m['eligible']=(m.real_accepted.eq(True)&m.mirror_accepted.eq(True)&
                   (m.usable.eq(True)|m.method.isin(['navlie','refresh'])))
    m['abs05']=m['real_err0.5'].abs()
    m['abs5']=m.real_err5.abs()
    rows=[]
    for (method,session),x in list(m.groupby(['method','session']))+[
            ((method,'all'),v) for method,v in m.groupby('method')]:
        q=x[x.eligible]
        rows.append(dict(method=method,session=session,n=len(x),first=x['first'].sum(),
              far=x.big.sum(),far_first=(x.big&x['first']).sum(),eligible=len(q),
              negative=(q.odd< -1.e-8).sum(),inward=(q.toward< -1.e-8).sum(),
              basis=x.basis.median(),max_basis=x.basis.max(),
              yaw_near=x[~x.big].abs05.median(),yaw_far=x[x.big].abs05.median(),
              pos_over1=(x['real_pos0.5']>1).sum(),
              pos_over1_late=(x.real_pos5>1).sum() if method!='navlie' else np.nan))
    s=save(rows,'by_session')
    overall=s[s.session=='all'].set_index('method')
    assert overall.loc[['navlie','consistent','consistent_group'],'max_basis'].max()<1.e-7
    print(overall.round(4).to_string())
    return overall

def pairs():
    p=read('pairs')
    np.testing.assert_allclose(p.single,p.even+np.sign(p.yaw0)*p.pred,atol=1.e-8)
    assert p.pred.lt(0.).all()
    rows=[]
    for name,x in list(p.groupby('session'))+[('all',p)]:
        for target,models in [('odd',{'zero':0.*x.pred,'other_session_median':x.null_pred,'formula':x.pred}),
                      ('real_pair',{'raw':x.raw,'even':x.even,'odd_only':np.sign(x.yaw0)*x.pred,
                                    'complete':x.single,'zero':0.*x.pred})]:
            for label,v in models.items():
                y=x[target]
                err=(y-v).abs()
                rows.append(dict(session=name,target=target,model=label,n=len(x),same_sign=(y*v>0).sum(),
                     mae=err.mean(),medae=err.median(),rho=y.corr(v,method='spearman') if v.nunique()>1 else np.nan))
    s=save(rows,'pair_comparison')
    print(s[s.session=='all'].round(4).to_string(index=False))
    print(pd.crosstab(p.both,p.both_pred))
    return p

def dynamics():
    a=read('dynamics').merge(read('conditional'),on=KEY+['time'],validate='one_to_one')
    a=a.merge(read('support'),on=KEY+['time'],validate='one_to_one')
    assert len(a)==2*len(read('navlie'))
    a['angle']=a.yaw0.abs()/90.
    a['matched']=a.groupby(KEY).stable.transform('all')
    a['dense']=a.stable & a.covered
    assert max(a.max_product_diff.max(),a.max_step_diff.max())<1.e-8
    rows=[]
    for h,x in a.groupby('time'):
        print('h, excluded, excluded far, branch change',h,(~x.stable).sum(),
              ((x.angle>1)&~x.stable).sum(),(~x.same).sum())
        for subset in ['stable','matched','dense']:
            z=x[x[subset]]
            truth=z.full>1
            for model in ['angle','fixed','vary','tilted','conditional']:
                u=z[model]>1
                tp,tn=(truth&u).sum(),(~truth&~u).sum()
                fp,fn=(~truth&u).sum(),(truth&~u).sum()
                rows.append(dict(time=h,subset=subset,model=model,n=len(z),expanded=truth.sum(),
                    tp=tp,tn=tn,fp=fp,fn=fn,diff_angle=(u!=(z.angle>1)).sum(),
                    ba=.5*(tp/(tp+fn)+tn/(tn+fp))))
    print(save(rows,'sensitivity').round(4).to_string(index=False))
    return a

def plot_paired(s,p):
    fig,(ax,b)=plt.subplots(1,2,figsize=(9.3,3.45),layout='constrained')
    labels=['原行 · 群先验','一致行 · 群先验','原行 · 物理先验','原行 · 逐包刷新','一致行 · 物理先验','Navlie']
    x=s.loc[['group','consistent_group','physical','refresh','consistent','navlie']]
    y=np.arange(len(labels))
    ax.grid(axis='x',color='#E5EEF1')
    ax.hlines(y,x.yaw_near,x.yaw_far,color='#ADBFC6',lw=2)
    ax.scatter(x.yaw_near,y,s=40,color=sea,label='起点 |ψ| ≤ 90°')
    ax.scatter(x.yaw_far,y,s=35,color=rust,marker='D',label='起点 |ψ| > 90°')
    ax.set(yticks=y,yticklabels=labels,xlim=(-3,109),ylim=(6,-.6),xlabel='0.5 s 航向绝对误差中位数（°）')
    ax.set_title('A    原始坐标下的自然朝向分组')
    ax.legend(loc='lower center',ncol=2,frameon=False,fontsize=9,columnspacing=.6,handletextpad=.3)
    b.set_title('B    两包之后的转向')
    b.grid(axis='x',color='#E5EEF1')
    names=['双侧都向零','真实侧向零','奇部为负','偶部预测对单侧','完整式预测对单侧']
    v=[p.both.sum(),(p.toward<0).sum(),(p.odd<0).sum(),(p.even*p.real_pair>0).sum(),(p.single*p.real_pair>0).sum()]
    b.barh(range(5),v,color=[rust,rust,navy,sea,sea],height=.52)
    for i,j in enumerate(v):
        b.text(j+3,i,str(j),va='center',weight='bold')
    b.set(yticks=range(5),yticklabels=names,xlim=(0,158),xticks=[0,50,100,150],
          xlabel='有效窗数（共 151 窗）',ylim=(4.6,-.7))
    fig.savefig(OUT/'direction.png',dpi=220,bbox_inches='tight')
    plt.close(fig)

def plot_scope(d):
    fig,(ax,b)=plt.subplots(1,2,figsize=(9.3,3.5),layout='constrained')
    t=read('case_trace')
    t=t[t.t<=.5]
    ax.set_title('A    静止记录中的航向变化')
    ax.grid(axis='y',color='#E5EEF1')
    ax.axhline(read('case').initial.iloc[0],color=navy,lw=1.6,ls='--',label='光学初值 168.8°')
    ax.axhline(90,color='#91A8B2',lw=1)
    angle=np.degrees(np.unwrap(np.radians(t.yaw_deg)))
    ax.plot(t.t,angle,color=rust,lw=1.6,label='原行 · 物理先验')
    ax.set(xlim=(0,.5),ylim=(0,1.04*max(angle)),yticks=[0,45,90,135,180],
           xlabel='起点后时间（s）',ylabel='连续展开的航向（°）')
    ax.legend(loc='center right',frameon=True,facecolor='white',edgecolor='none',fontsize=9)
    b.set_title('B    半秒水平位置初差放大倍数')
    q=d[(d.time==.5)&d.stable]
    b.axhline(1.,color=navy,lw=.8)
    b.axvline(1.,color=navy,lw=.8)
    b.scatter(q.fixed,q.full,s=12,alpha=.55,color=sea,linewidths=0)
    c=q[(q.device=='Batman')&(q.session=='2-3')&(q.start==1)].iloc[0]
    b.scatter(c.fixed,c.full,color=rust,s=42,marker='D')
    b.annotate('左图首窗',xy=(c.fixed,c.full),xytext=(-54,-19),textcoords='offset points',
               arrowprops=dict(arrowstyle='-',color=rust),color=rust,fontsize=9)
    b.set(xscale='log',yscale='log',xlabel='固定角子模型',ylabel='完整回放局部导数')
    b.grid(which='major',color='#E5EEF1')
    fig.savefig(OUT/'trajectory.png',dpi=220,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    summary=panel()
    p=pairs()
    a=dynamics()
    plot_paired(summary,p)
    plot_scope(a)
