"""Consistency tests and report figures from only committed CSV tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
E = HERE/'evidence'
FIG = HERE.parents[2]/'tex/capture_audit'
FIG.mkdir(exist_ok=True,parents=True)
navy,sea,red,grey = '#18384C','#027B74','#B3481C','#577185'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
                     'axes.unicode_minus':False,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy})

def read(name):
    return pd.read_csv(E/(name+'.csv'))

def tests():
    saved = []
    for name in ['native','common','factor','middle']:
        d = read(name)
        assert len(d)==dict(native=192,common=192,factor=96,middle=60)[name]
        assert not d.failed.any() and np.isfinite(d[['yaw_deg','position','log_z','log_all']]).all().all()
        assert d.events.eq(d.key.map(read('data').set_index('key').events)).all()
        if name in ('factor','middle'):
            continue
        u = d.pivot(index=['key','offset'],columns=['method','frame'],values=['yaw_deg','position'])
        assert (abs(u.yaw_deg.E[0]-u.yaw_deg.E[180])<1.e-7).all()
        for subset,q in [('all',u),('bounded',u[u.position.max(axis=1)<10])]:
            w0,w1 = (q.yaw_deg.I[f]<q.yaw_deg.E[f] for f in [0,180])
            saved.append(dict(policy=name,subset=subset,n=len(q),wins_0=sum(w0),wins_180=sum(w1),
                              lost=sum(w0&~w1),gained=sum(~w0&w1)))
    print(pd.DataFrame(saved))
    pd.DataFrame(saved).to_csv(E/'ranks.csv',index=False)
    fac = read('factor')
    agree = fac[fac.row==1].groupby(['key','prior','offset','gate']).yaw_deg.agg(np.ptp)
    assert agree.max()<1.e-7
    m = read('mechanism')
    assert len(m)==820
    print('Paired first two accepted by both frames')
    print((m.plus_valid&m.minus_valid).groupby(m.method).sum())
    assert m.name.nunique()==41
    x = m[m.method=='physical']
    assert x.plus_valid.all() and x.minus_valid.all()
    print('negative pair count', (x.static<0).sum(),(x.odd_pair<0).sum())
    print('pair error',abs(x.linear-x.odd_pair).median(),abs(x.linear-x.odd_pair).max())
    assert read('conjugacy').max_delta.max()<1.e-8
    a = read('ledger')
    n = read('native')
    n = n[(n.method=='I')&n.offset.isin([0,180])].sort_values(['key','offset','frame'])
    for t in [.1,.5,1,2,5]:
        l = a[(a.time==t)&(~a.transport)].sort_values(['name','offset','frame'])
        np.testing.assert_allclose(l.axis,n['axis_'+str(t)],atol=1.e-6,rtol=0)
    b = read('panel')
    assert len(b)==8200 and b.closure.max()<1.e-8
    assert b[b.transport]['shift'].eq(0).all()
    assert abs(b[['initial','shift','prop','imu','remainder']].sum(axis=1)-b.total).max()<1.e-5
    keys = ['name','beta','prior','transport','time']
    cols = ['initial','shift','prop','imu','remainder','total']
    left = b[b.beta>0].set_index(keys)
    right = b[b.beta<0].assign(beta=lambda x:-x.beta).set_index(keys)
    odd = ((left[cols]-right[cols])/2).reset_index()
    for (p,c,t),v in odd.groupby(['prior','transport','time']):
        if c and p=='native':
            continue
        z = m[m.method==('transport' if c else p)].sort_values(['name','beta'])
        np.testing.assert_allclose(v.sort_values(['name','beta']).total,z['odd'+str(t)],atol=1.e-6,rtol=0)
    med = odd.groupby(['prior','transport','time'])[cols].median().reset_index()
    med.to_csv(E/'terms.csv',index=False,float_format='%.10g')
    print('cross row max mismatch',b.closure.max())
    t = read('published')
    q = read('native').query('frame==0 & offset==180')
    d = q.merge(t,on=['key','method','offset'])
    assert len(d)==6 and abs(d.yaw_rad_x-d.yaw_rad_y).max()<1.e-6
    assert len(read('information'))==410
    return med

def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis='y',color='#dde7eb',linewidth=.7)
    ax.set_axisbelow(True)

def ranks():
    n = read('native')
    v = pd.concat([n[(n.method=='I')&n.offset.isin([0,180])],read('middle')])
    fig,(a,b) = plt.subplots(1,2,figsize=(10.6,3.8),layout='constrained')
    for ax in [a,b]:
        style(ax)
        ax.set_ylim(0,183)
        ax.set_yticks([0,45,90,135,180])
    a.set_title('全程航向 RMSE（°） ·  逐角度三条记录中位数',loc='left',fontsize=11,color=navy)
    for method,frame,label,col in [('I',0,'InEKF 原基',sea),('E',0,'ESKF 两基',grey),('I',180,'InEKF 半圈',red)]:
        g = n[(n.method==method)&(n.frame==frame)].groupby('offset').yaw_deg.median()
        a.plot(g.index,g,'o-',ms=4,color=col,label=label)
    a.set_xticks(range(0,340,45))
    a.set_xlabel('原程序的初始扰动（°）')
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.19),frameon=False,ncol=3,fontsize=9,columnspacing=1.)
    b.set_title('改变世界基 · 每个点对应一次全程回放',loc='left',fontsize=11,color=navy)
    for off,col in [(0,sea),(180,red)]:
        w = v[v.offset==off].assign(phi=lambda d: (d.frame+180)%360-180)
        b.scatter(w.phi,w.yaw_deg,color=col,alpha=.5,s=19)
        g = w.groupby('phi').yaw_deg.median()
        b.plot(g.index,g,color=col,label=f'附加 {off}°')
    b.set_xticks(range(-180,151,60))
    b.set_xlabel('世界基旋转角（°）')
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=2,frameon=False,fontsize=9)
    fig.savefig(FIG/'ranking.png',dpi=195)
    plt.close(fig)

def evidence():
    m = read('mechanism').query('method=="physical"')
    s = read('stability')
    fig,(a,b) = plt.subplots(1,2,figsize=(10.5,3.45),layout='constrained')
    for ax in [a,b]:
        style(ax)
    a.set_title('首两包 · 旋转成对响应的幅度（°）',loc='left',fontsize=11,color=navy)
    a.set_xscale('log')
    a.set_yscale('log')
    a.plot([1.e-7,30],[1.e-7,30],ls='--',color=grey,lw=1)
    for mask,col,lab in [(m.odd_pair<0,sea,'方向相符'),(m.odd_pair>=0,red,'方向相反')]:
        a.scatter(abs(m.linear[mask]),abs(m.odd_pair[mask]),color=col,s=16,alpha=.63,label=lab)
    a.set_xlabel('仿射公式预测')
    a.set_ylabel('三维有传播回放')
    a.legend(frameon=False,loc='upper left',fontsize=9)
    b.set_title('固定姿态 · 位置误差的放大倍数',loc='left',fontsize=11,color=navy)
    b.set_yscale('log')
    b.axhline(1,color=grey,lw=1,ls='--')
    b.vlines(s.beta,s.min_sv,s.max_sv,color=grey,alpha=.2,lw=2)
    for col,color,label in [('max_sv',red,'最大奇异值'),('min_sv',sea,'最小奇异值')]:
        g = s.groupby('beta')[col].median()
        b.plot(g.index,g,'o-',ms=4,color=color,label=label)
    b.set_xticks(range(0,181,30))
    b.set_xlabel('梯度的旋转失配（°）')
    b.legend(frameon=False,loc='upper left',fontsize=9)
    fig.savefig(FIG/'diagnostics.png',dpi=195)
    plt.close(fig)

if __name__=='__main__':
    tests()
    ranks()
    evidence()
