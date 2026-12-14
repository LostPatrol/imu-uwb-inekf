"""Independent matrix-exponential check, recording-level resampling and report figure."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import expm_frechet, block_diag
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
E = ROOT/'evidence'
T = ROOT.parents[2]/'tex/reset_audit'
T.mkdir(parents=True,exist_ok=True)
J = np.array([[0.,-1.],[1.,0.]])


def wedge(a,x):
    d = np.zeros((3,3))
    d[:2,:2],d[:2,2] = J*a,x
    return d


def verify():
    """Differentiate both representations of the same physical SE(2) increment."""
    rng = np.random.default_rng(127)
    errors = []
    for i in range(2000):
        p,u,g = rng.normal(size=(3,2))
        turn = rng.uniform(-np.pi,np.pi)
        R = np.cos(turn)*np.eye(2)+np.sin(turn)*J
        # X exp(theta, R' u) versus exp(theta, u - theta Jp) X.
        X = np.eye(3)
        X[:2,:2],X[:2,2] = R,p
        left = X@expm_frechet(wedge(0,R.T@u),wedge(1,np.zeros(2)),compute_expm=False)
        right = expm_frechet(wedge(0,u),wedge(1,-J@p),compute_expm=False)@X
        b = .5*J@u
        C = rng.normal(size=(2,2))
        C = C@C.T + .1*np.eye(2)
        s2,W = rng.uniform(.01,4.,size=2)
        D = np.eye(3)
        D[1:,0] = left[:2,2]
        P = D@block_diag(s2,C)@D.T
        h = np.r_[0.,g]
        v = P@h
        reduced = P - np.outer(v,v)/(W+h@v)
        directional = np.linalg.inv(P)[0,0] - 1/s2
        marginal = 1/reduced[0,0] - 1/s2
        errors.append([np.max(abs(left[:2,2]-b)),np.max(abs(right[:2,2]-b)),
                       abs(directional-b@np.linalg.solve(C,b)),
                       abs(marginal-(g@b)**2/(W+g@C@g))])
    err = np.max(errors,axis=0)
    assert np.max(err)<1e-9
    pd.DataFrame([dict(n=len(errors),left=err[0],right=err[1],directional=err[2],
                       marginal=err[3])]).to_csv(E/'checks.csv',index=False)
    print('Maximum absolute errors',err)


def contrast(a,b,rule):
    x = np.asarray(a-b)
    boot = np.random.default_rng(42).choice(x,(20000,len(x)))
    lo,hi = np.quantile(rule(boot,axis=1),[.025,.975])
    return dict(n=len(x),positive=(x>0).sum(),delta=rule(x),low=lo,high=hi)


def report():
    read = lambda name: pd.read_csv(E/(name+'.csv'))
    static = read('static')
    rest = static[static.rest]
    clocks = read('clocks')
    assert set(static.name)==set(clocks.name) and len(static)==79
    assert clocks.extra.sum()==0
    assert np.max(abs(static.ref11-static.ref7))<1e-5
    assert static[['zero_EE','zero_batch']].abs().max().max()<1e-8
    dyn = read('dynamic').merge(rest[['name']])
    samp = read('sensitivity').merge(rest[['name']])
    f = read('flights')
    assert len(f)==63 and f[f.method=='Batch'].order_max.max()<1e-5
    rows = []
    for sy,g in dyn.groupby('sy'):
        a = g.pivot(index='name',columns='model',values='error').abs()
        b = samp[np.isclose(samp.sy,sy)&(samp.draw>0)].copy()
        assert len(b)==len(rest)*16*3
        b['error'] = b.error.abs()
        d = b.groupby(['name','model']).error.mean().unstack()
        d['Hold'] = b.assign(hold=b.carry.abs()).groupby('name').hold.mean()
        if np.isclose(sy,1.):
            aligned, perturbed = a, d
        for case,t,rule in [('aligned_median',a,np.median),('aligned',a,np.mean),('perturbed',d,np.mean)]:
            for label in t.columns:
                if label=='GG':
                    continue
                rows.append(dict(case=case,sy=sy,reference=label,GG=rule(t.GG),other=rule(t[label]),
                                 **contrast(t.GG,t[label],rule)))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    pd.DataFrame(rows).to_csv(E/'pairs.csv',index=False)
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'text.color':'#193a50',
                         'axes.labelcolor':'#193a50','axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,2,figsize=(9,3.55),layout='constrained')
    for j,case in enumerate(['初值对准真值','初值按先验扰动']):
        data = aligned if j==0 else perturbed
        xy = data[['GX','GG']].to_numpy()
        bound = 50 if j==0 else 90
        ax[j].plot([0,bound],[0,bound],ls='--',color='#728597',lw=1.)
        ax[j].scatter(*xy.T,s=22,c=np.where(xy[:,1]>xy[:,0],'#087d7b','#c65b28'),alpha=.78)
        ax[j].set(xlim=(0,bound),ylim=(0,bound),xlabel='去耦合 GX 的误差（°）',ylabel='完整重置 GG 的误差（°）')
        ax[j].set_title(case+'   ·   GX 改善 '+str((xy[:,1]>xy[:,0]).sum())+' / '+str(len(xy)),fontsize=11)
        ax[j].grid(alpha=.13)
    fig.savefig(T/'pairs.png',dpi=210)
    plt.close(fig)


if __name__=='__main__':
    verify()
    report()
