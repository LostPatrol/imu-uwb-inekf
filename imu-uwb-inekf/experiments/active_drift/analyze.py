"""Rebuild comparisons and layout-paired sensitivity from archived draws."""
import simulation as sim
from geometry import *
from scipy.stats import spearmanr


def summarize(closed):
    sim.configure(closed)
    suffix = '_closed' if closed else ''
    plans = pd.read_csv(OUT/f'plans{suffix}.csv').set_index('act')
    data = pd.read_csv(OUT/f'draws{suffix}.csv.gz')
    assert plans.gap.max()<1.e-9
    rows = []
    for scene,frame in plans.groupby('scene'):
        sel = sim.policies(frame)
        sub = data[data.scene==scene]
        assert set(sel.values())==set(sub.act)
        for (act,noise,method),f in sub.groupby(['act','noise','method']):
            assert len(f)==sim.COUNT and f.seed.nunique()==sim.COUNT
            M = f[[f'e{i}' for i in range(12)]].to_numpy().reshape(-1,4)
            h = M/np.sqrt(len(f))
            worst,u = trust(h[:,0],h[:,1:])
            e = np.linalg.norm((M[:,0]+M[:,1:]@u).reshape(-1,3),axis=1)
            assert abs(np.sqrt(np.mean(e**2))-worst)<1.e-9
            avg = np.sqrt(h[:,0]@h[:,0]+np.sum(h[:,1:]**2)/3)
            for policy,key in sel.items():
                if key!=act: continue
                rows.append(dict(task='closed' if closed else 'main',scene=scene,layout=scene[1],
                    prior=scene[-1],act=act,noise=noise,method=method,policy=policy,
                    worst=worst,avg=avg,base=np.linalg.norm(h[:,0]),p95=np.quantile(e,.95),
                    start=np.sqrt(np.mean(f.p5**2)),angle=f.angle.median(),
                    predicted=frame.loc[act,'Robust'],ux=u[0],uy=u[1],uz=u[2]))
    df = pd.DataFrame(rows)
    assert len(rows)==len(sel)*24*4
    tab = df.groupby(['prior','noise','method','policy'])[['worst','avg','base','p95','start','angle','predicted']].mean()
    print(tab.reset_index().query("method=='InEKF' and noise=='white'").round(4).to_string(index=False))
    print('different from robust')
    print(df.query("method=='InEKF' and noise=='white'").pivot(index='scene',columns='policy',values='act').to_string())
    return df


def contrast(df):
    rows = []
    for (task,prior,noise),f in df.groupby(['task','prior','noise']):
        r = f.pivot(index='scene',columns=['method','policy'],values='worst')
        for m,p in r.columns:
            for mm in sorted({m,'InEKF'}):
                pp = 'Robust'
                a,b = r[mm,pp],r[m,p]
                diff = a-b
                blocks = diff.groupby(diff.index.str[1]).mean().values
                means = np.delete(np.broadcast_to(blocks,(4,4)).ravel(),[0,5,10,15]).reshape(4,3).mean(1)
                rows.append(dict(task=task,prior=prior,noise=noise,method=m,policy=p,base=mm,
                      delta=diff.mean(),wins=(diff < -1.e-9).sum(),losses=(diff>1.e-9).sum(),
                      ties=(abs(diff)<=1.e-9).sum(),min_leave=means.min(),max_leave=means.max()))
    return pd.DataFrame(rows)


def measured():
    f = pd.read_csv(OUT/'real.csv')
    assert len(f)==158
    f['layout'] = f.name.str[5]
    rows = []
    for key,h in f.groupby('method'):
        print(key,h[['err','start','angle','robust']].quantile([.5,.95,1]))
        for name in ['now','gyro','bias','nom','robust']:
            def rho(sub):
                return spearmanr(sub[name],sub.err).statistic
            leave = [rho(h[h.layout!=k]) for k in '1234']
            rows.append(dict(method=key,score=name,all=rho(h),leave_min=min(leave),leave_max=max(leave),
                median=h[name].median(),auto=rho(h[~h.name.str.contains('manual')]),
                manual=rho(h[h.name.str.contains('manual')])))
    m = pd.DataFrame(rows)
    print(m.round(4).to_string(index=False))
    m.to_csv(OUT/'correlation.csv',index=False)
    e = f.pivot(index='name',columns='method',values='err')
    diff = e.InEKF-e.ESKF
    print('InEKF-ESKF',diff.describe(),(diff<0).sum())


if __name__=='__main__':
    import sys
    measured()
    df = pd.concat([summarize(x) for x in ([False] if '--main' in sys.argv else [False,True])])
    df.to_csv(OUT/'scores.csv',index=False,float_format='%.12g')
    contrast(df).to_csv(OUT/'paired.csv',index=False,float_format='%.12g')
    print(df.query("policy=='Robust'").groupby(['task','prior','noise','method'])[['worst','avg','base','p95']].mean().round(4))
