"""Rebuild all displayed tables from portable evidence. No raw measurement dependency."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'evidence'
def read(name):
    return pd.read_csv(OUT/(name+'.csv'))


def joined(stem):
    online = (read(stem+'_online') if stem!='external' else
              read('online').query("group in ['transition_3','indoor_3']"))
    return pd.concat([read(stem),read(stem+'_controls'),online],ignore_index=True)


def tallies(d):
    return d.groupby('method').agg(n=('xy','size'),median=('xy','median'),mean=('xy','mean'),
      worst=('xy','max'),over1=('xy',lambda a:(a>1.).sum()),over5=('xy',lambda a:(a>5.).sum()))


def primary():
    online = read('online').query("group not in ['transition_3','indoor_3']")
    d = pd.concat([read('primary'),read('velocity'),online],ignore_index=True)
    assert len(d)==548*4 and not d.duplicated(['file','method']).any()
    assert np.isfinite(d[['joint','xy','yaw','weak']]).all().all()
    assert d.groupby('file').method.nunique().eq(4).all()
    prior = ROOT.parent/'heading_unified/evidence'
    cold = pd.read_csv(prior/'starts.csv',keep_default_na=False)
    cold = cold.query("method=='Unified' and source=='None' and not restart")
    warm = pd.read_csv(prior/'paired.csv').query("method=='Unified'")
    ref = pd.concat([cold,warm]).set_index('file')
    test = d.query("method=='Base'").set_index('file').loc[ref.index]
    for col in ['joint','xy','yaw','confirm']:
        np.testing.assert_allclose(test[col],ref[col],atol=1e-7)
    rows = []
    rng = np.random.default_rng(20261214)
    for panel,df in [('all',d),('restart',d[d.restart]),('cold',d[~d.restart])]:
        for group,g in df.groupby('group'):
            stats = ['joint','xy','yaw','weak','xy_ok','yaw_ok','confirm']
            units = g.groupby(['method','dataset','unit','name'])[stats].mean().groupby(level=[0,1,2]).mean()
            means = units.groupby(level=[0,1]).mean().groupby(level=0).mean()
            for method,r in means.iterrows():
                delta = units.loc[method]-units.loc['Base']
                x = [a.joint.to_numpy() for _,a in delta.groupby(level=0)]
                lo,hi = np.nan,np.nan
                if min(map(len,x))>1:
                    samples = np.mean([rng.choice(v,(10000,len(v))).mean(1) for v in x],axis=0)
                    lo,hi = np.quantile(samples,[.025,.975])
                cohort = g[g.method==method]
                rows.append(dict(subset=panel,group=group,method=method,n=len(cohort),units=len(delta),
                    **r,delta=r.joint-means.loc['Base','joint'],lo=lo,hi=hi,
                    worst=cohort.xy.max(),over1=(cohort.xy>1).sum()))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/'summary.csv',index=False)
    print(summary.query("subset=='all'")[['group','method','joint','xy','delta','lo','hi','over1']].round(5).to_string(index=False))


def external():
    d = joined('external')
    d = pd.concat([d,read('development').query("group in ['transition_3','indoor_3']")])
    assert len(d)==86*12 and not d.duplicated(['file','method']).any()
    baseline = pd.read_csv(ROOT.parent/'heading_calibration/evidence/field.csv')
    old = baseline[(baseline.method=='Old')|((baseline.method=='Four')&baseline.cue.isna())]
    check = d.query('method=="Base"').merge(old,left_on=['group','start'],right_on=['site','start'],
                                           validate='one_to_one')
    assert len(check)==86
    np.testing.assert_allclose(check.joint_x,check.joint_y,atol=1.e-7)
    np.testing.assert_allclose(check.xy_x,check.xy_y,atol=1.e-7,equal_nan=True)
    groups = []
    for (site,restart,full),g in d.groupby(['group','restart',d.coverage==1]):
        keep = ['joint','xy_ok','yaw_ok','weak','coverage']
        table = tallies(g).join(g.groupby('method')[keep].mean())
        table['windows'] = g.groupby('method').size()
        groups.append(table.reset_index().assign(site=site,restart=restart,full=full))
    pd.concat(groups).to_csv(OUT/'sites.csv',index=False)
    c = joined('challenge')
    assert len(c)==34*2*7 and c.groupby('file').packets.nunique().eq(1).all()
    assert not c.duplicated(['file','method','policy']).any()
    rows = []
    for policy,g in c.groupby('policy'):
        table = tallies(g).join(g.groupby('method')[['outage','pos','head']].median())
        table = table.join(g.groupby('method')[['ok','joint']].mean())
        rows.append(table.reset_index().assign(policy=policy))
    pd.concat(rows).to_csv(OUT/'matched.csv',index=False)
    q = joined('qdrone').query('status=="scored"')
    assert not q.duplicated(['record','start','method']).any() and len(q)==74*7
    assert q.groupby(['record','start']).method.nunique().eq(7).all()
    rows = []
    for site,g in [('all',q),*q.groupby('site')]:
        summary = tallies(g).join(g.groupby('method').xy_ok.mean())
        summary['record_mean'] = g.groupby(['method','record']).xy.mean().groupby(level=0).mean()
        rows.append(summary.reset_index().assign(site=site))
    pd.concat(rows).to_csv(OUT/'outdoors.csv',index=False)


def auc(y,x):
    n = y.sum()
    return (rankdata(x)[y].mean()-.5*(n+1))/(len(y)-n) if 0<n<len(y) else np.nan


def warning():
    frames = []
    for stem in ['primary','external']:
        meta = read(stem).query('method=="Base"')[['file','group','dataset','unit','name','restart']]
        f = read(stem+'_future').merge(meta,on='file',validate='many_to_one')
        if stem=='primary':
            f = f.merge(read('yaw_uncertainty'),on=['file','t'],how='left',validate='one_to_one')
            assert f.total.notna().all()
        frames.append(f)
    d = pd.concat(frames,ignore_index=True)
    assert not d.duplicated(['file','t']).any()
    rows = []
    for site,g in d.groupby('dataset'):
        for task,outcome,threshold in [('yaw','yaw',15.),('xy','rmse',.2),('drift','rmse',1.)]:
            y = (g[outcome]>threshold).to_numpy()
            values = dict(packets=-g.packets,age=g.age,geometry=-g.geom,position=-g.pos,
                          heading=-g['head'],bias=-g.acc,gyrobias=-g.gyro,xy_sigma=g.sigma)
            if g.total.notna().all():
                values.update(yaw_sigma=g.within,spread=g.between,mixture=g.total)
            record = {key:auc(y,v) for key,v in values.items()}
            # Equal-time concordance removes the common trend with time since startup.
            time = g.t.to_numpy()
            trows = []
            for t in np.unique(time):
                m = time==t
                n = y[m].sum()
                if n>0 and n<m.sum():
                    trows.append({key:auc(y[m],v.to_numpy()[m]) for key,v in values.items()})
            same = {'time_'+k:v for k,v in pd.DataFrame(trows).mean().items()}
            rows.append(dict(dataset=site,task=task,n=len(y),positive=y.sum(),**record,**same))
    pd.DataFrame(rows).to_csv(OUT/'forecast.csv',index=False)


def phase():
    d = read('phase')
    assert len(d)==34*9 and d.groupby('file').method.nunique().eq(9).all()
    ref = joined('challenge').query("policy=='Single' and method in ['Base','ESKF','Recover']")
    paired = ref.merge(d,on=['file','method'],validate='one_to_one')
    assert len(paired)==102
    np.testing.assert_allclose(paired['all'],paired.joint,atol=1e-8)
    np.testing.assert_allclose(paired.all_rmse,paired.xy,atol=1e-8)
    np.testing.assert_allclose(d['all'],(3*d.early+12*d.loss+10*d['return'])/25,atol=1e-8)
    df = d.set_index(['file','method'])
    base = df.xs('Base',level=1)
    table = []
    for method,g in d.groupby('method'):
        delta = g.set_index('file')['return']-base['return']
        table.append(dict(method=method,**g.mean(numeric_only=True),wins=sum(delta>1e-8),
                          losses=sum(delta< -1e-8),ties=sum(abs(delta)<=1e-8)))
    pd.DataFrame(table).to_csv(OUT/'recovery.csv',index=False)
    # Repeated tags on a physical recording share a resampling unit.
    rng = np.random.default_rng(20261215)
    c = d.groupby(['unit','method'])['return'].mean().unstack()
    assert len(c)==32
    draws = rng.integers(0,len(c),(20000,len(c)))
    effects = []
    for baseline in ['Base','ESKF']:
        for name in c:
            delta = (c[name]-c[baseline]).to_numpy()
            lo,hi = np.quantile(delta[draws].mean(1),[.025,.975])
            effects.append(dict(method=name,reference=baseline,n=len(c),delta=delta.mean(),
                                lo=lo,hi=hi))
    pd.DataFrame(effects).to_csv(OUT/'effects.csv',index=False)


def transfer():
    d = read('replication')
    assert len(d)==16*4*3 and not d.duplicated(['file','links','length','method']).any()
    assert not set(d.unit).intersection(read('challenge').unit)
    assert d.groupby(['file','length','links']).method.nunique().eq(3).all()
    rng = np.random.default_rng(20261215)
    rows = []
    for (length,links),g in d.groupby(['length','links']):
        mat = g.pivot(index='unit',columns='method',values='joint')
        assert len(mat)==16
        for method in mat:
            v = g[g.method==method]
            delta = (mat[method]-mat.Base).to_numpy()
            lo,hi = np.quantile(rng.choice(delta,(20000,16)).mean(1),[.025,.975])
            rows.append(dict(length=length,links=links,method=method,n=len(v),
                             joint=v.joint.mean(),xy=v.xy.mean(),median=v.xy.median(),
                             xy_ok=v.xy_ok.mean(),yaw_ok=v.yaw_ok.mean(),
                             over1=(v.xy>1.).sum(),delta=delta.mean(),lo=lo,hi=hi,
                             wins=sum(delta>1e-8),losses=sum(delta< -1e-8)))
    pd.DataFrame(rows).to_csv(OUT/'transfer.csv',index=False)


if __name__=='__main__':
    warning()
    external()
    primary()
    phase()
    transfer()
