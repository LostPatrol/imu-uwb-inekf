"""No estimation dependencies. Recompute paired tables from compact evidence."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'evidence'
OLD = ROOT.parent/'heading_observability/evidence'
STATS = ['joint','xy','yaw','xy_ok','yaw_ok','xy95','yaw95','joint95','xy_sd','yaw_sd','logscore']
def read(stem,root=OUT):
    return pd.read_csv(root/(stem+'.csv'))


def checkpairs(d,ref,keys,cols):
    joined = d.merge(ref,on=keys,suffixes=['','_ref'],validate='one_to_one')
    assert len(joined)==len(ref)
    for x,y in cols.items():
        np.testing.assert_allclose(joined[x],joined[y+'_ref' if y in d else y],atol=1e-7,rtol=1e-8,
                                   equal_nan=True,err_msg=x)


def stats(g):
    s = g.groupby('method')
    fields = [k for k in STATS if k in g]
    table = s[fields].mean()
    table['n'] = s.size()
    table['units'] = s.unit.nunique()
    table['median'] = s.xy.median()
    table['worst'] = s.xy.max()
    table['over1'] = s.xy.agg(lambda x:(x>1).sum())
    if 'median_nse' in g:
        table['median_nse'] = s.median_nse.median()
    return table.reset_index()


def effects(df,label,rng):
    # Equal recording/session weight; all paired observations of one unit share a draw.
    vals = ['joint','xy','yaw','joint95','xy_ok','yaw_ok']
    pairs = df.groupby(['unit','method'])[vals].mean().unstack()
    assert not pairs.isna().any().any()
    idx = rng.integers(0,len(pairs),(20000,len(pairs)))
    ans = []
    for ref in ['GG','EE','GE']:
        if ref not in pairs.joint:
            continue
        for method in pairs.joint:
            if method==ref or (ref!='GG' and method!='Moment'):
                continue
            for k in vals:
                delta = (pairs[k][method]-pairs[k][ref]).to_numpy()
                lo,hi = np.quantile(delta[idx].mean(1),[.025,.975])
                ans.append(dict(panel=label,method=method,reference=ref,metric=k,n=len(delta),
                                delta=delta.mean(),lo=lo,hi=hi,up=sum(delta>1.e-8),
                                down=sum(delta< -1.e-8),ties=sum(abs(delta)<=1.e-8)))
    return ans


def stress_tables():
    rng = np.random.default_rng(20261215)
    dev = read('mechanism')
    cand = read('candidates')
    old = read('phase',OLD)
    ref = old[old.method.isin(['Base','ESKF','ResetOnly'])].replace(
        {'method':{'Base':'GG','ESKF':'EE','ResetOnly':'GE'}})
    checkpairs(dev,ref,['method','file'],{'joint':'return','xy':'return_rmse','yaw_ok':'return_yaw'})
    assert len(dev)==340 and len(cand)==408
    assert not cand.duplicated(['file','method']).any()
    stats(dev).to_csv(OUT/'reset_blocks.csv',index=False)
    choices = pd.concat([dev[dev.method.isin(['GG','EE'])],cand],ignore_index=True)
    stats(choices).to_csv(OUT/'development.csv',index=False)
    intervals = effects(dev,'swap',rng)+effects(choices,'first',rng)
    extra = read('repeat')
    old = read('replication',OLD).query("method!='Recover'").replace({'method':{'Base':'GG','ESKF':'EE'}})
    checkpairs(extra,old,['file','method','links','length'],{'joint':'joint','xy':'xy','yaw_ok':'yaw_ok'})
    stress = read('stress')
    assert len(extra)==16*4*4 and len(stress)==93*2*4
    assert set(stress.file)==set(read('new_units').file)
    assert not set(stress.unit).intersection(set(extra.unit)|set(dev.unit))
    for df in (stress,extra):
        assert not df.duplicated(['method','file','length','links']).any()
        assert np.isfinite(df[STATS]).all().all()
        assert df.groupby(['file','length','links']).method.nunique().eq(4).all()
    tables = []
    for label,d in [('repeat',extra),('fresh',stress)]:
        for (length,links),g in d.groupby(['length','links']):
            for tag,block in [('all',g),*g.groupby('group')]:
                key = f'{label}_{length}_{links}_{tag}'
                tables.append(stats(block).assign(panel=key))
                if block.unit.nunique()>1:
                    intervals += effects(block,key,rng)
    macro = stress.groupby(['length','links','dataset','method'])[STATS].mean()
    macro.to_csv(OUT/'by_source.csv')
    macro.groupby(level=[0,1,3]).mean().to_csv(OUT/'balanced.csv')
    pd.concat(tables).to_csv(OUT/'recovery.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'effects.csv',index=False)


def field_tables():
    full = read('natural')
    prior = read('primary',OLD).query("method=='Base'").assign(method='GG')
    older = read('external',OLD).query("method=='Base'").assign(method='GG')
    held = full[full.group.isin(older.group.unique())]
    checkpairs(held,older,['file','method'],{'joint':'joint','xy':'xy','yaw':'yaw'})
    active = full[~full.group.isin(older.group.unique())]
    assert not full.duplicated(['file','method']).any()
    ids = read('new_units').file
    checkpairs(active,prior[prior.file.isin(ids)],['file','method'],{'joint':'joint','xy':'xy','yaw':'yaw'})
    assert len(active)==548+2*93 and len(held)==86*3
    assert np.isfinite(active[STATS]).all().all()
    tables = []
    d = pd.concat([prior,active.query("method=='Moment'")])
    assert d.groupby('file').method.nunique().eq(2).all()
    for subset,cohort in [('all',d),('restart',d[d.restart]),('cold',d[~d.restart])]:
        for group,g in cohort.groupby('group'):
            fields = ['joint','xy','yaw','xy_ok','yaw_ok']
            per = g.groupby(['method','dataset','unit','name'])[fields].mean()
            per = per.groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean()
            avg = per.groupby(level=0).mean()
            avg['n'] = g.groupby('method').size()
            avg['worst'] = g.groupby('method').xy.max()
            avg['over1'] = g.groupby('method').xy.agg(lambda x:(x>1).sum())
            tables.append(avg.reset_index().assign(subset=subset,group=group))
    pd.concat(tables).to_csv(OUT/'ordinary.csv',index=False)
    check = []
    for group,g in active[active.file.isin(ids)].groupby('group'):
        check.append(stats(g).assign(panel=group))
    for group,g in held[held.restart&(held.coverage==1.)].groupby('group'):
        check.append(stats(g).assign(panel=group))
    q = read('outdoor')
    raw = pd.concat([read(f,OLD) for f in ['qdrone','qdrone_controls']])
    allq = pd.concat([q,raw[raw.method.isin(['Base','ESKF'])]]).query("status=='scored'")
    allq = allq.replace({'method':{'Base':'GG','ESKF':'EE'}}).assign(unit=lambda a:a.record)
    assert len(allq)==74*3 and allq.groupby(['record','start']).method.nunique().eq(3).all()
    for site,g in [('All',allq),*allq.groupby('site')]:
        check.append(stats(g).assign(panel='QDrone_'+site))
    pd.concat(check).to_csv(OUT/'sites.csv',index=False)


def sensitivity():
    # Post hoc. Full 93-unit results remain the primary comparison.
    from math import comb
    stress = read('stress')
    rows = []
    cuts = []
    for length,block in stress.groupby('length'):
        errors = block.pivot(index='unit',columns='method',values='xy')
        assert len(errors)==93 and block.coverage.eq(1.).all()
        for n in [0,1,2]:
            skip = errors.GG.nlargest(n).index
            cuts.append(dict(length=length,removed=n,excluded=' | '.join(skip),
                             **errors.drop(index=skip).mean().to_dict()))
        for ref in ['GG','EE','GE']:
            failures = errors[ref]>1.
            recovered = sum(failures&(errors.Moment<=1.))
            new = sum((~failures)&(errors.Moment>1.))
            total = new+recovered
            p = min(1.,2*sum(comb(total,j) for j in range(min(new,recovered)+1))/2**total)
            for k in ['joint','xy','joint95']:
                wide = block.pivot(index='unit',columns='method',values=k)
                delta = wide.Moment-wide[ref]
                loo = (delta.sum()-delta)/(len(delta)-1)
                rows.append(dict(length=length,reference=ref,metric=k,mean=delta.mean(),
                                 median=delta.median(),loo_min=loo.min(),loo_max=loo.max(),
                                 rescued_gt1=recovered,new_gt1=new,exact_p_gt1=p))
    pd.DataFrame(rows).to_csv(OUT/'sensitivity.csv',index=False)
    pd.DataFrame(cuts).to_csv(OUT/'extremes.csv',index=False)
    cross = read('cross')
    assert len(cross)==93*4 and cross.coverage.eq(1.).all()
    assert cross.groupby('unit').method.nunique().eq(4).all()
    checkpairs(cross,stress.query("length==10 and method in ['GG','Moment']"),
               ['method','file'],{k:k for k in STATS})
    s = stats(cross)
    extra = cross.groupby('method')[['using_GG','using_Moment','pre_last','sustained']].mean()
    s.merge(extra,on='method').to_csv(OUT/'timing.csv',index=False)
    rng = np.random.default_rng(20261215)
    timing = effects(cross,'posthoc',rng)
    pd.DataFrame(timing).to_csv(OUT/'timing_effects.csv',index=False)
    # Equally split the interaction. The two donors use the same horizontal frame
    # and wrapped angle. The cross pairs are diagnostics, never filter outputs.
    g = cross.set_index(['unit','method'])
    gg = g.xs('GG',level='method')
    mm = g.xs('Moment',level='method')
    benefit = mm.using_Moment-gg.using_GG
    location = .5*((mm.using_GG-gg.using_GG)+(mm.using_Moment-gg.using_Moment))
    idx = rng.integers(0,len(gg),(20000,len(gg)))
    table = []
    for key,series in [('total',benefit),('error',location),('spread',benefit-location)]:
        lo,hi = np.quantile(series.to_numpy()[idx].mean(1),[.025,.975])
        table.append(dict(term=key,delta=series.mean(),lo=lo,hi=hi))
    pd.DataFrame(table).to_csv(OUT/'decomposition.csv',index=False)


def trigger_tables():
    old = read('replication',OLD).query("method=='Recover'")
    checkpairs(read('trigger_check'),old,['method','file','length','links'],
               {'joint':'joint','xy':'xy','yaw_ok':'yaw_ok'})
    d = read('online')
    ids = set(read('new_units').file)
    full = read('natural')
    ordinary = full[full.file.isin(ids)].assign(length=0,links=-1)
    base = pd.concat([ordinary,read('stress')],ignore_index=True)
    assert len(d)==93*2*3 and set(d.file)==ids
    assert not d.duplicated(['length','file','method']).any()
    assert d.coverage.eq(1.).all() and np.isfinite(d[STATS]).all().all()
    rows = []
    pairs = []
    rng = np.random.default_rng(20261215)
    for length,g in pd.concat([base,d]).groupby('length'):
        assert g.groupby('method').unit.nunique().eq(93).all()
        rows.append(stats(g).assign(length=length))
        for key in ['joint','xy','joint95']:
            wide = g.pivot(index='unit',columns='method',values=key)
            assert wide.notna().all().all()
            idx = rng.integers(0,len(wide),(20000,len(wide)))
            for ref in ['GG','EE','Moment','Recover']:
                delta = (wide.Adaptive-wide[ref]).to_numpy()
                lo,hi = np.quantile(delta[idx].mean(1),[.025,.975])
                pairs.append(dict(length=length,metric=key,reference=ref,
                                  delta=delta.mean(),lo=lo,hi=hi))
    pd.concat(rows).to_csv(OUT/'trigger.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'trigger_effects.csv',index=False)


if __name__=='__main__':
    stress_tables()
    field_tables()
    sensitivity()
    trigger_tables()
    print('All fixed roster, old controls and timestamp checks passed.')
