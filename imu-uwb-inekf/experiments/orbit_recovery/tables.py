"""Build all headline and paired comparisons from archived second-by-second evidence."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent/'evidence'
LIMIT = np.log(1200.)
METRICS = ['err','err2','J','fail','big','att','speed','yaw','after']
OTHER = ['winfix','winharm','fix','hbad','hlarge','hmetre','reduce']


def write(name,x):
    x.to_csv(OUT/(name+'.csv'),float_format='%.10g',index=False)


def load():
    df = pd.read_csv(OUT/'decisions.csv.gz')
    ix = ['arm','record','t']
    df['phase'] = np.where(df.t<30,'first','later')
    full = df.query('mode=="finite"').copy()
    cases = pd.read_csv(OUT/'exclusion.csv')
    for k in (1,2,3):
        sel = cases[cases.scale==k][ix+['margin']]
        full = full.merge(sel.rename(columns={'margin':'m'+str(k)}),how='left',on=ix,validate='1:1')
    assert not (full.score.isna()).any()
    reset = pd.read_csv(OUT/'restart.csv')
    assert len(reset)==full.active.sum()
    full = full.merge(reset.drop(columns='score'),on=ix,how='left',validate='1:1')
    strong = (full.score>LIMIT)&(full.history>LIMIT)&(full.zero>LIMIT)
    refresh = df[df['mode']=='refresh'].copy()
    cols = ix+['active']
    def locked(paths,name,gates):
        result = paths[df.columns].copy()
        flags = gates[cols].rename(columns={'active':'trigger'})
        result = result.merge(flags,on=ix,how='left',validate='1:1')
        result['active'] = result.pop('trigger')
        result['mode'] = name
        return result
    methods = [df,locked(refresh,'refresh_at_finite',full),locked(full,'finite_at_refresh',refresh)]
    for name,test in [('always',full.score.notna()),('zero',full.score>0),('single',full.score>np.log(20.)),
                      ('displaced',(full.score>LIMIT)&(full['shift']>.2)),('cert',full.m2>1.e-7),
                      ('both',(full.m2>1.e-7)&(full.score>LIMIT)),('reset',strong),
                      ('unique',strong&(full.local>LIMIT))]:
        part = full[df.columns].copy()
        part['mode'],part['active'] = name,test.astype(int)
        methods.append(part)
    d = pd.concat(methods,ignore_index=True)
    bank = df[df['mode']=='bank'][ix+METRICS].rename(columns=lambda k:'base_'+k if k in METRICS else k)
    d = d.merge(bank,on=ix,how='left',validate='m:1')
    for col in METRICS:
        d[col] = np.where(d.active,d[col],d['base_'+col])
    for col in ['winfix','winharm','fix','reduce']:
        d[col] *= d.active
    d['flag'] = d.active*d.now
    d['truth'] = d.hh*d.now
    d['hit'] = d.flag*d.hh
    d['sure'] = d.flag*(d.all_gain>1.e-10)
    d['next'] = d.active*d.hbad
    d['alerts'] = d.active
    assert (d.fail-d.base_fail==d.winharm-d.winfix).all()
    return d,full


def summaries(d):
    ix = ['phase','arm','mode','source','unit','record','name']
    raw = METRICS+OTHER+['n','nv','now','flag','truth','hit','sure','next','alerts']
    rec = d.groupby(ix,as_index=False)[raw].sum()
    for col in METRICS:
        rec['m_'+col] = rec[col]/(rec.nv if col=='speed' else rec.n)
    rec['m_err2'] = np.sqrt(rec.m_err2)
    values = ['m_'+c for c in METRICS]
    unit = rec.groupby(ix[:5],as_index=False)[values].mean()
    src = unit.groupby(ix[:4],as_index=False)[values].mean()
    grand = src.groupby(ix[:3],as_index=False)[values].mean().assign(source='ALL')
    totals = pd.concat([rec.groupby(ix[:4],as_index=False)[raw].sum(),
                        rec.groupby(ix[:3],as_index=False)[raw].sum().assign(source='ALL')])
    table = pd.concat([src,grand]).merge(totals,on=ix[:4])
    write('results',table)
    write('records',rec)
    base = unit[unit['mode']=='bank'].drop(columns='mode')
    paired = unit.merge(base,on=['phase','arm','source','unit'],suffixes=('','_0'))
    rows = []
    for (phase,arm,mode),g in paired.groupby(ix[:3]):
        for k in values:
            delta = g[k]-g[k+'_0']
            mean = delta.groupby(g.source).mean()
            N = g.source.map(g.source.value_counts())
            # Preserve equal weights for the sources when a single unit is omitted.
            loo = mean.mean()+(g.source.map(mean)-delta)/(len(mean)*(N-1))
            rows.append(dict(phase=phase,arm=arm,mode=mode,metric=k[2:],delta=mean.mean(),
                             lower=loo.min(),upper=loo.max(),neg=(delta<-1.e-10).sum(),
                             pos=(delta>1.e-10).sum(),units=len(g)))
    write('paired',pd.DataFrame(rows))


def diagnostic(full):
    d = full.query('now==1').copy()
    rows = []
    for (arm,phase),g in d.groupby(['arm','phase']):
        for name,s in [('ALL',g),*g.groupby('source')]:
            for label,test in [('score',s.score>LIMIT),('shift',s['shift']>.2),
                               ('both',(s.score>LIMIT)&(s['shift']>.2)),
                               *[(f'geometry{k}',s[f'm{k}']>1.e-7) for k in (1,2,3)]]:
                q = s[test]
                rows.append(dict(arm=arm,phase=phase,source=name,test=label,n=len(s),truth=s.hh.sum(),
                                 count=len(q),hit=q.hh.sum(),records=q.record.nunique(),units=q.unit.nunique(),
                                 false_records=q[q.hh==0].record.nunique(),gain=(q.all_gain>1.e-10).sum(),
                                 ratio=(q.hh.mean() if len(q) else np.nan)))
    write('detection',pd.DataFrame(rows))
    rows = []
    for src,s in full.query('arm=="GG" and seed_ok==1').groupby('source'):
        vals = ['amp','seed_err','seed_att','seed_speed']
        rows.append(dict(source=src,n=len(s),**s[vals].median().to_dict(),
                         **{'rho_'+c:s.amp.corr(s[c],method='spearman') for c in vals[1:]}))
    write('leverage',pd.DataFrame(rows))


if __name__=='__main__':
    d,full = load()
    summaries(d)
    diagnostic(full)
