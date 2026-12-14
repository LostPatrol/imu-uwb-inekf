"""Recalculate all comparisons offline, including the supplemental sensitivity runs."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
E = ROOT/'evidence'
ID = ['panel','site','name','start','dataset']
METRICS = ['joint','tight','loose','confirm','xy','yaw','early','at5','rate','yaw_ok','xy_ok']
SEED = 20261215


def read(folder,name):
    return pd.read_csv(ROOT.parent/('heading_'+folder)/'evidence'/(name+'.csv'),keep_default_na=False)


def save(df,name):
    df.to_csv(E/(name+'.csv'),index=False,float_format='%.11g')


def snapshot():
    old = read('scope','results')
    old = old[old.method.isin(['Twelve','GB4','GB4best','Kim4','Kim4best'])]
    save(old,'legacy')
    save(read('scope','motion')[ID+['yaw0']],'headings')
    wide = read('unified','starts').query("source=='None' and method in ['Unified','Frozen','AdaptiveQ']")
    ref = read('unified','no_cue_controls').query("method=='EE'")
    save(pd.concat([wide,ref])[['file','group','dataset','unit','method','joint','xy','yaw','confirm']],'wide')
    save(read('scope','tdoa')[['name','start','method','joint','yaw0']],'tdoa')
    save(read('scope','timing').query("panel=='main'")[ID+['count','cpu']],'timing')


def means(d):
    return d.groupby(['dataset','unit','method'])[METRICS].mean().groupby(level=[0,2]).mean()


def load_main():
    x = pd.concat([pd.read_csv(E/(f+'.csv')) for f in ['windows','simple','legacy']],ignore_index=True)
    extra = pd.read_csv(E/'selector.csv')
    x = pd.concat([x,extra[~extra.method.isin(['GG0','Commit5'])]],ignore_index=True)
    x['at5'] = x.at5.astype(float)
    x['unit'] = x.name
    assert not x.duplicated(ID+['method']).any()
    for mode in ['GG','EE']:
        q = x[x.method.isin([mode+t for t in ['0','30','60']])]
        assert q.groupby(ID).size().eq(3).all()
        r = q.groupby(ID+['unit'])[METRICS].mean().reset_index()
        x = pd.concat([x,r.assign(method=mode+'avg')],ignore_index=True)
    x = x.merge(pd.read_csv(E/'headings.csv'),on=ID,validate='many_to_one')
    x['wait_case'] = x.groupby(ID).wait.transform('max')
    return x


def paired(d,a,b,subset,key='joint'):
    t = d[d.method.isin([a,b])].pivot(index=['dataset','unit','site','start','name'],columns='method',values=key)
    assert t.notna().all().all()
    v = (t[a]-t[b]).groupby(level=[0,1]).mean()
    rng = np.random.default_rng(SEED)
    sim = np.mean([rng.choice(g.values,(20000,len(g)),replace=True).mean(1)
                   for _,g in v.groupby(level=0)],axis=0)
    lo,hi = np.quantile(sim,[.025,.975])
    return dict(subset=subset,metric=key,a=a,b=b,windows=len(t),units=len(v),sources=v.index.levels[0].size,
                delta=v.groupby(level=0).mean().mean(),lo=lo,hi=hi,
                positive=(v>1.e-9).sum(),negative=(v< -1.e-9).sum())


def main():
    if '--snapshot' in sys.argv:
        snapshot()
    x = load_main()
    d = x.query("panel=='main'").copy()
    assert d.groupby('method').size().eq(143).all()
    assert d.groupby(['dataset','unit']).ngroups==57
    assert d.groupby(ID).method.nunique().eq(d.method.nunique()).all()
    assert d.joint.between(0,1).all() and np.isfinite(d[['xy','yaw','confirm']]).all().all()
    assert d.yaw0.between(0,180).all()
    z = means(d)
    save(z.reset_index(),'by_dataset')
    result = z.groupby(level=1).mean().join(d.groupby('method').xy.agg(
        worst='max',median_raw='median',over1=lambda y:(y>1.).sum()))
    save(result.reset_index(),'scores')
    rows = [paired(d,'GG0',m,'main') for m in result.index if m!='GG0']
    for a,b in [('EE0','PrefixEE'),('PrefixEE','DiagEE'),('DiagEE','CellEE26'),
                ('GGavg','EEavg'),('GG30','EE30'),('GG60','EE60'),('Hard','Commit5'),
                ('RangePick','GB4'),('RangePick','Kim4'),('GGbest','GB4best')]:
        rows.append(paired(d,a,b,'main'))
    for b in ['Hard','EE0','Commit5','Single']:
        for metric in METRICS[1:]:
            rows.append(paired(d,'GG0',b,'main',metric))
    pieces = []
    for label,sub in [('zero',d[d.start==0]),('near',d[d.yaw0<=15]),('far',d[d.yaw0>15]),
                      ('wait',d[d.wait_case==True]),('skip',d[d.wait_case==False]),
                      *list(x[x.panel!='main'].groupby('panel'))]:
        pieces.append(means(sub).groupby(level=1).mean().reset_index().assign(subset=label))
        for b in ['EE0','Single','Commit5','PrefixGG','GB4']:
            rows.append(paired(sub,'GG0',b,label))
    save(pd.concat(pieces),'subsets')
    spans = []
    for arm in ['GG','EE']:
        grid = d[d.method.isin([arm+p for p in ['0','30','60']])]
        w = grid.groupby(ID+['unit']).joint.agg(['min','max']).reset_index()
        w['span'] = (w['max']-w['min']).round(10)
        spans.append(w.assign(method=arm))
    phase = pd.concat(spans)
    save(phase,'phase_span')
    rows.append(paired(phase,'GG','EE','main','span'))
    # Only diagnosis of influential runs, no trimming of primary evidence.
    for b in ['GB4','Kim4','PrefixGG','CellGG26']:
        ok = d[(d.method==b)&(d.xy<=1)][ID]
        rows.append(paired(d.merge(ok,on=ID),'GG0',b,'reference_xy_le1'))
    full = pd.read_csv(E/'wide.csv')
    full['site'] = full.group
    full['name'] = full.file
    full['start'] = 0
    for label,sub in full.groupby('group'):
        for b in ['Frozen','AdaptiveQ','EE']:
            if b in sub.method.values:
                rows.append(paired(sub,'Unified',b,label))
    save(full.groupby(['group','dataset','unit','method'])[['joint','confirm','xy','yaw']].mean().groupby(
        level=[0,1,3]).mean().groupby(level=[0,2]).mean().reset_index(),'wide_scores')
    save(pd.DataFrame(rows),'paired')
    timing = pd.read_csv(E/'selector.csv').dropna(subset=['work'])
    for col in ['changed','decided']:
        timing[col] = timing[col].astype(float)
    w = timing.groupby(['method','dataset','name'])[['work','changed','decided']].mean()
    save(w.groupby(level=[0,1]).mean().groupby(level=0).mean().reset_index(),'handoff')
    save(d[(d.xy>1)&(~d.method.str.endswith('avg'))][ID+['method','xy','yaw','joint']],'failures')
    t = pd.read_csv(E/'tdoa.csv')
    print(t.groupby(['name','method']).joint.mean().groupby(level=1).mean())
    print(pd.read_csv(E/'timing.csv').groupby('count').cpu.median())
    print(result[['joint','early','confirm','yaw','xy','over1']].round(4))


if __name__=='__main__':
    main()
