"""Archive fixed-sequence evaluations and bootstrap paired complete units."""
import sys
from scipy.stats import rankdata
from dataflow import CACHE, OUT, np, pd, read

GROUPS = ['B_G_L_W_fast_slow','weak_strong','R_H_X_U','S_narrow_short_long','contrast_rate_swap','match']
SELECT = ['rms_xy','rms_h','bad','after','gain','J','rms_fixed','rms_xyproj','spread','prob10','prob30']
COUNTS = ['n','baseBad','bad','rescue','create','move','move0','supportOK','improved','hit0','after']
SEED = 15122026


def save(data,file):
    pd.DataFrame(data).to_csv(OUT/(file+'.csv'),index=False,float_format='%.11g')


def records():
    df = pd.concat([pd.read_csv(OUT/f'records_{name}.csv') for name in GROUPS])
    assert not df.duplicated(['name','arm','start','hz','method']).any()
    return df


def strata(df):
    local = df.assign(stratum=df.protocol)
    util = df[df.source=='UTIL'].assign(stratum='UTIL')
    return pd.concat([local,util],ignore_index=True)


def detection():
    # Pooled pointwise discrimination. Cluster-aware paired metrics are computed separately.
    rows = []
    signals = ['h0','h','hz','step','gain','spread0','std','dev','dot','xy0','xy','xyproj']
    from bank import read as snapshot, JOBS
    # Complete the first second of the baseline detector with the actual
    # earlier packets (the 20 Hz diagnostic arrays themselves start at 5 s).
    past = {}
    for i in range(len(JOBS)):
        d = snapshot(i)
        k = np.arange(440,540,5)
        a,b = (np.searchsorted(d.idx,u,side='right') for u in (k-100,k))
        keep = read(i,'ref').ok[:20]
        for arm in ['GG','EE']:
            x = getattr(d,arm+'innov')
            r,v = x[:,:,0],x[:,:,1]
            cum = np.c_[np.zeros(4),np.cumsum(np.log1p(.25*r*r/v),axis=1)]
            winner = getattr(read(i,'B'),arm)[:,:20,4].argmin(0)
            past[d.name,arm] = ((cum[winner,b]-cum[winner,a])/np.maximum(1,b-a))[keep]
    for group in (GROUPS[0],GROUPS[2]):
        meta = pd.read_csv(CACHE/f'index_{group}.csv')
        z = np.load(CACHE/f'values_{group}.npy')
        assert meta.n.sum()==len(z)
        for row,offset in zip(meta.itertuples(),np.r_[0,np.cumsum(meta.n.to_numpy())[:-1]]):
            if row.start==5:
                dev = past[row.name,row.arm]
                z[offset:offset+len(dev),7] = dev
        df = pd.concat([meta.iloc[np.repeat(np.arange(len(meta)),meta.n)].reset_index(drop=True),
                        pd.DataFrame(z,columns=signals)],axis=1)
        mask = df.method.isin(['R','G','H','X','L'])&(df.start==5)
        if not mask.any():
            continue
        for (site,arm,method),d in strata(df[mask]).groupby(['stratum','arm','method']):
            y = d.h0.to_numpy()>.2
            for name in (['step','spread0','std','dev'] if method=='R' else ['step']):
                signal = d[name].to_numpy()
                s = np.where(signal<=1.e-6,0.,signal)
                count = y.sum()
                auc = (rankdata(s)[y].mean()-(count+1)/2)/(len(y)-count)
                order = np.argsort(-s)
                end = np.flatnonzero(np.r_[np.diff(s[order])!=0,True])
                tp = np.cumsum(y[order])[end]
                ap = np.sum(np.diff(np.r_[0,tp])*tp/(end+1))/count
                # A distance alarm is illustrative, not a fitted decision boundary.
                alert = s>.05 if name=='step' else np.zeros(len(y),bool)
                rows.append(dict(stratum=site,arm=arm,signal=method if name=='step' else name,
                                 n=len(y),positive=count,auc=auc,ap=ap,
                                 alerts=alert.sum(),trueAlerts=(alert&y).sum(),
                                 remain=np.where(alert,d.hz>.2,y).sum() if name=='step' else np.nan,
                                 allImprove=((d.gain>1.e-10)&alert).sum() if name=='step' else np.nan,
                                 correctDirection=((d.gain+d.step**2>1.e-10)&alert).sum() if name=='step' else np.nan))
    save(rows,'detection')


def counts(df):
    pts = df.copy()
    for col in COUNTS[1:]:
        pts[col] = np.rint(pts[col]*pts.n).astype(int)
    out = pts.groupby(['start','hz','arm','method'])[COUNTS].sum()
    assert (out.baseBad-out.rescue+out.create==out.bad).all()
    save(out.reset_index(),'counts')


def summarize(df):
    df = strata(df.query('hz==20'))
    group = ['stratum','start','arm','method']
    unit = df.groupby(group+['unit'])[SELECT].mean()
    save(unit.groupby(group).mean().reset_index(),'results')
    contrasts = [(m,'B') for m in ['R','X','G','H','L','U','S','narrow','contrast','rate','short','long']]
    contrasts.extend([('G','L'),('H','R'),('R','S'),('R','narrow'),('R','U'),('R','swap'),('R','contrast'),
                      ('R','match'),('match','B')])
    paired = []
    rng = np.random.default_rng(SEED)
    for (site,start),f in unit.groupby(group[:2]):
        frame = f.droplevel(group[:2])
        mats = {(a,m):r.droplevel(['arm','method']).sort_index()
                for (a,m),r in frame.groupby(['arm','method'])}
        n = len(mats['GG','B'])
        sample = rng.integers(n,size=(10000,n))
        # Equivalent to resampling complete units, reused for all paired outcomes.
        weights = np.array([np.bincount(row,minlength=n)/n for row in sample])
        for method,ref in contrasts:
            changes = {a:mats[a,method]-mats[a,ref] for a in ('GG','EE')}
            if method=='R' and ref=='B':
                changes['interaction'] = changes['GG']-changes['EE']
            for arm,x in changes.items():
                cols = ['rms_xy','bad','J','gain','rms_h']
                diffs = x[cols].to_numpy()
                low,high = np.quantile(weights@diffs,[.025,.975],axis=0)
                for j,metric in enumerate(cols):
                    v = diffs[:,j]
                    wins = (v>0 if metric in ['J','gain'] else v<0)
                    paired.append(dict(stratum=site,start=start,arm=arm,method=method,ref=ref,
                                       metric=metric,delta=v.mean(),low=low[j],high=high[j],n=n,wins=wins.sum()))
    save(paired,'paired')


def followup(df):
    cont = pd.read_csv(OUT/'continuation.csv')
    mask = (df.start==30)&(df.hz==20)&df.method.isin(['B','R'])
    extended = pd.concat([df[mask],cont[cont.reason=='ok']])
    keys = ['source','arm','method']
    units = extended.groupby(keys+['unit'])[['rms_xy','rms_h','bad','J','gain','after']].mean()
    summary = units.groupby(keys).mean()
    summary['n'] = units.groupby(keys).size()
    save(summary.reset_index(),'later')


if __name__=='__main__':
    data = records()
    if '--raw' in sys.argv:
        detection()
    counts(data)
    summarize(data)
    followup(data)
