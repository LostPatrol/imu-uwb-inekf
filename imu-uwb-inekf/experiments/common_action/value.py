"""Expected minimum gain versus observed minimum gain, in squared metres."""
from bank import OUT, pd, np
from summary import table, IDS


def aggregate():
    raw = pd.read_csv(OUT/'panel.csv.gz')
    lag = pd.read_csv(OUT/'lag.csv.gz')
    key = ['source','arm','start']+IDS+['t']
    panel = []
    for case in ['past1','past2','lag05','lag1']:
        a = raw[raw.case==case].set_index(key)
        for m in ['D','G','A','W']+(['KA','KG'] if case=='lag1' else []):
            if m.startswith('K'):
                b = lag[lag.method==m].set_index(key).reindex(a.index)
                radius,gain = b.distance,b.gain
            else:
                radius,gain = a[m],a[m+'_gain']
            f = pd.DataFrame(dict(pred=radius**2,real=gain,ceiling=a.h**2,case=case,method=m))
            assert np.all(f.real<=f.ceiling+1.e-9)
            panel.append(f.reset_index())
    g = ['arm','start','case','method','source']
    unit = pd.concat(panel).groupby(g+IDS)[['pred','real','ceiling']].mean().groupby(g+['unit']).mean()
    avg = unit.groupby(g).mean().reset_index()
    rows = []
    rng = np.random.default_rng(161226)
    for _,r in avg.iterrows():
        u = unit.loc[tuple(r[g])]
        train = avg[(avg.source!=r.source)&(avg.start==5)&(avg.arm==r.arm)&
                    (avg.case==r.case)&(avg.method==r.method)]
        assert len(train)==4
        # Held-out source never determines the multiplier.
        alpha = np.clip(.5*(1.+train.real.mean()/train.pred.mean()),0.,1.)
        shrink = alpha*u.real+alpha*(1.-alpha)*u.pred
        draw = rng.integers(len(u),size=(10000,len(u)))
        lo,hi = np.quantile(u.real.to_numpy()[draw].mean(1),[.025,.975])
        rows.append(dict(r.to_dict(),alpha=alpha,scaled=shrink.mean(),low=lo,high=hi,n=len(u)))
    table(rows,'value')


if __name__=='__main__':
    aggregate()
