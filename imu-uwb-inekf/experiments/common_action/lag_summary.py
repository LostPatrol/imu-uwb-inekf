"""Paired comparisons against the frozen-state smoother, matched release time."""
import sys
from bank import OUT, CACHE, np, pd
from summary import table, IDS


def lag_summary():
    d = pd.read_csv(OUT/'panel.csv.gz').query('case=="lag1"')
    s = pd.read_csv(OUT/'lag.csv.gz')
    unit = ['source','start','arm']+IDS
    key = unit+['t']
    idx = d.set_index(key)
    for kind in ('KA','KG'):
        f = s[s.method==kind].set_index(key).reindex(idx.index)
        assert f.sq.notna().all() and len(s)==2*len(d)
        for m,metric in [(kind,'sq'),(kind+'raw','target')]:
            idx[m+'_sq'] = f[metric]
            idx[m+'_J'] = f['J' if metric=='sq' else 'directJ']
            idx[m+'_step'] = f.step
            if metric=='sq':
                idx[m+'_rem'] = f.rem
                idx[m+'_move'] = f.move
                idx[m+'_ok'] = f.ok*f.move
                idx[m] = f.distance
    traj = idx.groupby(unit).mean(numeric_only=True)
    cols = [c for c in traj if c.endswith('_sq')]
    traj[cols] = traj[cols]**.5
    tx = traj.groupby(unit[:-1]).mean()
    pairs,group = [],[]
    rng = np.random.default_rng(251215)
    for key,u in tx.groupby(unit[:3]):
        sub = idx.xs(key,level=unit[:3])
        tag = dict(zip(unit[:3],key))
        n = len(u)
        draw = rng.integers(n,size=(10000,n))
        for m in ['base','D','A','G','W','KA','KG','KAraw','KGraw']:
            item = dict(tag,method=m,n=n,rmse=u[m+'_sq'].mean(),J=u[m+'_J'].mean())
            if m not in ('base','KAraw','KGraw'):
                item.update(remaining=int(sub[m+'_rem'].sum()),moves=int(sub[m+'_move'].sum()),
                            ok=int((sub[m+'_ok']*sub[m+'_move']).sum()))
            if m=='KG':
                item.update(step50=sub.KG_step.median(),step95=sub.KG_step.quantile(.95))
            group.append(item)
        for method,control in [('KG','KA'),('KGraw','KAraw'),('KG','base'),('KA','base'),
                               ('D','KA'),('D','KAraw'),('D','KG'),('G','KG'),('KA','KAraw'),('KG','KGraw')]:
            delta = (u[method+'_sq']-u[control+'_sq']).to_numpy()
            lo,hi = np.quantile(delta[draw].mean(1),[.025,.975])
            pairs.append(dict(tag,method=method,control=control,n=n,wins=(delta<0).sum(),
                              delta=delta.mean(),low=lo,high=hi))
    table(group,'lag_results')
    table(pairs,'lag_pairs')


if __name__=='__main__':
    if '--archive' in sys.argv:
        pd.read_pickle(CACHE/'lag.pkl').to_csv(OUT/'lag.csv.gz',index=False,float_format='%.11g',
                                               compression={'method':'gzip','mtime':0})
    lag_summary()
