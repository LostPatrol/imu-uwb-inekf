"""Resample whole flights or sessions, keeping all time points and paired methods together."""
from analyze import pd,np,OUT,stratified


def report():
    results = []
    rng = np.random.default_rng(12152026)
    def add(data,group,metric,source,arm):
        v = data.to_numpy()
        draws = rng.integers(0,len(v),size=(10000,len(v)))
        means = v[draws].mean(axis=1)
        low,high = np.quantile(means,[.025,.975])
        results.append(dict(source=source,arm=arm,group=group,metric=metric,
                            units=len(v),mean=v.mean(),low=low,high=high))
    x = pd.read_csv(OUT/'readout.csv')
    # Remove only partial intervals in this sensitivity analysis.
    complete = x[x.future_n==40].copy()
    corr,_ = stratified(complete)
    corr.to_csv(OUT/'complete.csv',index=False,float_format='%.9g')
    z = x[(x.direction=='back')&(x.valid==1)].copy()
    z['delta'] = z.ok-z.best_ok
    z['avoidable'] = z.failure&~z.allbad
    for (source,arm),d in z.groupby(['source','arm']):
        w = d.groupby('unit')[['delta','failure','avoidable','allbad']].mean()
        for col in w:
            add(w[col],'readout',col,source,arm)
    decay = pd.read_csv(OUT/'decay.csv')
    old = pd.read_csv(OUT/'continuous.csv')
    both = decay.merge(old,on=['arm','name','source'],suffixes=('1','0'),validate='one_to_one')
    both['dJ'] = both.J1-both.J0
    both['dXY'] = both.xy1-both.xy0
    for (source,arm),d in both.groupby(['source','arm']):
        for metric in ('dJ','dXY'):
            add(d.groupby('unit')[metric].mean(),'decay',metric,source,arm)
    df = pd.DataFrame(results)
    df.to_csv(OUT/'cluster.csv',index=False,float_format='%.10g')
    print(df.query("arm=='GG' and metric in ['delta','dXY','dJ']").round(4).to_string(index=False))


if __name__=='__main__':
    report()
