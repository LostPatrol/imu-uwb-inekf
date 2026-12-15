"""Time-matched comparisons and within-recording direction controls."""
from analyze import OUT,pd,np,stratified


def summary():
    holds = pd.read_csv(OUT/'persistence.csv')
    out = holds.groupby(['source','H','unit'])[['raw_mse','held_mse']].mean()
    units = out.reset_index()
    units['win'] = units.held_mse<units.raw_mse
    h = units.groupby(['source','H']).agg(raw=('raw_mse','mean'),held=('held_mse','mean'),
                                          wins=('win','sum'),n=('unit','size'))
    h[['raw','held']] = np.sqrt(h[['raw','held']])
    h['reduction'] = 1-h.held/h.raw
    h.to_csv(OUT/'held.csv',float_format='%.10g')
    print('no link repeated',holds.n_test.eq(0).sum())
    print(h.round(3).to_string())
    df = pd.read_csv(OUT/'shift.csv.gz')
    df['direction'] = 'back'
    df['risk'] = -df.strength
    df['finite_risk'] = -df.exact
    rank,_ = stratified(df,['risk','finite_risk'])
    rank = rank.pivot(index=['source','arm','H','model'],columns='signal',values='mean')
    x = df[df.valid==1].copy()
    gid = ['source','arm','H','model','unit','name']
    for key,a,b in [('now','nc','ns'),('future','fc','fs')]:
        # E[cos 2(theta_weak - theta_error)] minus its exact permutation expectation.
        x[key] = x.c*x[a]+x.s*x[b]
        x[key+'_null'] = x.c*x.groupby(gid)[a].transform('mean')+x.s*x.groupby(gid)[b].transform('mean')
        x[key+'_lift'] = x[key]-x[key+'_null']
    x['fractional'] = abs(x.exact-x.linear)/np.maximum(1.e-10,x.exact)
    cols = ['now','future','now_lift','future_lift','weak','strength','exact','fractional']
    unit = x.groupby(gid)[cols].mean().groupby(gid[:-1]).mean()
    unit.to_csv(OUT/'direction_units.csv',float_format='%.10g')
    scores = unit.groupby(gid[:-2]).mean().join(rank)
    scores.to_csv(OUT/'directions.csv',float_format='%.10g')
    print(scores.reset_index().query("arm=='GG' and H==2").drop(columns=['arm','H']).round(3).to_string(index=False))


if __name__=='__main__':
    summary()
