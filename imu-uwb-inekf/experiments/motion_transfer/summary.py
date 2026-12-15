"""Recording-weighted summaries and paired sensitivity to dropping one setup."""
from inputs import OUT, np, pd


def summarize():
    x = pd.read_csv(OUT/'startup.csv')
    a = pd.read_csv(OUT/'audit.csv')
    scores = x.groupby(['mode','source','arm']).agg(
        n=('name','size'),xy=('xy','mean'),yaw=('yaw','mean'),J=('J','mean'),
        held_median_success=('held','median'),held_missing=('held',lambda s:s.isna().sum()),
        switches=('switches','median'),gross=('gross','mean'))
    scores.to_csv(OUT/'scores.csv',float_format='%.9g')
    agg = a.groupby('arm').agg(n=('peak','size'),over=('peak',lambda x:(x>1.000001).sum()),
                                median=('peak','median'),maximum=('peak','max'),
                                fraction=('over','mean'),yaw=('yaw_peak',lambda x:(x>1.000001).sum()),
                                max_rank=('rank','max'),edits=('edits','sum'),kl=('kl','median'))
    agg.to_csv(OUT/'limits.csv',float_format='%.10g')
    rows = []
    for source,g in x[x['mode']=='bank'].groupby('source'):
        z = g.pivot(index=['site','name'],columns='arm',values='J')
        for l,r in [('EE','GG'),('GG','GN'),('EE','EN'),('GG','GP'),('EE','EP'),('EN','GN')]:
            d = (z[r]-z[l])*100
            sites = d.groupby('site').mean()
            leave = np.array([d.drop(index=s,level='site').mean() for s in sites.index])
            rows.append(dict(source=source,change=r+'-'+l,points=d.mean(),wins=(d>0).sum(),
                             losses=(d<0).sum(),same=(d==0).sum(),positive_sites=(sites>0).sum(),
                             site_avg=sites.mean(),leave_min=leave.min(),leave_max=leave.max()))
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT/'paired.csv',index=False,float_format='%.9g')
    print(paired.round(3).to_string(index=False))
    p = pd.read_csv(OUT/'packets.csv')
    s = pd.read_csv(OUT/'tails.csv').query("name=='transition_3' and n==48").iloc[0]
    tail = p[p.t.between(s['first']-.00001,s.start+.00001)]
    assert len(tail)==48*16
    ledger = tail.groupby(['arm','branch']).agg(
        n=('delta','size'),rise=('delta',lambda x:(x>1.e-6).sum()),
        fall=('delta',lambda x:(x< -1.e-6).sum()),abs_max=('delta',lambda x:abs(x).max()),
        abs_med=('delta',lambda x:abs(x).median()),first=('before','first'),last=('after','last'))
    ledger['fold'] = ledger['last']/ledger['first']
    ledger.to_csv(OUT/'suffix.csv',float_format='%.11g')


if __name__=='__main__':
    summarize()
