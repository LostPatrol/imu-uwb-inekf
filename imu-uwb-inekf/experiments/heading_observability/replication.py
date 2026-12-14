"""Fixed transfer of the new rule to other recording units and outage lengths."""
from interventions import *

def unseen_units():
    # Pool companion tags by physical recording to avoid recycling the original challenge.
    d = legacy()
    prev = d[d.file.isin(pd.read_csv(OUT/'challenge.csv').file)]
    d = d[(~d.unit.isin(prev.unit))&(~d.group.isin(['Alt','Tag']))]
    d = d.sort_values(['dataset','unit','start','file']).groupby(['dataset','unit']).tail(1)
    result = d.groupby('dataset').head(3)
    assert not set(prev.unit).intersection(result.unit)
    return result


def experiment(r):
    s,x,sd,gt = data(r)
    t,u,z,a,l = s
    cue,spread = (r.cue,r.spread) if r.restart else (None,None)
    if z.shape[1]==4:
        link = np.minimum(z[:,1],z[:,2])*len(a)+np.maximum(z[:,1],z[:,2])
    else:
        link = z[:,1]
    prior = link[(z[:,0]>=1.2)&(z[:,0]<8.)].astype(int)
    order = np.argsort(-np.bincount(prior),kind='stable')
    output = []
    for duration,k in [(3,0),(6,1),(12,1),(12,2)]:
        end = 8+duration
        keep = (z[:,0]<8.)|(z[:,0]>=end)|np.isin(link,order[:k])
        # Truncate after the common ten seconds of recovery. Identical estimator timing.
        selected = t<end+10.
        sensors = t[selected],u[selected],z[keep&(z[:,0]<end+10.)].copy(),a,l
        use = (gt[:,0]>=end)&(gt[:,0]<end+10.)
        assert use.sum()==200
        for method in ['Base','ESKF','Recover']:
            path,_ = estimate(sensors,x,sd,cue,spread,*CASES[method])
            y = align(path,gt[use])[0]
            d = np.linalg.norm(y[:,1:3]-gt[use,1:3],axis=1)
            e = abs(np.degrees(frozen.wrap(frozen.heading(y)-gt[use,3])))
            output.append(dict(dataset=r.dataset,unit=r.unit,file=r.file,restart=r.restart,
                               length=duration,links=k,method=method,coverage=np.isfinite(d).mean(),
                               joint=np.mean((d<=.2)&(e<=15)),xy=np.sqrt(np.nanmean(d*d)),
                               xy_ok=np.mean(d<=.2),yaw_ok=np.mean(e<=15)))
    return output


if __name__=='__main__':
    lock()
    df = unseen_units()
    print(df.groupby('dataset').size())
    out = pd.DataFrame([v for g in run(df,experiment,workers=5) for v in g])
    out = out.sort_values(['file','length','links','method'])
    out.to_csv(OUT/'replication.csv',index=False,float_format='%.11g')
    print(out.groupby(['length','links','method'])[['joint','xy','xy_ok','yaw_ok']].mean().round(4))
