"""Scale-score control and paired Cauchy comparisons across all five sources."""
from controls import np,pd,load,files,OUT,estimate,aau,truth,perf_counter,ThreadPoolExecutor,ARMS


def differences(d,arm):
    tape = np.empty((4,len(d.y),3))
    estimate(d,arm,tape=tape)
    large = abs(d.y)>np.linalg.norm(d.b-d.a,axis=1)+6*d.sigma
    r,S,prev = tape[:,large,:].transpose(2,0,1)
    z2 = r*r/S
    Sbase = S+d.sigma**2*(np.maximum(1.,np.sqrt(z2)/2.)-1.)
    tail = .5*np.log(np.maximum(1.,z2/4.))
    scores = dict(base=.5*(np.log(Sbase)+r*r/Sbase),
                  decay=.5*np.log(S)+np.where(z2<=4,.5*z2,2.+2.*tail*2.),
                  Cauchy=.5*np.log(S)+2.*np.log1p(z2/4.),
                  LP=.5*np.log(S)+np.where(z2<=4,.5*z2,2.+tail+3.*np.log1p(tail)))
    rows = []
    for m,s in scores.items():
        change = (prev+s).argmin(axis=0)!=prev.argmin(axis=0)
        for i,(span,changed) in enumerate(zip(np.ptp(s,axis=0),change)):
            rows.append(dict(name=d.name,arm=arm,method=m,packet=i,span=span,changed=int(changed)))
    return rows


def process(job):
    extra = isinstance(job,int)
    d = aau(job) if extra else load(job)
    rows,effects = [],[]
    valid,p,R = truth(d,d.t)
    yaw = R.as_euler('ZYX')[:,0]
    for arm in ARMS:
        if 'tdoa3' in d.name:
            effects.extend(differences(d,arm))
        for mode,method in [(4,'LP'),(3,'Cauchy')]:
            if mode==3 and (arm=='GG' or extra):
                continue
            paths,_ = estimate(d,arm,decay=mode)
            path = paths[np.argmin(paths[:,:,4],axis=0),np.arange(len(d.t))]
            for start,end in ([(5,30),(30,60)] if extra else [(5,30)]):
                idx = np.arange(100*start-60,100*end-60,5)
                idx = idx[valid[idx]]
                xy = np.linalg.norm(path[idx,:2]-p[idx,:2],axis=1)
                angle = abs(np.rad2deg(np.angle(np.exp(1j*(path[idx,3]-yaw[idx])))))
                rows.append(dict(source=d.source,unit=d.unit,name=d.name,arm=arm,method=method,start=start,
                                 xy=np.sqrt(np.mean(xy**2)),J=np.mean((xy<=.2)&(angle<=15))))
    return rows,effects


def summary():
    ext = pd.read_csv(OUT/'tails.csv')
    old = pd.read_csv(OUT/'controls.csv')
    new = pd.read_csv(OUT/'decay.csv')
    keys = ['source','unit','name','arm','method','start']
    df = pd.concat([ext,old[old.method.isin(['base','decay','Cauchy'])],
                    pd.read_csv(OUT/'continuous.csv').query("arm=='EE'").assign(start=5,method='base').merge(
                        new[['name','unit']].drop_duplicates(),on='name'),
                    new.query("arm=='EE'").assign(start=5,method='decay')],ignore_index=True)
    assert not df.duplicated(keys).any()
    group = ['source','arm','start']
    u = df.groupby(group+['unit','method'])[['xy','J']].mean()
    panel = u.groupby(group+['method']).mean()
    panel.to_csv(OUT/'tail_summary.csv',float_format='%.11g')
    print(panel.xy.unstack('method').round(4).to_string())
    rng = np.random.default_rng(1215)
    paired = []
    for metric in ['xy','J']:
        table = u[metric].unstack('method')
        for key,v in table.groupby(group):
            ids = rng.integers(len(v),size=(10000,len(v)))
            for ref in ['base','decay','LP']:
                delta = (v.Cauchy-v[ref]).to_numpy()
                assert np.isfinite(delta).all()
                low,high = np.quantile(delta[ids].mean(1),[.025,.975])
                paired.append(dict(zip(group,key),metric=metric,ref=ref,delta=delta.mean(),
                                   low=low,high=high,n=len(v),wins=np.sum(delta<0 if metric=='xy' else delta>0)))
    pd.DataFrame(paired).to_csv(OUT/'tail_paired.csv',index=False,float_format='%.11g')
    z = pd.read_csv(OUT/'extreme_packet.csv')
    a = z.groupby(['arm','method']).agg(n=('name','size'),median=('span','median'),
             p95=('span',lambda x:x.quantile(.95)),maximum=('span','max'),switches=('changed','sum'))
    print(a.round(6).to_string())
    a.to_csv(OUT/'packet_summary.csv',float_format='%.11g')


if __name__=='__main__':
    t0 = perf_counter()
    rows,effects = [],[]
    jobs = [*range(2,13),*files()]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,(result,detail) in enumerate(pool.map(process,jobs)):
            rows.extend(result)
            effects.extend(detail)
            if i%20==0 or i==142:
                print(i+1,result[0]['name'],round(perf_counter()-t0,1),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'tails.csv',index=False,float_format='%.12g')
    pd.DataFrame(effects).to_csv(OUT/'extreme_packet.csv',index=False,float_format='%.12g')
    summary()
