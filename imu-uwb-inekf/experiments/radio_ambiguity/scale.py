"""Final noise-scale sensitivity. No data-dependent tuning or trajectory selection."""
from copy import copy
from controls import aau,load,files,estimate,truth,OUT,pd,np,perf_counter,ThreadPoolExecutor


def process(job):
    extra = isinstance(job,int)
    d = aau(job) if extra else load(job)
    times = []
    for method,mode,factor,c in [('R1.5',0,1.5,2.),('R2',0,2.,2.),('C1',3,1.,1.),('C4',3,1.,4.)]:
        a = copy(d)
        a.sigma = d.sigma*factor
        paths,_ = estimate(a,'GG',decay=mode,cauchy_scale=c)
        times.append((method,paths[np.argmin(paths[:,:,4],axis=0),np.arange(len(d.t))]))
    valid,p,rot = truth(d,d.t)
    yaw = rot.as_euler('ZYX')[:,0]
    rows = []
    for method,path in times:
        for start,end in ([(5,30),(30,60)] if extra else [(5,30)]):
            idx = np.arange(start*100-60,end*100-60,5)
            idx = idx[valid[idx]]
            xy = np.linalg.norm(path[idx,:2]-p[idx,:2],axis=1)
            angle = abs(np.rad2deg(np.angle(np.exp(1j*(path[idx,3]-yaw[idx])))))
            rows.append(dict(name=d.name,source=d.source,unit=d.unit,method=method,start=start,
                             xy=np.sqrt(np.mean(xy**2)),J=np.mean((xy<=.2)&(angle<=15))))
    return rows


def summary():
    extra = pd.read_csv(OUT/'scale.csv')
    controls = pd.read_csv(OUT/'controls.csv')
    ref = controls[(controls.arm=='GG')&controls.method.isin(['base','Cauchy'])]
    df = pd.concat([ref,extra])
    group = ['source','start','method']
    unit = df.groupby(group+['unit'])[['xy','J']].mean()
    avg = unit.groupby(group).mean()
    avg.to_csv(OUT/'scale_summary.csv',float_format='%.11g')
    rng = np.random.default_rng(1215)
    out = []
    for field in ['xy','J']:
        print(avg[field].unstack('method').round(4).to_string())
        for key,d in unit[field].unstack('method').groupby(['source','start']):
            ix = rng.integers(len(d),size=(10000,len(d)))
            for other in ('R1.5','R2','C1','C4'):
                v = (d.Cauchy-d[other]).to_numpy()
                lo,hi = np.quantile(v[ix].mean(axis=1),[.025,.975])
                out.append(dict(source=key[0],start=key[1],metric=field,ref=other,delta=v.mean(),low=lo,high=hi))
    pd.DataFrame(out).to_csv(OUT/'scale_paired.csv',index=False,float_format='%.11g')


if __name__=='__main__':
    t0 = perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,data in enumerate(pool.map(process,[*range(2,13),*files()])):
            rows.extend(data)
            if i%20==0 or i==142:
                print(i+1,data[0]['name'],round(perf_counter()-t0,1),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'scale.csv',index=False,float_format='%.12g')
    summary()
