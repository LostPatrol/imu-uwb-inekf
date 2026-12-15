"""Post-hoc robustness control. No radio deletion and no use of truth in estimation."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from audit import load, files, np, pd, truth, estimate, ARMS, OUT, TIMES
from common import design


def tag(d):
    if d.source=='UTIL':
        return d.name.split('-')[2]
    return d.source


def diagnostics(d):
    stamps,_ = design(d)
    valid,p,R = truth(d,stamps)
    q = p+R.apply(d.lever)
    da = np.linalg.norm(q-d.a,axis=1)
    pred = np.linalg.norm(q-d.b,axis=1)-da if d.diff else da
    error = d.y-pred
    baseline = np.linalg.norm(d.b-d.a,axis=1)
    gross = (abs(d.y)>baseline+6*d.sigma) if d.diff else d.y< -6*d.sigma
    key = dict(source=d.source,unit=d.unit,name=d.name,kind=tag(d))
    meta = dict(**key,n=len(gross),extreme=gross.sum(),peak=abs(d.y).max(),
                span=baseline[abs(d.y).argmax()] if d.diff else np.nan,
                max_ref=abs(error[valid]).max())
    data = []
    for t in TIMES:
        use = (stamps>d.start+t-2)&(stamps<=d.start+t)&valid
        early = use&(stamps<=d.start+t-1)
        late = use&~early
        y,z = [],[]
        for i in np.unique(d.link[early]):
            y0 = error[early&(d.link==i)]
            y1 = error[late&(d.link==i)]
            y.extend(y1)
            z.extend(y1-np.median(y0))
        if y:
            data.append(dict(**key,t=t,n=len(y),raw=np.mean(np.abs(y)),median=np.mean(np.abs(z)),
                             extreme=gross[late].sum()))
    return meta,data


def process(job):
    d = load(job)
    rows,cases = [],[]
    # Both filters see the same valid data, including extreme innovations.
    alternatives = [(arm,estimate(d,arm,decay=True)[0]) for arm in ARMS]
    valid,p,R = truth(d,d.t)
    psi = R.as_euler('ZYX')[:,0]
    idx = np.arange(440,2940,5)
    idx = idx[valid[idx]]
    for arm,a in alternatives:
        w = np.argmin(a[:,:,4],axis=0)
        e = np.linalg.norm(a[:,:,:2]-p[None,:,:2],axis=2)
        selected = e[w,np.arange(len(w))]
        y = abs(np.rad2deg(np.angle(np.exp(1j*(a[w,np.arange(len(w)),3]-psi)))))
        ok = (selected<=.20)&(y<=15)
        key = dict(source=d.source,unit=d.unit,name=d.name,kind=tag(d),arm=arm)
        rows.append(dict(**key,xy=np.sqrt(np.mean(selected[idx]**2)),J=ok[idx].mean()))
        for t in TIMES:
            k = t*100-60
            cases.append(dict(**key,t=t,err=selected[k],miss=e[:,k].min(),ok=ok[k]))
    meta,persistence = diagnostics(d)
    return rows,cases,[meta],persistence


def report():
    def read(name):
        return pd.read_csv(OUT/(name+'.csv'))
    keys = ['source','name','arm']
    ab = read('decay').merge(read('continuous'),on=keys,suffixes=('_new','_old'),validate='one_to_one')
    old = read('density').query('count==4 and valid==1')
    case = read('decay_case').merge(old[keys+['t','err','miss']],on=keys+['t'],
                                    suffixes=('_new','_old'),validate='one_to_one')
    case['unchanged'] = (case.miss_new>.2)&(case.miss_old>.2)
    case['absent'] = case.miss_new>.2
    case['before'] = case.miss_old>.2
    case['bad'] = case.err_new>.2
    fields = ['xy_new','xy_old','J_new','J_old']
    for col in ('kind','source'):
        group = [col,'arm']
        means = ab.groupby(group+['unit'])[fields].mean().groupby(group).mean()
        counts = case.groupby(group)[['before','unchanged','absent','bad']].sum()
        combined = means.join(counts)
        combined.to_csv(OUT/f'decay_{col}.csv',float_format='%.10g')
        if col=='kind':
            print(combined.round(4).to_string())
    meta = read('extremes').groupby('kind').agg(n=('n','sum'),maxvalue=('peak','max'),
                    extreme=('extreme','sum'),recordings=('name','size'),hit=('extreme',lambda s:(s>0).sum()))
    robust = read('absolute').groupby(['kind','unit'])[['raw','median']].mean().groupby('kind').mean()
    panel = meta.join(robust)
    panel.to_csv(OUT/'extreme_summary.csv',float_format='%.11g')
    print(panel.round(4).to_string())


if __name__=='__main__':
    start = perf_counter()
    results = [[],[],[],[]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,batch in enumerate(pool.map(process,files())):
            for rows,part in zip(results,batch):
                rows.extend(part)
            if i%15==0 or i==131:
                print(i+1,batch[0][0]['name'],round(perf_counter()-start,1),flush=True)
    for name,data in zip(['decay','decay_case','extremes','absolute'],results):
        pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
    report()
