"""Score after estimation. No Vicon or composite reference enters a branch."""
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from inputs import prepare, names, OUT, truth, np, pd
from transport import ARMS, run


def rms(x):
    return np.sqrt(np.mean(x**2))


def first_held(ok,t):
    i = np.flatnonzero(np.convolve(ok,np.ones(41),'valid')==41)
    return t[i[0]+40] if len(i) else np.nan


def audit_rows(d,key,checks):
    for j,log in enumerate(checks[:,5::5]):
        ratio = log[:,0]
        yaw = log[:,1]/log[:,2]
        yield dict(**key,branch=90*j,peak=ratio.max(),peak_t=.6+.05*(1+ratio.argmax()),
                   over=np.mean(ratio>1.000001),yaw_peak=yaw.max(),yaw_over=np.mean(yaw>1.000001),
                   over_1pct=np.mean(ratio>1.01),edits=np.sum(log[:,3]>0),
                   rank=log[:,3].max(),kl=log[:,4].sum())


def gaps(d,key,path):
    stamps = np.unique(d.r[:,0])
    for i in np.flatnonzero(np.diff(stamps)>=1.05):
        s,t = stamps[i:i+2]
        prior = d.r[(d.r[:,0]>s-5)&(d.r[:,0]<=s)]
        ids = np.unique(prior[:,1]).astype(int)
        ref,p,_ = truth(d,np.array([s,t]),True)
        _,pos,_ = truth(d,prior[:,0],True)
        rays = pos-d.anc[prior[:,1].astype(int)]
        dist = np.linalg.norm(rays,axis=1)
        sv = np.linalg.svd(rays/dist[:,None],compute_uv=False)
        # Compare the last assimilated grid point and the last grid before the next packet.
        a,b = np.searchsorted(d.t,[s,t])
        flags = dict(reference=bool(ref.all()),tracking=bool(a>=0 and s>=d.t[0] and b<len(path)))
        row = dict(**key,start=s-d.base,gap=t-s,init=d.t[0]-d.base,anchors=len(ids),n=len(prior),
                   **flags)
        if flags['reference']:
            row.update(med_abs_range=np.median(abs(dist-prior[:,3])),
                       min_sv=sv[-1] if len(sv)==3 else 0.,travel=np.linalg.norm(p[1,:2]-p[0,:2]))
        row['numerical_failure'] = bool(flags['tracking'] and not np.isfinite(path[b-1]).all())
        if all(flags.values()) and not row['numerical_failure']:
            k = [a,b-1]
            valid,p,_ = truth(d,d.t[k],True)
            assert valid.all()
            err = path[k,:2]-p[:,:2]
            before,after = np.linalg.norm(err,axis=1)
            row.update(before=before,after=after,growth=after-before,
                       change=np.linalg.norm(err[1]-err[0]),dz_before=path[a,2]-p[0,2])
        yield row


def startup(d,paths,checks,winner,best,key):
    step = np.arange(0,len(best),5)
    t = .6+.01*step
    ok,p,R = truth(d,d.t[step])
    psi = R.as_euler('ZYX')[:,0]
    sc = (t>=5)&(t<30)&ok
    assert sc.sum()>=475
    for mode,path in [('bank',best),('zero',paths[0])]:
        out = path[step]
        xy = np.linalg.norm(out[:,:2]-p[:,:2],axis=1)
        yaw = abs(np.degrees(np.angle(np.exp(1j*(out[:,3]-psi)))))
        good = ok&(xy<=.20)&(yaw<=15)
        row = dict(**key,mode=mode,valid=sc.sum(),packets=len(d.idx),start_yaw=np.degrees(psi[0]),
                   xy=rms(xy[sc]),yaw=rms(yaw[sc]),J=good[sc].mean(),held=first_held(good,t),
                   final_yaw=yaw[-1],final_xy=xy[-1],
                   switches=np.count_nonzero(np.diff(winner[step])) if mode=='bank' else 0,
                   gross=np.mean(yaw[sc]>90))
        yield 'startup',row
        if mode=='bank':
            # Save a time series for each file, including failed cases.
            for i in range(0,len(step),2):
                k = step[i]
                a = checks[winner[k],k]
                yield 'series',dict(**key,t=t[i],valid=int(ok[i]),xy=xy[i],yaw=yaw[i],
                                    branch=90*winner[k],sigma=np.degrees(out[i,5]),
                                    limit=np.degrees(a[1]),ratio=a[0])


def evaluate(f,arms=ARMS):
    d = prepare(f)
    rows = []
    for arm in arms:
        key = dict(source=d.source,site=d.site,name=d.name,arm=arm)
        paths,audits,winner,best = run(d,arm,check=d.source!='INSANE')
        if d.source=='INSANE':
            rows.extend(('gaps',v) for v in gaps(d,key,best))
        else:
            rows.extend(('audit',v) for v in audit_rows(d,key,audits))
            rows.extend(startup(d,paths,audits,winner,best,key))
    return rows


if __name__=='__main__':
    t0 = perf_counter()
    files = list(names())
    tables = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,rows in enumerate(pool.map(evaluate,files,[ARMS if f.name.startswith('transition') else
                                                       ARMS+('EP','GP') for f in files])):
            for name,row in rows:
                tables.setdefault(name,[]).append(row)
            if i<4 or (i+1)%10==0:
                print(i+1,files[i].stem,round(perf_counter()-t0,1),flush=True)
    for name,rows in tables.items():
        df = pd.DataFrame(rows)
        if name=='series':
            df.to_csv(OUT/'series.csv.gz',index=False,float_format='%.7g',compression={'method':'gzip','mtime':0})
        else:
            df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.11g')
    print(pd.DataFrame(tables['startup']).groupby(['source','mode','arm'])[['xy','yaw','J']].mean())
    print('total s',perf_counter()-t0)
