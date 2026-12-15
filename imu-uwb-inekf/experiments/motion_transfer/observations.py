"""Reference-side diagnostics only. No estimator reads these tables."""
from concurrent.futures import ThreadPoolExecutor
from inputs import prepare, names, OUT, truth, np, pd


def tail(d):
    times,counts = np.unique(d.r[:,0],return_counts=True)
    ids = d.r[np.searchsorted(d.r[:,0],times),1].astype(int)
    dq = np.linalg.norm(np.diff(d.q[:,1:4],axis=0),axis=1)
    for i in np.flatnonzero(np.diff(times)>=1.05):
        end = times[i+1]
        row = dict(name=d.name,start=times[i]-d.base,gap=end-times[i],n=0)
        if counts[i]==1:
            j = i
            while j>0 and counts[j-1]==1 and ids[j-1]==ids[i]:
                j -= 1
            start = times[j]
            row.update(n=i-j+1,anchor=ids[i]+1,first=start-d.base,age=end-start)
            # An exact symmetry on the suffix. No prior on its incoming state is assumed.
            ok,p,_ = truth(d,np.r_[times[j:i+1],end])
            if ok.all():
                q = p-d.anc[ids[i]]
                rho = np.linalg.norm(q[:,:2],axis=1)
                # Rotate endpoint and path by 90 degrees to test the identity only.
                alt = q[:,[1,0,2]].copy()
                alt[:,0] *= -1
                delta = np.linalg.norm(alt,axis=1)-np.linalg.norm(q,axis=1)
                mask = (d.q[1:,0]>start)&(d.q[1:,0]<=end)
                row.update(end_radius=rho[-1],first_radius=rho[0],last_radius=rho[-2],
                           cm_per_deg=np.pi*rho[-1]/1.8,max_jump=dq[mask].max(),
                           unit_test=np.max(abs(delta)))
        yield row


def motion(d):
    # Use measured radio times and reference rigid tag positions, no posterior.
    ts = d.t[0]+np.arange(0,29.40001,.1)
    ok,p,R = truth(d,ts)
    lengths = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))]
    packets = d.r[(d.r[:,0]>d.t[0])&(d.r[:,0]<=d.t[-1])]
    valid,pos,rot = truth(d,packets[:,0])
    tag = pos+rot.apply(d.lever)
    def unit(a):
        return a/np.linalg.norm(a,axis=1)[:,None]
    h = unit(tag-d.a)
    if d.diff:
        h = unit(tag-d.b)-h
    t = packets[:,0]-d.t[0]
    q = tag-(p[0]+R[0].apply(d.lever))
    row = np.c_[h[:,1]*q[:,0]-h[:,0]*q[:,1],h,t[:,None]*h]/d.sigma
    row[~valid] = 0.
    info = np.zeros((7,7))
    last = 0
    for k,s in enumerate(ts):
        stop = np.searchsorted(packets[:,0],s+1.e-9,side='right')
        new = row[last:stop]
        info += new.T@new
        last = stop
        J = info[0,0]-info[0,1:]@np.linalg.pinv(info[1:,1:],rcond=1.e-11)@info[1:,0]
        yield dict(source=d.source,name=d.name,t=.6+.1*k,valid=int(ok[k]),n=stop,x=p[k,0],y=p[k,1],
                   dist=lengths[k],usable=valid[:stop].sum(),rad_info=max(0.,J))


def analyze(f):
    d = prepare(f)
    if d.source=='INSANE':
        return 'tails',list(tail(d))
    return 'motion',list(motion(d))


if __name__=='__main__':
    tables = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key,rows in pool.map(analyze,names()):
            tables.setdefault(key,[]).extend(rows)
    for key,rows in tables.items():
        df = pd.DataFrame(rows)
        if key=='motion':
            pair = df[df.name.str.match('loop-2d.*s3')]
            fast,ordinary = [d for _,d in pair.groupby('name')]
            length = min(fast.dist.max(),ordinary.dist.max())
            arc = np.linspace(0,length,300)
            diff = np.stack([np.interp(arc,fast.dist,fast[k])-np.interp(arc,ordinary.dist,ordinary[k])
                             for k in ['x','y']])
            match = dict(length=length,start_distance=np.linalg.norm(diff[:,0]),
                         path_rms=np.sqrt((diff**2).sum(0).mean()))
            pd.DataFrame([match]).to_csv(OUT/'match.csv',index=False)
            df = df.drop(columns=['x','y'])
        df.to_csv(OUT/(key+'.csv'),index=False,float_format='%.10g')
