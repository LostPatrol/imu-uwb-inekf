"""Generate causal candidates and sensor predictions. Ground truth enters only scoring."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from records import files, load, np, pd, truth, OUT
from transport import njit, branch, P0, Q
from replay import rotation

TIMES = np.arange(5,29,2)
LENGTHS = (1,2,4)
ARMS = ('GG','EE')
G = np.array([0.,0.,-9.81])


@njit(cache=True,nogil=True)
def trajectory(states,imu,lever,reverse):
    """Reversible midpoint propagation, frozen branch-specific bias on each interval."""
    n = len(imu)
    tags = np.empty((n+1,len(states),3))
    ends = np.empty((len(states),3))
    for j in range(len(states)):
        R = states[j,:9].copy().reshape(3,3)
        v,p = states[j,9:12].copy(),states[j,12:15].copy()
        bg,ba = states[j,15:18],states[j,18:21]
        dt = -.01 if reverse else .01
        tags[n if reverse else 0,j] = p+R@lever
        for k in range(n):
            i = n-1-k if reverse else k
            w = dt*(imu[i,3:]-bg)
            A,_ = rotation(w)
            B,_ = rotation(.5*w)
            a = R@B@(imu[i,:3]-ba)+G
            p = p+dt*v+.5*dt*dt*a
            v = v+dt*a
            R = R@A
            tags[i if reverse else i+1,j] = p+R@lever
        ends[j] = p
    return tags,ends


@njit(cache=True,nogil=True)
def profiles(tags,idx,a,b,diff,y,link,nlink,sigma):
    """Distances in the quotient of physical measurements by each nuisance space."""
    n,k = len(y),tags.shape[1]
    residual = np.empty((n,k))
    means = np.zeros((nlink,k))
    time = np.zeros(nlink)
    count = np.zeros(nlink)
    for i in range(n):
        g = link[i]
        count[g] += 1
        time[g] += idx[i]
        for j in range(k):
            q = tags[idx[i],j]
            da = q-a[i]
            h = np.sqrt(da@da)
            if diff:
                db = q-b[i]
                h = np.sqrt(db@db)-h
            residual[i,j] = (y[i]-h)/sigma
            means[g,j] += residual[i,j]
    for g in range(nlink):
        if count[g]:
            time[g] /= count[g]
            means[g] /= count[g]
    slopes = np.zeros((nlink,k))
    den = np.zeros(nlink)
    for i in range(n):
        g = link[i]
        dt = idx[i]-time[g]
        den[g] += dt*dt
        for j in range(k):
            slopes[g,j] += dt*(residual[i,j]-means[g,j])
    for g in range(nlink):
        if den[g]>1.e-12:
            slopes[g] /= den[g]
        else:
            slopes[g] *= 0.
    distances = np.zeros((3,k,k))
    scores = np.zeros((3,k))
    dof = np.empty(3)
    for mode in range(3):
        dof[mode] = n-(np.sum(count>0) if mode else 0)-(np.sum(den>1.e-12) if mode==2 else 0)
        for i in range(n):
            g = link[i]
            for j in range(k):
                if mode==1:
                    residual[i,j] -= means[g,j]
                if mode==2:
                    residual[i,j] -= slopes[g,j]*(idx[i]-time[g])
                scores[mode,j] += residual[i,j]**2
                for l in range(j):
                    distances[mode,j,l] += (residual[i,j]-residual[i,l])**2
    return np.sqrt(distances+distances.transpose(0,2,1)),np.sqrt(scores),dof


def estimate(d,arm,count=4,decay=0,alternate=None,tape=None,cauchy_scale=2.,lag=None):
    paths = []
    snaps = np.zeros((count,(len(d.imu)+60)//100+1,26))
    for j,t in enumerate(2*np.pi*np.arange(count)/count):
        c,s = np.cos(t),np.sin(t)
        R = np.array([[c,-s,0],[s,c,0],[0,0,1]])@d.tilt
        x = np.r_[np.zeros(3),d.tag-R@d.lever,np.zeros(9)]
        path,_ = branch(R,x,P0,Q,d.imu,d.lever,d.idx,d.a,d.b,d.diff,d.y,d.sigma,
                        int(arm=='GG'),False,False,False,snaps[j],int(decay),
                        None if alternate is None else alternate[j],
                        None if tape is None else tape[j],cauchy_scale,
                        None if lag is None else lag[j])
        paths.append(path)
    paths = np.stack(paths)
    assert np.isfinite(paths).all() and np.isfinite(snaps).all()
    np.testing.assert_allclose(snaps[:,1:,12:15],paths[:,40::100,:3],atol=1.e-12)
    return paths,snaps


def sample(d,snaps,t,H,reverse):
    start = (t-H)*100-60
    end = t*100-60
    part = slice(*np.searchsorted(d.idx,[start,end],side='right'))
    states = np.ascontiguousarray(snaps[:,t if reverse else t-H])
    tags,ends = trajectory(states,d.imu[start:end],d.lever,reverse)
    dist,score,dof = profiles(tags,d.idx[part]-start,d.a[part],d.b[part],d.diff,
                              d.y[part],d.link[part],int(d.link.max())+1,d.sigma)
    target = states[:,12:14] if reverse else ends[:,:2]
    return target,dist,score,dof


def measure(d,arm,count=4):
    paths,snaps = estimate(d,arm,count)
    # Freeze all decisions before any access to the reference.
    winner = np.argmin(paths[:,:,4],axis=0)
    best = paths[winner,np.arange(len(winner))]
    tests = {(t,H,rev):sample(d,snaps,t,H,rev)
             for t in TIMES for H in LENGTHS for rev in (True,False)}
    valid,ref,rot = truth(d,d.t)
    yaw = rot.as_euler('ZYX')[:,0]
    err = np.linalg.norm(paths[:,:,:2]-ref[None,:,:2],axis=2)
    yawerr = abs(np.degrees(np.angle(np.exp(1j*(paths[:,:,3]-yaw)))))
    best_err = err[winner,np.arange(len(winner))]
    raw = []
    for (t,H,rev),(p,D,cost,dof) in tests.items():
        i = t*100-60
        # At 20 Hz, the next 40 timestamps exclude the readout itself.
        k = i+np.arange(5,201,5)
        k = k[valid[k]]
        assert len(k)>0
        key = dict(source=d.source,site=d.site,unit=d.unit,name=d.name,arm=arm,t=t,
                   H=H,direction='back' if rev else 'forward',valid=int(valid[i]),future_n=len(k))
        current = paths[:,i]
        xy = err[:,i]
        angle = yawerr[:,i]
        ok = (xy<=.2)&(angle<=15)
        future = np.sqrt(np.mean(best_err[k]**2))
        w = winner[i]
        radius = snaps[w,t,24]
        past = (snaps[w,t,25]-snaps[w,t-H,25])/max(dof[0],1)
        ahead = np.sqrt((err[:,k]**2).mean(axis=1))
        payload = dict(**key,cov=radius,innov=past,win=w,next_rmse=future,
                       any_ok=int(ok.any()),miss=float(xy.min()),best_xy=xy[w],
                       best_yaw=angle[w],best_ok=int(ok[w]),oracle_next=ahead.min())
        # Candidate distances and errors, no recorded ground truth trajectory is exported.
        avg = current[:,:2].mean(0)
        avgpsi = np.angle(np.exp(1j*current[:,3]).sum())
        avge = np.linalg.norm(avg-ref[i,:2])
        avgy = abs(np.rad2deg(np.angle(np.exp(1j*(avgpsi-yaw[i])))))
        payload.update(avg_xy=avge,avg_yaw=avgy,avg_ok=int(avge<=.2 and avgy<=15))
        sep = np.linalg.norm(p[:,None,:]-p[None,:,:],axis=-1)
        target_error = np.linalg.norm(p-ref[i,:2],axis=1)
        raw.append((payload,sep,D,cost,dof,xy,angle,ahead,target_error))
    main = np.arange(440,2940,5)
    main = main[valid[main]]
    return raw,dict(source=d.source,name=d.name,arm=arm,n=len(main),links=len(set(d.link)),
                    J=np.mean((best_err[main]<=.2)&(yawerr[winner[main],main]<=15)),
                    xy=np.sqrt(np.mean(best_err[main]**2)),packets=len(d.idx))


def experiment(job):
    d = load(job)
    return [measure(d,arm) for arm in ARMS]


def save(rows,stem='panel'):
    keys,*data = zip(*rows)
    pd.DataFrame(keys).to_csv(OUT/(stem+'.csv.gz'),index=False,float_format='%.12g',
                              compression={'method':'gzip','mtime':0})
    fields = ['sep','D','cost','dof','xy','yaw','next','target_error']
    np.savez_compressed(OUT/(stem+'.npz'),**dict(zip(fields,map(np.array,data))))


if __name__=='__main__':
    t0 = perf_counter()
    jobs = list(files())
    rows,full = [],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,batch in enumerate(pool.map(experiment,jobs)):
            for data,score in batch:
                rows.extend(data)
                full.append(score)
            if i%10==0 or i==len(jobs)-1:
                print(i+1,score['name'],round(perf_counter()-t0,1),flush=True)
    save(rows)
    frame = pd.DataFrame(full)
    frame.to_csv(OUT/'continuous.csv',index=False,float_format='%.12g')
    print(frame.groupby(['source','arm'])[['xy','J']].mean(),perf_counter()-t0)
