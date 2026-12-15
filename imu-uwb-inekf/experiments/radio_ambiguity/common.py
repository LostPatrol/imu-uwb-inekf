"""Continuous translation alternatives, not restricted to yaw-bank trajectories."""
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from audit import trajectory, files, load, truth, estimate, np, pd, OUT, TIMES, LENGTHS, ARMS

SPACE = ['raw','anchor','offset','slope']


def design(d):
    """Directed TDoA pair offsets can be more general than per-anchor differences."""
    z = d.r[(d.r[:,0]>d.t[0])&(d.r[:,0]<=d.t[-1])]
    A = np.eye(len(d.anc))
    B = A[z[:,1].astype(int)]
    if d.diff:
        B = A[z[:,2].astype(int)]-B
    return z[:,0],B


def projectors(t,g,B,diff):
    labels = np.unique(g,return_inverse=True)[1]
    size = np.bincount(labels)
    time = t-np.bincount(labels,weights=t)[labels]/size[labels]
    norm = np.bincount(labels,weights=time*time)
    # For range measurements these two projectors are identical.
    if diff:
        U,s,_ = np.linalg.svd(B,full_matrices=False)
        basis = U[:,s>1.e-10]
    def residual(x):
        sums = np.zeros((len(size),x.shape[1]))
        np.add.at(sums,labels,x)
        centered = x-(sums/size[:,None])[labels]
        slopes = np.zeros_like(sums)
        np.add.at(slopes,labels,time[:,None]*centered)
        slopes /= np.where(norm>1.e-12,norm,1.)[:,None]
        linear = centered-time[:,None]*slopes[labels]
        anchor = x-basis@(basis.T@x) if diff else centered
        return np.stack((x,anchor,centered,linear))
    return residual


def contrast(q,a,b,diff,v):
    """Exact signal separation for two symmetric translations of 20 cm each."""
    def single(x):
        r = q-x
        return 4*(r@v)/(np.linalg.norm(r+v,axis=1)+np.linalg.norm(r-v,axis=1))
    return single(b)-single(a) if diff else single(a)


def future_orientation(err):
    """Second trigonometric moment, weighted by squared horizontal error."""
    u,v = err.T
    return np.array([(u*u-v*v).sum(),2*u@v])/max((u*u+v*v).sum(),1.e-20)


def persistence(stamps,link,error,ok,mid):
    before = ok&(stamps<=mid)
    after = ok&(stamps>mid)
    count = np.bincount(link[before],minlength=link.max()+1)
    sums = np.bincount(link[before],weights=error[before],minlength=len(count))
    test = after&(count[link]>0)
    if not test.any():
        return dict(n_test=0,raw_mse=np.nan,held_mse=np.nan)
    estimate = sums[link[test]]/count[link[test]]
    return dict(n_test=test.sum(),raw_mse=np.mean(error[test]**2),
                held_mse=np.mean((error[test]-estimate)**2))


def basis(q,a,b,diff):
    def unit(x):
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-12)
    return (unit(q-b)-unit(q-a) if diff else unit(q-a))[:,:2]


def angles(rows,sigma):
    mat = rows.transpose(0,2,1)@rows/sigma**2
    lam,U = np.linalg.eigh(mat)
    weak = U[:,:,0]
    orient = np.stack([weak[:,0]**2-weak[:,1]**2,2*weak[:,0]*weak[:,1]],axis=1)
    assert np.min(lam)>-1.e-8
    return np.sqrt(np.maximum(0.,lam[:,0])),weak,orient


def measure(d,arm):
    paths,snaps = estimate(d,arm)
    best = paths[paths[:,:,4].argmin(axis=0),np.arange(len(d.t))]
    stamps,B = design(d)
    # Only the nominal state and past sensors enter the scores.
    cases = []
    for t in TIMES:
        k = t*100-60
        win = np.argmin(snaps[:,t,25])
        state = snaps[win:win+1,t].copy()
        for H in LENGTHS:
            begin = k-100*H
            s = slice(*np.searchsorted(d.idx,[begin,k],side='right'))
            tags,_ = trajectory(state,d.imu[begin:k],d.lever,True)
            q = tags[d.idx[s]-begin,0]
            project = projectors(.01*d.idx[s],d.link[s],B[s],d.diff)
            a,b = d.a[s],d.b[s]
            strength,u,orient = angles(project(basis(q,a,b,d.diff)),d.sigma)
            shift = np.c_[u,np.zeros(len(u))]*.20
            deltas = np.stack([contrast(q,a,b,d.diff,v) for v in shift],axis=1)
            sep = np.linalg.norm(project(deltas),axis=1).diagonal()/d.sigma
            assert np.max(np.diff(strength))<1.e-7
            cases.append((t,H,s,strength,orient,sep))
    # Reference applied solely for assessment, including a separate geometric diagnostic.
    valid,ref,_ = truth(d,d.t,True)
    supported,refq,rot = truth(d,stamps)
    refq += rot.apply(d.lever)
    da = np.linalg.norm(refq-d.a,axis=1)
    nominal = np.linalg.norm(refq-d.b,axis=1)-da if d.diff else da
    ref_resid = d.y-nominal
    err = best[:,:2]-ref[:,:2]
    rows,holds = [],[]
    for t,H,s,strength,orient,sep in cases:
        k = t*100-60
        nxt = k+np.arange(5,201,5)
        future = err[nxt[valid[nxt]]]
        now = future_orientation(err[k:k+1])
        later = future_orientation(future)
        key = dict(source=d.source,site=d.site,name=d.name,unit=d.unit,t=t,H=H)
        if arm=='GG':
            hold = persistence(stamps[s],d.link[s],ref_resid[s],supported[s],d.start+t-.5*H)
            holds.append(dict(**key,**hold))
        for j,model in enumerate(SPACE):
            rows.append(dict(**key,arm=arm,model=model,valid=int(valid[k]),
                             strength=strength[j],weak=strength[j]/max(strength[0],1.e-10),
                             exact=sep[j],linear=.4*strength[j],
                             c=orient[j,0],s=orient[j,1],nc=now[0],ns=now[1],
                             fc=later[0],fs=later[1],xy=np.linalg.norm(err[k]),
                             next_rmse=np.sqrt(np.mean(np.sum(future**2,axis=1)))))
    return rows,holds


def process(job):
    d = load(job)
    return [measure(d,arm) for arm in ARMS]


if __name__=='__main__':
    t0 = perf_counter()
    rows,holds = [],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,batch in enumerate(pool.map(process,files())):
            for data,checks in batch:
                rows.extend(data)
                holds.extend(checks)
            if i%15==0 or i==131:
                print(i+1,data[0]['name'],round(perf_counter()-t0,1),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'shift.csv.gz',index=False,float_format='%.11g',
                              compression={'method':'gzip','mtime':0})
    pd.DataFrame(holds).to_csv(OUT/'persistence.csv',index=False,float_format='%.11g')
