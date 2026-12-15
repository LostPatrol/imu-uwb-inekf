"""Produce alert candidates without reading any reference positions."""
from scene import np,CACHE,read,run,samples,ARMS,MODES,RHO,norm,gap,njit,perf_counter
from motion import fit,packet


@njit(cache=True,nogil=True)
def bridge(a,b):
    # Shortest vector between horizontal convex hulls, oriented a -> b.
    v = gap(a,b[0])
    for j in range(1,len(b)):
        w = gap(a,b[j])
        if w@w<v@v:
            v = w
    if len(b)>1:
        for j in range(len(a)):
            w = -gap(b,a[j])
            if w@w<v@v:
                v = w
    # Intersecting edges can evade vertex tests. Verify the two support values.
    d = np.sqrt(v@v)
    if d<1.e-9:
        return np.zeros(2)
    u = v/d
    width = np.min(b@u)-np.max(a@u)
    if width<=1.e-9:
        return np.zeros(2)
    assert abs(d-width)<1.e-6*(1.+d)
    return v


def compute(d,hulls,k,exhaust=False):
    begin = perf_counter()
    data,edge = packet(d,k)
    vals = fit(d,data)
    empty = np.zeros((len(hulls),len(MODES),2))
    if vals is None:
        return empty,empty,np.full(12,np.nan),np.array([0.,0.,0.,0.,0.])
    p,diag = vals
    first = np.array([[gap(h,q) for q in p] for h in hulls])
    t1 = perf_counter()
    points = [p]
    vec = first.copy()
    complete = True
    if exhaust or np.any(norm(first)>RHO):
        for e in np.unique(edge):
            subset = tuple(x[edge!=e] for x in data)
            res = fit(d,subset)
            if res is None:
                vec[:] = 0.
                complete = False
                break
            points.append(res[0])
        if complete:
            cloud = np.ascontiguousarray(np.stack(points).transpose(1,0,2))
            vec = np.array([[bridge(h,c) for c in cloud] for h in hulls])
    else:
        # The full proposal belongs to every cloud. Deletion can only reduce distance.
        vec[:] = 0.
    assert (norm(vec)<=norm(first)+1.e-6).all()
    elapsed = np.array([t1-begin,perf_counter()-begin,len(points)-1,len(np.unique(edge)),complete])
    return first,vec,diag,elapsed


def replay(i):
    d,banks = read(i),read(i,'bank')
    entries = []
    for t in samples(d):
        k = t*100-60
        hulls = np.stack([getattr(banks,arm)[:,k//5,12:14] for arm in ARMS])
        entries.append(compute(d,hulls,k))
    f,v,z,time = map(np.stack,zip(*entries))
    np.savez(CACHE/f'positions_{i}.npz',full=f,delete=v,diag=z,time=time)
    return d.name


def proposals(i):
    with np.load(CACHE/f'positions_{i}.npz') as f:
        return {k:f[k] for k in f.files}


if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    run(replay)
