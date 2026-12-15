"""Follow-up conditional motion experiment. No previous position is used to seed a location."""
from scene import np,pd,njit,gap,ARMS,read,run,samples,solve,G,CACHE,OUT,norm,RHO,perf_counter
from proposals import bridge,proposals
from motion import packet,fit
from audit import trajectory

NAMES = ('motion','short','long','no_bias','cv','static','velocity','bank','union')


@njit(cache=True,nogil=True)
def offsets(imu,lever,k,states):
    # Relative tag positions over 2 s. Set all terminal positions to zero.
    start = states.copy()
    start[:,12:15] = 0.
    return trajectory(start,imu[k-200:k],lever,True)[0]


@njit(cache=True,nogil=True)
def position(origin,motion,tau,a,b,y,diff,sigma,free):
    init = np.zeros((5,3))
    init[2:] = np.eye(3)
    init[0] = origin
    J = np.zeros((len(y),4))
    if free:
        J[:,0] = tau
    pos,_ = solve(init,motion,J,a,b,y,diff,sigma,6 if free else 3,15)
    return pos[0,:2].copy()


def deleted(d,k,n,rel,hull,free=False,force=False):
    s,e = np.searchsorted(d.idx,[k-n,k],side='right')
    idx = d.idx[s:e]-k
    tau = .01*idx
    edge = d.pair[s:e]
    y = d.y[s:e]
    a,b = d.nodes[d.a[s:e]],d.nodes[d.b[s:e]]
    delta = rel[idx+200]
    def apply(mask):
        if mask.sum()<6 or np.ptp(tau[mask])<.005*n:
            return None
        x,z = a[mask],b[mask]
        origin = np.unique(np.vstack([x,z]),axis=0).mean(0)
        return position(origin,delta[mask],tau[mask],x,z,y[mask],d.diff,d.sigma,free)
    first = apply(np.ones(len(y),dtype=bool))
    if first is None:
        return None
    cloud = [first]
    if force or norm(gap(hull,first))>RHO:
        for link in np.unique(edge):
            p = apply(edge!=link)
            if p is None:
                return np.asarray([first])
            cloud.append(p)
    return np.asarray(cloud)


def cold_cloud(d,k):
    data,edge = packet(d,k)
    points = []
    for link in [-1,*np.unique(edge)]:
        val = fit(d,tuple(x[edge!=link] for x in data))
        if val is None:
            return None
        points.append(val[0][0])
    return np.array(points)


def compute(d,k,old,prior):
    # One new and one matched old solver per arm. Return old positions only to the geometry step.
    res = np.zeros((2,len(NAMES),2,2))
    cold = None
    for j,arm in enumerate(ARMS):
        b = getattr(old,arm)[:,k//5]
        hull = np.ascontiguousarray(b[:,12:14])
        winner = b[:,24].argmin()
        state = b[winner]
        clean = state.copy()
        clean[15:21] = 0.
        offset = offsets(d.imu,d.lever,k,np.vstack([b,clean]))
        tags = offset[:,winner]
        stationary = np.repeat(tags[-1:],201,axis=0)
        t = .01*np.arange(-200,1)[:,None]
        configs = [(100,tags),(50,tags),(200,tags),(100,offset[:,-1]),
                   (100,stationary+t*state[9:12]),(100,stationary),(100,tags)]
        main = None
        for l,(n,motion) in enumerate(configs):
            data = deleted(d,k,n,motion,hull,l==6)
            if data is None:
                continue
            res[j,l,0] = gap(hull,data[0])
            if len(data)>1:
                res[j,l,1] = bridge(hull,data)
            if l==0:
                main = data
        if main is None or len(main)<2 or norm(res[j,0,1])<=RHO:
            continue
        groups = [main]
        for other in range(4):
            if other==winner:
                continue
            sub = deleted(d,k,100,offset[:,other],hull)
            if sub is None or len(sub)<2:
                break
            groups.append(sub)
        if len(groups)==4:
            res[j,7,1] = bridge(hull,np.vstack(groups))
        if norm(prior[j])>RHO:
            if cold is None:
                cold = cold_cloud(d,k)
            if cold is not None:
                assert norm(bridge(hull,cold)-prior[j])<1.e-6
                res[j,8,1] = bridge(hull,np.vstack([main,cold]))
    assert np.isfinite(res).all()
    return res


def run_cond(i):
    d,old = read(i),read(i,'bank')
    p = proposals(i)['delete']
    rows = np.stack([compute(d,t*100-60,old,p[l,:,0]) for l,t in enumerate(samples(d))])
    return rows


if __name__=='__main__':
    a = np.concatenate(run(run_cond))
    np.savez_compressed(OUT/'conditional.npz',v=a,modes=np.array(NAMES))
