"""Exactly isolate the geometry supplied by *different* links in a causal window."""
from dataflow import ARMS, CACHE, OUT, np, pd, read, run, gap, norm
from bank import read as snapshot
from audit import trajectory
from evaluate import label

PRIOR = np.diag(1./np.array([.30,.30,.30,.45,.45,.45,.08,.08,.55])**2)


def factor(d,sel):
    # Map every TDoA to a common orientation per edge. TWR uses the identity.
    edges,g = np.unique(d.pair[sel],return_inverse=True)
    g = g.reshape(-1)
    a,b = d.edges[edges].T
    A = np.eye(len(d.nodes))[a]
    if d.diff:
        A = np.eye(len(d.nodes))[b]-A
    sign = np.where(d.a[sel]<=d.b[sel],1.,-1.)
    return g,A,sign


def separate(g,A,Y,weight):
    # Direct orthogonal decomposition into within-edge and between-edge
    # contrasts. Every column of Y is in the same packet orientation.
    counts = np.bincount(g,weights=weight)
    means = np.zeros((len(A),Y.shape[1]))
    np.add.at(means,g,weight[:,None]*Y)
    means /= counts[:,None]
    within = np.sqrt(weight[:,None])*(Y-means[g])
    D = np.sqrt(counts[:,None])
    potentials,_,rank,_ = np.linalg.lstsq(D*A,D*means,rcond=1.e-10)
    cycle = D*(means-A@potentials)
    return within,cycle,len(A)-rank


def bound(q,nodes,A,g,idx,weight):
    # CDF summation-by-parts upper bound for the two translation columns.
    keep,rev = np.unique(idx,return_inverse=True)
    hist = np.zeros((len(A),len(keep)))
    np.add.at(hist,(g,rev.reshape(-1)),weight)
    counts = hist.sum(axis=1)
    cdfs = np.cumsum(hist/counts[:,None],axis=1)[:,:-1]
    pool = np.average(cdfs,weights=counts,axis=0)
    v = q[keep,None]-nodes
    U = (v/norm(v)[:,:,None])[:,:,:2]
    variation = norm(np.diff(U,axis=0))
    costs = abs(cdfs-pool)@variation
    limits = (abs(A)*costs).sum(axis=1)
    return counts@(limits**2)


def matrix(q,st,d,sel,idx,tau,A,g,sign):
    # Last column before the finite actions is the raw signed residual.
    v = q[:,None]-d.nodes
    dist = norm(v)
    unit = v/dist[:,:,None]
    edge = A[g]
    pred = np.sum(edge*dist[idx],axis=1)
    h = np.einsum('ia,iaj->ij',edge,unit[idx])
    offset = q[idx]-st[12:15]-tau[:,None]*st[9:12]-.5*tau[:,None]**2*np.array([0.,0.,-9.81])
    innovation = sign*d.y[sel]-pred
    F = np.c_[h,tau[:,None]*h,np.cross(offset,h),innovation]
    # These are differences of predictions only, never injected observations.
    shifts = np.array([[.2,0.,0.],[-.2,0.,0.],[0.,.2,0.],[0.,-.2,0.]])
    change = norm(v[:,:,None,:]+shifts[None,None,:,:])-dist[:,:,None]
    H = np.einsum('ia,iaj->ij',edge,change[idx])
    return np.c_[F,H]


def resolve(F,st,w,x,sigma):
    J = F[:,:9]/sigma
    r = F[:,9]/sigma
    delta = np.linalg.solve(J.T@J+PRIOR,J.T@r)[:2]
    p = st[:,12:14].copy()
    z = gap(p,p[w]+delta)
    gain = 2.*np.min((x-p)@z)-z@z
    return norm(z),gain,norm(p[w]+z-x),float(norm(gap(p,x-z))>.2)


def inspect(d,st,w,x,t,H,tags):
    k = t*100-60
    sel = slice(*np.searchsorted(d.idx,[k-H*100,k],side='right'))
    idx = d.idx[sel]-k+len(tags)-1
    tau = .01*(d.idx[sel]-k)
    g,A,sign = factor(d,sel)
    q = tags[:,w]
    Y = matrix(q,st[w],d,sel,idx,tau,A,g,sign)
    fixed = Y[:,9]
    W = 1./(1.+(.5*fixed/d.sigma)**2)
    out = dict(n=len(g),edges=len(A),xy=norm(st[w,12:14]-x),h=norm(gap(st[:,12:14].copy(),x)))
    for prefix,weights in [('plain',np.ones(len(g))),('rob',W)]:
        inside,cross,rank = separate(g,A,Y,weights)
        out['rank'] = rank
        direct = np.sqrt(weights[:,None])*Y
        both = np.vstack([inside,cross])
        limit = bound(q,d.nodes,A,g,idx,weights)
        energy = np.sum(cross[:,:2]**2)
        assert energy<=limit+1.e-8
        out[prefix+'Bound'] = limit
        for m,F in [('raw',direct),('link',inside),('extra',cross),('node',both)]:
            I = F[:,:2].T@F[:,:2]
            out[prefix+m] = np.trace(I)
            out[prefix+m+'Finite'] = np.sum(F[:,10:]**2)
            out[prefix+m+'Weak'] = np.linalg.eigvalsh(I)[0]
            if prefix=='rob':
                for name,val in zip(('step','gain','xy','after'),resolve(F,st,w,x,d.sigma)):
                    out[m+name] = val
    return out


def analyze(i):
    d = read(i)
    if not d.diff:
        return []
    bank = snapshot(i)
    assert d.name==bank.name
    states = read(i,'B')
    ref = read(i,'ref')
    rows = []
    for arm in ARMS:
        base = getattr(states,arm)
        for j,t in enumerate(bank.t):
            if not ref.ok[20*j]:
                continue
            st = np.ascontiguousarray(getattr(bank,arm)[:,j])
            w = base[:,j*20,4].argmin()
            np.testing.assert_allclose(st[:,12:15],base[:,j*20,:3],atol=1.e-10)
            k = 100*t-60
            tags = trajectory(st,d.imu[k-400:k],d.lever,True)[0]
            for H in [1,2,4]:
                stats = inspect(d,st,w,ref.p[20*j],t,H,tags)
                rows.append(dict(stats,source=d.source,protocol=label(d),unit=d.unit,name=d.name,arm=arm,t=t,H=H))
    return rows


def summarize(df):
    u = df.groupby(['arm','protocol','H','unit','name']).mean(numeric_only=True)
    u = u.groupby(['arm','protocol','H','unit']).mean()
    for p in ['rob','plain']:
        for suffix in ['','Finite']:
            u[p+'Fraction'+suffix] = u[p+'extra'+suffix]/u[p+'node'+suffix]
            u[p+'Retain'+suffix] = u[p+'node'+suffix]/u[p+'raw'+suffix]
    s = u.groupby(['arm','protocol','H']).mean()
    s.to_csv(OUT/'geometry.csv',float_format='%.11g')
    print(s.loc['GG'][['rank','plainFraction','plainRetain','plainFractionFinite',
                       'robFraction','robRetain','linkgain','extragain','nodegain']].round(6).to_string())


if __name__=='__main__':
    import sys
    if '--raw' in sys.argv:
        frame = pd.DataFrame([row for seq in run(analyze,workers=2) for row in seq])
        frame.to_csv(OUT/'cycles.csv.gz',index=False,float_format='%.11g',
                     compression={'method':'gzip','mtime':0})
    summarize(pd.read_csv(OUT/'cycles.csv.gz'))
