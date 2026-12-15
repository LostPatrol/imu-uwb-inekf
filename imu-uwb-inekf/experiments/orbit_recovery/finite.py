"""Prior-free finite recovery. Only packets through the proposed launch time enter a fit."""
from stream import np, njit, norm, rotation
from audit import trajectory

G = np.array([0.,0.,-9.81])


def preintegrate(imu,lever):
    # Terminal IMU frame, zero terminal velocity and position. Remove known gravity.
    st = np.zeros((1,26))
    st[0,:9] = np.eye(3).reshape(-1)
    tau = np.arange(-len(imu),1)*.01
    tags = trajectory(st,imu,lever,True)[0][:,0]
    return tags-.5*tau[:,None]**2*G


def profile(tau,z):
    mu = tau.mean()
    scale = tau.std()
    if scale<1.e-8:
        raise ValueError('at least two distinct times required')
    F = np.c_[np.ones(len(tau)),(tau-mu)/scale]
    C = F.T@z/len(z)
    return F,C,z-F@C,mu,scale


def leverage(X,f,r):
    # Mean squared training disagreement; target is one vector, in 3D.
    M = X.T@X/len(X)
    M = np.trace(M)*np.eye(3)-M
    val,U = np.linalg.eigh(M)
    null = val<=max(val[-1]*1.e-11,1.e-16)
    if np.any(null) and np.max(norm(np.cross(U[:,null].T,r)))>1.e-9:
        return np.inf
    W = U[:,~null]/np.sqrt(val[~null])
    B = (r@r)*np.eye(3)-np.outer(r,r)
    top = max(0.,np.linalg.eigvalsh(W.T@B@W)[-1]) if W.size else 0.
    return np.sqrt(f@f+top)


@njit(cache=True,nogil=True)
def equations(pos,D,F,a,b,y,diff,sigma,dim):
    # Predicted tag is pos[0]+f*pos[1]+D+pos[2:]@X.
    loss = 0.
    H = np.zeros((dim,dim))
    rhs = np.zeros(dim)
    h = np.empty(9)
    for j in range(len(y)):
        s = F[j,0]
        u,v,w = F[j,1],F[j,2],F[j,3]
        A = pos[2,0]*u+pos[2,1]*v+pos[2,2]*w
        B = pos[3,0]*u+pos[3,1]*v+pos[3,2]*w
        C = pos[4,0]*u+pos[4,1]*v+pos[4,2]*w
        X = pos[0,0]+s*pos[1,0]+D[j,0]+A
        Y = pos[0,1]+s*pos[1,1]+D[j,1]+B
        Z = pos[0,2]+s*pos[1,2]+D[j,2]+C
        dx,dy,dz = X-a[j,0],Y-a[j,1],Z-a[j,2]
        pred = max(1.e-10,np.sqrt(dx*dx+dy*dy+dz*dz))
        h[0],h[1],h[2] = dx/pred,dy/pred,dz/pred
        if diff:
            dx,dy,dz = X-b[j,0],Y-b[j,1],Z-b[j,2]
            r = max(1.e-10,np.sqrt(dx*dx+dy*dy+dz*dz))
            h[0],h[1],h[2] = dx/r-h[0],dy/r-h[1],dz/r-h[2]
            pred = r-pred
        if dim>=6:
            for k in range(3):
                h[3+k] = s*h[k]
        if dim==9:
            h[6],h[7],h[8] = B*h[2]-C*h[1], C*h[0]-A*h[2], A*h[1]-B*h[0]
        err = y[j]-pred
        cost = .25*(err/sigma)**2
        loss += 2.*np.log1p(cost)
        weight = 1./(sigma*sigma*(1.+cost))
        for k in range(dim):
            rhs[k] += weight*h[k]*err
            for l in range(k+1):
                H[k,l] += weight*h[k]*h[l]
    for k in range(dim):
        for l in range(k):
            H[l,k] = H[k,l]
    return loss,H,rhs


@njit(cache=True,nogil=True)
def solve(pos,D,F,a,b,y,diff,sigma,dim,iters):
    # Levenberg damping, no attraction to the parent filter's pose.
    loss,H,rhs = equations(pos,D,F,a,b,y,diff,sigma,dim)
    lam = 1.e-3
    for _ in range(iters):
        M = H.copy()
        for j in range(dim):
            M[j,j] += lam*(1.+H[j,j])
        step = np.linalg.solve(M,rhs)
        if step@step<1.e-14:
            break
        trial = pos.copy()
        trial[0] += step[:3]
        if dim>=6:
            trial[1] += step[3:6]
        if dim==9:
            trial[2:] = rotation(step[6:])[0]@pos[2:]
        v,L,f = equations(trial,D,F,a,b,y,diff,sigma,dim)
        if v<loss:
            pos,loss,H,rhs = trial,v,L,f
            lam = max(lam*.3,1.e-9)
        else:
            lam *= 10.
    return pos,loss


def seed(tau,z,a,b,y,diff,sigma,H):
    # Fit short radio-only tag centroids, then align them to preintegrated IMU.
    origin = np.unique(np.vstack([a,b]),axis=0).mean(0)
    empty = np.zeros((len(y),4))
    const = np.vstack([origin,np.zeros(3),np.eye(3)])
    centers = np.searchsorted(tau,np.linspace(-H,0.,7),side='right')
    centers[0],centers[-1] = 0,len(y)
    coarse = np.empty((len(y),3))
    for start,end in zip(centers[:-1],centers[1:]):
        if end<=start:
            continue
        part = slice(start,end)
        x,_ = solve(const,empty[part,:3].copy(),empty[part],a[part],b[part],
                    y[part],diff,sigma,3,9)
        coarse[part] = x[0]
    F,C,X,mu,scale = profile(tau,z)
    grav = .5*tau[:,None]**2*G
    target = coarse-grav
    f = F.T@target/len(y)
    U,_,V = np.linalg.svd((target-F@f).T@X)
    R = U@np.diag([1.,1.,np.linalg.det(U@V)])@V
    return (F,C,X,mu,scale),grav,np.vstack([f,R]),coarse


def back(pos,C,mu,scale):
    R = pos[2:].copy()
    p0,v0 = pos[:2]-C@R.T
    v = v0/scale
    return R,np.r_[v,p0-mu*v,np.zeros(9)]


def pack(R,x,C,mu,scale):
    return np.vstack([x[3:6]+mu*x[:3],scale*x[:3],R])+np.vstack([C@R.T,np.zeros((3,3))])


def window(d,k,H=2.):
    n = int(round(H*100))
    part = slice(*np.searchsorted(d.idx,[k-n,k],side='right'))
    idx = d.idx[part]-k
    if len(idx)<10 or idx[-1]-idx[0]<n/2:
        return None
    tau = .01*idx
    z = preintegrate(d.imu[k-n:k],d.lever)[idx+n]
    a,b,y = d.nodes[d.a[part]],d.nodes[d.b[part]],d.y[part]
    args = a,b,y,d.diff,d.sigma
    basis,grav,initial,coarse = seed(tau,z,*args,H)
    F,C,X,mu,scale = basis
    design = np.c_[F[:,1],X]
    target = np.array([1.,-mu/scale])
    amp = leverage(X,target,-target@C)
    cold,loss = solve(initial,grav,design,*args,9,15)
    R,x = back(cold,C,mu,scale)
    return dict(finite=(R,x),design=design,C=C,mu=mu,scale=scale,grav=grav,args=args,
                F=F,initial=initial,coarse=coarse,amp=amp,loss=loss/len(y))


def variants(info,old,lever,extra=False):
    if info is None:
        return {}
    C,mu,scale = info['C'],info['mu'],info['scale']
    F,D,J,args = info['F'],info['grav'],info['design'],info['args']
    out = {'finite':info['finite']}
    R = old[:9].copy().reshape(3,3)
    x = old[9:24].copy()
    init = info['initial'].copy()
    # Only the initial basin changes. The cost, damping and iteration count match.
    local,_ = solve(pack(R,x,C,mu,scale),D,J,*args,9,15)
    out['local'] = back(local,C,mu,scale)
    init[2:] = R
    fixed,_ = solve(init,D,J,*args,6,15)
    out['fixed'] = back(fixed,C,mu,scale)
    cv = J.copy()
    cv[:,1:] = 0.
    init[:2] = F.T@info['coarse']/len(F)
    line,_ = solve(init,np.zeros_like(D),cv,*args,6,15)
    v = line[1]/scale
    out['line'] = (R,np.r_[v,line[0]-mu*v-R@lever,np.zeros(9)])
    if extra:
        out['coarse'] = back(info['initial'],C,mu,scale)
    return out
