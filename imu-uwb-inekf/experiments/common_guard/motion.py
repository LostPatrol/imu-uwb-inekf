"""Two-second causal position proposals, with the same bias vector over the window."""
from scene import np,njit,rotation,seed,solve,G,P0,norm

STD = np.sqrt(P0.diagonal()[9:15]).copy()


@njit(cache=True)
def skew(x):
    a,b,c = x
    return np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])


@njit(cache=True,nogil=True)
def inertial(imu,lever):
    # Backwards from the IMU origin, gravity omitted. Left-trivialized attitude derivative.
    n = len(imu)
    R = np.eye(3)
    W = np.zeros((3,3))
    H,V = np.zeros((3,6)),np.zeros((3,6))
    p,v = np.zeros(3),np.zeros(3)
    z = np.empty((n+1,3))
    J = np.zeros((n+1,3,6))
    z[n] = lever
    for i in range(n-1,-1,-1):
        A,L = rotation(-.01*imu[i,3:])
        B,T = rotation(-.005*imu[i,3:])
        mid = R@B
        acc = mid@imu[i,:3]
        K = np.empty((3,6))
        K[:,:3] = -skew(acc)@(W+.005*R@T)
        K[:,3:] = -mid
        p += -.01*v+.00005*acc
        v -= .01*acc
        H += -.01*V+.00005*K
        V -= .01*K
        W += .01*R@L
        R = R@A
        arm = R@lever
        z[i] = p+arm
        J[i] = H
        J[i,:,:3] -= skew(arm)@W
    return z,J*STD


@njit(cache=True,nogil=True)
def cost(state,bias,F,grav,removed,z,J,late,a,b,y,diff,sigma,split):
    # state[:2] contains free time-affine coordinates. Both groups share physical p,v.
    dim = 18 if split else 15
    H = np.zeros((dim,dim))
    rhs = np.zeros(dim)
    h = np.empty(dim)
    r,u,w = np.empty(3),np.empty(3),np.empty(3)
    loss = .5*(bias@bias)
    for k in range(6):
        H[9+k,9+k] = 1.
        rhs[9+k] = -bias[k]
    for i in range(len(y)):
        offset = 5 if split and not late[i] else 2
        for k in range(3):
            r[k] = z[i,k]
            for l in range(6):
                r[k] += J[i,k,l]*bias[l]
        for k in range(3):
            u[k],w[k] = 0.,0.
            for l in range(3):
                u[k] += state[offset+k,l]*r[l]
                w[k] -= state[2+k,l]*removed[i,l]
        s = F[i,1]
        for k in range(3):
            r[k] = state[0,k]+s*state[1,k]+grav[i,k]+u[k]+w[k]
        dx,dy,dz = r[0]-a[i,0],r[1]-a[i,1],r[2]-a[i,2]
        pred = max(1.e-10,np.sqrt(dx*dx+dy*dy+dz*dz))
        h[0],h[1],h[2] = dx/pred,dy/pred,dz/pred
        if diff:
            dx,dy,dz = r[0]-b[i,0],r[1]-b[i,1],r[2]-b[i,2]
            length = max(1.e-10,np.sqrt(dx*dx+dy*dy+dz*dz))
            h[0],h[1],h[2] = dx/length-h[0],dy/length-h[1],dz/length-h[2]
            pred = length-pred
        for k in range(3):
            h[3+k] = s*h[k]
            m,l = (k+1)%3,(k+2)%3
            h[6+k] = w[m]*h[l]-w[l]*h[m]
            temp = u[m]*h[l]-u[l]*h[m]
            if offset==2:
                h[6+k] += temp
            if split:
                h[15+k] = temp if offset==5 else 0.
            r[k] = state[offset,k]*h[0]+state[offset+1,k]*h[1]+state[offset+2,k]*h[2]
        for k in range(6):
            h[9+k] = r[0]*J[i,0,k]+r[1]*J[i,1,k]+r[2]*J[i,2,k]
        e = y[i]-pred
        c = .25*(e/sigma)**2
        loss += 2.*np.log1p(c)
        weight = 1./((1.+c)*sigma*sigma)
        for k in range(dim):
            rhs[k] += weight*h[k]*e
            for l in range(k+1):
                H[k,l] += weight*h[k]*h[l]
    for k in range(dim):
        for l in range(k):
            H[l,k] = H[k,l]
    return loss,H,rhs


@njit(cache=True,nogil=True)
def move(state,bias,step):
    test = state.copy()
    test[0] += step[:3]
    test[1] += step[3:6]
    test[2:5] = rotation(step[6:9])[0]@state[2:5]
    if len(step)>15:
        test[5:] = rotation(step[15:])[0]@state[5:]
    return test,bias+step[9:15]


@njit(cache=True,nogil=True)
def polish(state,bias,args,split,iters):
    loss,H,rhs = cost(state,bias,*args,split)
    lam = 1.e-4
    for _ in range(iters):
        M = H.copy()
        for j in range(len(rhs)):
            M[j,j] += lam*(1.+H[j,j])
        dx = np.linalg.solve(M,rhs)
        if dx@dx<1.e-14:
            break
        test,g = move(state,bias,dx)
        new,L,f = cost(test,g,*args,split)
        if new<loss:
            loss,H,rhs,state,bias = new,L,f,test,g
            lam = max(lam*.3,1.e-10)
        else:
            lam *= 10.
    return state,bias,loss


def packet(d,k):
    part = slice(*np.searchsorted(d.idx,[k-200,k],side='right'))
    index = d.idx[part]-k
    z,J = inertial(d.imu[k-200:k],d.lever)
    return (index*.01,z[index+200],J[index+200],d.nodes[d.a[part]],d.nodes[d.b[part]],
            d.y[part]),d.pair[part]


def fit(d,data,check=False):
    tau,z,J,a,b,y = data
    if len(y)<10 or tau.max()-tau.min()<1.:
        return None
    args = a,b,y,d.diff,d.sigma
    base,grav,initial,coarse = seed(tau,z,*args,2.)
    F,C,X,mu,scale = base
    design = np.c_[F[:,1],X]
    cold,loss = solve(initial,grav,design,*args,9,15)
    f = np.array([1.,-mu/scale])
    def position(s):
        return f@s[:2]-s[2:5]@(f@C)
    inp = (F,grav,F@C,z,J,tau>-1.,*args)
    state = np.vstack([cold,cold[2:]])
    joint,q,v = polish(state,np.zeros(6),inp,False,10)
    # Nested relaxation. Give both versions another ten iterations from this same point.
    shared,w,m = polish(joint,q,inp,False,10)
    joint[5:] = joint[2:5]
    shared[5:] = shared[2:5]
    broken,g,loose = polish(joint,q,inp,True,10)
    assert loose<=v+1.e-7 and m<=v+1.e-7
    # Radio-only CV fit to the tag. Terminal lever uses the common fitted attitude.
    cv = design.copy()
    cv[:,1:] = 0.
    init = initial.copy()
    init[:2] = F.T@coarse/len(y)
    line,r = solve(init,np.zeros_like(grav),cv,*args,6,15)
    ans = np.stack([position(shared),position(cold),position(broken),
                    f@line[:2]-shared[2:5]@d.lever])
    diag = np.r_[w*STD,loss,v,m,loose,r,len(y)]
    assert np.isfinite(ans).all() and np.isfinite(diag).all()
    if check:
        return inp,state,shared,w,broken,g
    return ans[:,:2],diag
