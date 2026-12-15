"""Causal terminal alignment on raw radio. No reference, no feedback to the bank."""
from bank import ARMS, CACHE, njit, np, read, rotation, run, trajectory

# D = position, V adds velocity, A adds equal attitude increments, G = common
# left action, W = selected member alone, C = constant-velocity control.
MODES = ('D','V','A','G','W','C')
# Positive lengths use the past. Negative lengths use centered windows of
# the same total duration, released half a window later.
LENGTHS = (100,50,200,-100,-200)
SD = np.array([.30,.30,.30,.45,.45,.45,.08,.08,.55])


@njit(cache=True)
def normal(x, size, offset, base, tau, a, b, diff, y, sigma):
    Q, J = rotation(x[6:])
    info = np.diag(1./SD**2)
    rhs = -x/(SD**2)
    loss = -.5*(x@rhs)
    h = np.empty(9)
    m = base.shape[1]
    for i in range(len(y)):
        for j in range(m):
            # q = offset + Q base + d + t u
            X,Y,Z = base[i,j]
            r = Q[0,0]*X+Q[0,1]*Y+Q[0,2]*Z
            s = Q[1,0]*X+Q[1,1]*Y+Q[1,2]*Z
            t = Q[2,0]*X+Q[2,1]*Y+Q[2,2]*Z
            X = offset[i,j,0]+r+x[0]+tau[i]*x[3]
            Y = offset[i,j,1]+s+x[1]+tau[i]*x[4]
            Z = offset[i,j,2]+t+x[2]+tau[i]*x[5]
            dx,dy,dz = X-a[i,0],Y-a[i,1],Z-a[i,2]
            pred = max(1.e-10,np.sqrt(dx*dx+dy*dy+dz*dz))
            h[0],h[1],h[2] = dx/pred,dy/pred,dz/pred
            if diff:
                dx,dy,dz = X-b[i,0],Y-b[i,1],Z-b[i,2]
                nb = max(1.e-10,np.sqrt(dx*dx+dy*dy+dz*dz))
                pred = nb-pred
                h[0],h[1],h[2] = dx/nb-h[0],dy/nb-h[1],dz/nb-h[2]
            if size>3:
                for l in range(3):
                    h[l+3] = tau[i]*h[l]
            if size>6:
                c0,c1,c2 = s*h[2]-t*h[1],t*h[0]-r*h[2],r*h[1]-s*h[0]
                for l in range(3):
                    h[l+6] = c0*J[0,l]+c1*J[1,l]+c2*J[2,l]
            err = y[i]-pred
            z = .25*(err/sigma)**2
            loss += 2.*np.log1p(z)/m
            w = 1./(m*sigma*sigma*(1.+z))
            for l in range(size):
                rhs[l] += w*err*h[l]
                for f in range(l+1):
                    info[l,f] += w*h[l]*h[f]
    for l in range(size):
        for f in range(l):
            info[f,l] = info[l,f]
    return loss, info, rhs


@njit(cache=True,nogil=True)
def fit(size, offset, base, tau, a, b, diff, y, sigma):
    x = np.zeros(9)
    loss, A, g = normal(x,size,offset,base,tau,a,b,diff,y,sigma)
    for _ in range(5):
        step = np.linalg.solve(A,g)
        if step@step<1.e-14:
            break
        for k in range(6):
            trial = x+step
            val,B,f = normal(trial,size,offset,base,tau,a,b,diff,y,sigma)
            if val<=loss:
                x,loss,A,g = trial,val,B,f
                break
            step *= .5
        else:
            break
    return x


def window(d, arm, j, length, tags=None):
    k = 100*d.t[j]-60
    lag = max(0,-length//2)
    part = slice(*np.searchsorted(d.idx,[k+lag-abs(length),k+lag],side='right'))
    st = np.ascontiguousarray(getattr(d,arm)[:,j])
    w = getattr(d,arm+'win')[j]
    if tags is None:
        tags = paths(d,k,st)
    idx = d.idx[part]-k
    q = tags[idx+max(LENGTHS)]
    args = (.01*idx,d.a[part],d.b[part],d.diff,d.y[part],d.sigma)
    return st,w,q,args,part


def predict(st,w,q,args,mode):
    tau = args[0][:,None,None]
    p,v = st[:,12:15],st[:,9:12]
    n = 9
    if mode in ('W','C'):
        p,v,q = p[w:w+1],v[w:w+1],q[:,w:w+1]
    c = p.mean(0)
    offset = c+.5*tau**2*np.array([0.,0.,-9.81])
    if mode in ('G','W'):
        offset = offset+tau*v.mean(0)
    if mode in ('D','V','A'):
        offset = offset+(p-c)+tau*v
        n = {'D':3,'V':6,'A':9}[mode]
    if mode=='C':
        # q is replaced outside by the current tag plus constant velocity
        n = 6
        offset = np.zeros_like(q)
    base = q-offset
    offset = np.ascontiguousarray(np.broadcast_to(offset,base.shape))
    x = fit(n,offset,base,*args)
    return np.r_[(c+x[:3])[:2],x[6:]]


def paths(d,k,st):
    back = trajectory(st,d.imu[k-max(LENGTHS):k],d.lever,True)[0]
    forward = trajectory(st,d.imu[k:k-min(LENGTHS)//2],d.lever,False)[0]
    np.testing.assert_allclose(back[-1],forward[0])
    return np.concatenate([back,forward[1:]])


def generate(i):
    d = read(i)
    data = {}
    for arm in ARMS:
        targets = np.empty((len(d.t),len(LENGTHS),len(MODES),5))
        nis = np.empty((len(d.t),len(LENGTHS)))
        for j,t in enumerate(d.t):
            k = 100*t-60
            st = np.ascontiguousarray(getattr(d,arm)[:,j])
            tags = paths(d,k,st)
            for u,length in enumerate(LENGTHS):
                st,w,q,args,part = window(d,arm,j,length,tags)
                r,S = getattr(d,arm+'innov')[w,part].T
                nis[j,u] = np.log1p(.25*r*r/S).mean() if len(r) else np.nan
                for l,mode in enumerate(MODES):
                    src = q if mode!='C' else tags[max(LENGTHS)]+args[0][:,None,None]*st[:,9:12]
                    targets[j,u,l] = predict(st,w,src,args,mode)
        assert np.isfinite(targets).all()
        data[arm] = targets
        data[arm+'nis'] = nis
    np.savez(CACHE/f'fit{i}.npz', **data)


if __name__=='__main__':
    run(generate)
