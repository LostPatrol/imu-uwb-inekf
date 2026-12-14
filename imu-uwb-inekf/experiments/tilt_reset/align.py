"""Short-range position integration alignment. Earth rate and IMU bias drift neglected."""
from study import *
from scipy.optimize import least_squares

def integrate(a,g,start,end,b):
    # Midpoint inertial integration in the body frame frozen at 'start'.
    n = int(round((end-start)*200))
    t = np.linspace(start,end,n+1)
    dt = (end-start)/n
    mid = .5*(t[1:]+t[:-1])
    omega = np.radians(sample(g,mid))-b[:3]
    u = 9.81*sample(a,mid)-b[3:]
    half = SO.from_rotvec(.5*omega*dt).as_matrix()
    change = SO.from_rotvec(omega*dt).as_matrix()
    B = np.empty((len(t),3,3))
    B[0] = np.eye(3)
    for i,M in enumerate(change):
        B[i+1] = B[i]@M
    force = np.einsum('ijk,ik->ij',B[:-1]@half,u)
    v = np.vstack((np.zeros(3),np.cumsum(force*dt,axis=0)))
    p = np.vstack((np.zeros(3),np.cumsum(.5*(v[1:]+v[:-1])*dt,axis=0)))
    return t,B,v,p

def position_alignment(arr,end,base,duration=3.):
    a,g,y,A,l,var = arr
    t,B,v,p = integrate(a,g,end-duration,end,base[9:])
    tt = y[:,0:1]-t[0]
    disp = sample(np.c_[t,p+B@l],y[:,0])
    gravity = -.5*9.81*c.Z*tt**2
    anchor0,anchor1 = A[y[:,1].astype(int)],A[y[:,2].astype(int)]
    sigma = np.sqrt(var)
    def residual(q,ia,ib):
        d0,d1 = q-ia,q-ib
        r0 = np.maximum(np.linalg.norm(d0,axis=1),1.e-9)
        r1 = np.maximum(np.linalg.norm(d1,axis=1),1.e-9)
        return r1-r0,d1/r1[:,None]-d0/r0[:,None]
    # Radio-only snapshots seed a Wahba fit after eliminating p0 and v0.
    obs = []
    nbin = 12 if duration==3. else 5
    for i in range(nbin):
        use = ((tt[:,0]>=i*duration/nbin)&(tt[:,0]<(i+1)*duration/nbin))
        if use.sum()<8:
            continue
        def r(pos):
            return (residual(pos,anchor0[use],anchor1[use])[0]-y[use,3])/sigma
        pos = least_squares(r,A.mean(0),loss='huber',f_scale=2.,max_nfev=30).x
        obs.append(np.r_[tt[use].mean(),pos-gravity[use].mean(0),disp[use].mean(0)])
    m = np.array(obs)
    assert len(m)>=4
    V = np.c_[np.ones(len(m)),m[:,0]]
    left = np.linalg.pinv(V)
    Z = np.eye(len(m))-V@left
    H = (Z@m[:,1:4]).T@(Z@m[:,4:7])
    U,s,Vh = np.linalg.svd(H)
    wahba = U@np.diag([1.,1.,np.sign(np.linalg.det(U@Vh))])@Vh
    tilt = vec2angles(vqf_direction(a,g,end))
    seeds = [wahba]+[SO.from_euler('xyz',np.r_[tilt,angle]).as_matrix()@B[-1].T
                    for angle in np.arange(4)*np.pi/2]
    candidates = []
    for seed in seeds:
        pv = left@(m[:,1:4]-m[:,4:7]@seed.T)
        def evaluate(x,jac=False):
            rr = SO.from_rotvec(x[:3]).as_matrix()@seed
            d = disp@rr.T
            q = x[3:6]+tt*x[6:9]+gravity+d
            r,h = residual(q,anchor0,anchor1)
            if jac:
                jl = c.rot(x[:3])[1].T
                return np.column_stack((np.cross(d,h)@jl,h,tt*h))/sigma
            return (r-y[:,3])/sigma
        sol = least_squares(evaluate,np.r_[np.zeros(3),pv.ravel()],jac=lambda x:evaluate(x,True),
                            loss='huber',f_scale=2.,max_nfev=70,ftol=1.e-10,xtol=1.e-10)
        R0 = SO.from_rotvec(sol.x[:3]).as_matrix()@seed
        candidates.append((sol.cost,sol,R0))
    idx = int(np.argmin([s[0] for s in candidates]))
    cost,best,R0 = candidates[idx]
    R = R0@B[-1]
    pos = best.x[3:6]+duration*best.x[6:9]-.5*duration**2*9.81*c.Z+R0@p[-1]
    vel = best.x[6:9]-duration*9.81*c.Z+R0@v[-1]
    baseout = np.r_[SO.from_matrix(R).as_euler('xyz'),vel,pos,base[9:]]
    # Derivative check independent of the Huber weights, using the last chart.
    test = np.r_[[.33,-.18,.64],best.x[3:]]
    num = np.column_stack([(evaluate(test+e)-evaluate(test-e))/2.e-6 for e in 1e-6*np.eye(9)])
    err = np.max(abs(num-evaluate(test,True)))
    assert err<2e-5
    return baseout,dict(packets=len(y),brief=cost/len(y),winner=idx,converged=int(best.success),
                       nfailed=sum(not u[1].success for u in candidates),gap=max(s[0] for s in candidates)-cost,
                       jacerr=err,first=s[0],second=s[1],third=s[2])
