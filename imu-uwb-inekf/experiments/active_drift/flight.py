"""Post hoc ideal thrust-aligned maneuvers, and a prescribed 4 m horizontal transfer."""
from simulation import *


def thrust(a,axis):
    # Constant heading, rotate the vertical body axis into a-g.
    phi = np.arctan2(a,9.81)
    rotor = np.cross(I[2],axis)
    w = np.diff(phi)[:,None]*rotor/dt
    m = exp(.5*(phi[:-1]+phi[1:])[:,None]*rotor)
    acc = .5*(a[1:]+a[:-1])[:,None]*axis
    return np.ascontiguousarray(np.c_[mv(m.transpose(0,2,1),acc-G),w])


def family():
    yield 'hover',np.tile(np.r_[-G,Z],(500,1))
    t = np.linspace(0,1,501)
    for k in (1,2):
        pos = np.sin(np.pi*t)**4
        if k==2:
            pos *= np.cos(2*np.pi*t)
        a = np.r_[0.,np.diff(pos,n=2)/dt**2,0.]
        taper = np.sin(np.pi*t)**2
        a -= a.sum()*taper/taper.sum()
        assert abs(a.sum())<1.e-8
        for i,h in enumerate(np.pi*np.arange(4)/4):
            yield f'p{k}d{i}',thrust(a,[np.cos(h),np.sin(h),0.])


@njit(cache=True,nogil=True)
def windup(R,x,imu):
    for k in range(len(imu)):
        R,x,_ = propagate(R,x,imu[k])
    return x[3:6]


def mission():
    t = np.linspace(0,1,601)
    a = (60*t-180*t*t+120*t**3)
    # Discrete trapezoid endpoints have zero acceleration.
    a *= 4/(dt**2*(599.5-np.arange(600))@(.5*(a[1:]+a[:-1])))
    u = thrust(a,I[0])
    R,x,F = I,np.zeros(15),np.eye(15)
    for obs in u:
        R,x,A = propagate(R,x,obs)
        F = A[:15,:15]@F
    assert np.linalg.norm(x[3:6]-GOAL)+np.linalg.norm(x[:3])+np.linalg.norm(R-I)<1.e-8
    return u,F[6:9]


def monte(job):
    scene,act,u,mode,later,N = job
    name,anc,p0,sd = scene
    rng = np.random.default_rng(51038+int(name[1])*100+int(name[3])*10+int(name[5]))
    prior = rng.normal(size=(N,15))*sd
    noise = SIG*rng.normal(size=(N,len(IDX)))
    a,b = [np.ascontiguousarray(anc[c]) for c in IDS.T]
    y = ideal(p0,u,a,b,IDX,arm)
    start = exp(prior[:,:3])
    P = np.diag(np.r_[sd,Z]**2)
    Q = np.zeros((18,18))
    sig = np.full(len(IDX),SIG)
    errs = []
    for i in range(N):
        x0 = np.r_[prior[i,3:6],p0+prior[i,6:9],prior[i,9:],Z]
        R,x,C,_,rob,_ = forward(start[i],x0,P,Q,u,arm,IDX,a,b,True,y+noise[i],sig,mode,mode)
        errs.append(np.linalg.norm(windup(R,x,later)-p0-GOAL))
    return pd.DataFrame(dict(scene=name,act=act,method=['ESKF','InEKF'][mode],seed=np.arange(N),err=errs))


if __name__=='__main__':
    later,H = mission()
    tick = perf_counter()
    choices,jobs = [],[]
    for scene in scenes():
        name,anc,p0,sd = scene
        if name[-1]!='1': continue
        vals = {}
        for act,u in family():
            P,_,_,_,R,x = planned(I,p0,u,anc,IDS,IDX,sd,SIG)
            assert np.linalg.norm(x[3:6]-p0)+np.linalg.norm(x[:3])+np.linalg.norm(R-I)<1.e-8
            vals[act] = np.sqrt(np.trace(H@P@H.T))
        best = min(vals,key=vals.get)
        choices.append(dict(scene=name,selected=best,**vals))
        for act,u in family():
            if act in {best,'hover','p1d0','p1d2'}:
                for m in (0,1):
                    jobs.append((scene,act,u,m,later,96))
    tab = pd.DataFrame(choices)
    print(tab.round(3).to_string(index=False),perf_counter()-tick,flush=True)
    tab.to_csv(OUT/'flight_plan.csv',index=False)
    with ThreadPoolExecutor(5) as pool:
        q = pd.concat(pool.map(monte,jobs),ignore_index=True)
    q.to_csv(OUT/'flight.csv.gz',index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
    e = q.groupby(['scene','act','method']).err.apply(lambda x:np.sqrt(np.mean(x*x))).unstack()
    print(e.groupby('act').mean(),perf_counter()-tick)
