"""Local nominal terminal uncertainty; exact finite gyro-bias remainder audited separately."""
from scene import np,read,samples,run,OUT,norm,preintegrate,G
from motion import fit,packet,cost,skew,STD


def covariance(inp,state,bias,split):
    val,H,_ = cost(state,bias,*inp,split)
    F,grav,A,z,J,late,a,b,y,diff,sigma = inp
    tau = -np.sqrt(2.*np.maximum(0.,grav[:,2]/G[2]))
    f = np.array([1.,-tau.mean()/tau.std()])
    c = f@(F.T@z/len(z))
    T = np.zeros((2,len(H)))
    T[:,:6] = np.kron(f,np.eye(3))[:2]
    T[:,6:9] = skew(state[2:5]@c)[:2]
    s,U = np.linalg.eigh(H)
    M = T@U/np.sqrt(np.maximum(s,1.e-12))
    return M@M.T


def expansion(d,k,q,J,z,tau):
    b = STD*q
    bimu = d.imu[k-200:k].copy()
    bimu[:,:3] -= b[3:]
    bimu[:,3:] -= b[:3]
    idx = np.rint(tau*100).astype(int)
    exact = preintegrate(bimu,d.lever)[200+idx]
    actual = norm(exact-z-J@q)
    # Time-ordered product of rotations, second derivative bounded by (T |bg|)^2.
    tm = .01*(np.arange(200)+.5)
    w = tm*norm(b[:3])
    g = .5*norm(d.imu[k-200:k,:3][::-1])*w*w+norm(b[3:])*w
    bound = np.cumsum(np.cumsum(g)-.5*g)*.0001
    bound += .5*norm(d.lever)*((tm+.005)*norm(b[:3]))**2
    values = np.r_[0.,bound][-idx]
    assert (actual<=values+1.e-10).all()
    return actual.max(),values.max()


def calc(d,k):
    data,edge = packet(d,k)
    inp,state,shared,q,broken,g = fit(d,data,True)
    base = covariance(inp,shared,q,False)
    relaxed = covariance(inp,shared,q,True)
    diff = np.linalg.eigvalsh(relaxed-base)
    actual,bound = expansion(d,k,q,data[2],data[1],data[0])
    return np.r_[base.ravel(),relaxed.ravel(),actual,bound,d.sigma/np.sqrt(len(edge)),
                 diff[0],diff[1]]


def record(i):
    d = read(i)
    return np.array([calc(d,t*100-60) for t in samples(d)])


if __name__=='__main__':
    rows = np.concatenate(run(record))
    print('minimum eigen increment',rows[:,11].min(),'bias remainder',np.quantile(rows[:,8],[.5,.95,1.]))
    np.save(OUT/'sensitivity.npy',rows)
