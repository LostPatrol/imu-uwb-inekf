"""Existing mid-restart episodes. Artificial outage, no claim of intervention."""
from geometry import *
from scipy.stats import norm
from scipy.optimize import least_squares
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
H = 500


def witness(d):
    row,_ = g.solve(d,'joint')
    x,seed,axis,_ = d.profile
    raw = pd.read_csv(g.UTIL/'csv-data'/d.name.split('-')[0]/(d.name+'.csv'),
                      usecols=['t_tdoa','idA','idB','tdoa_meas'])
    r = raw[['t_tdoa','idA','idB','tdoa_meas']].dropna().to_numpy(float)
    if 'tdoa2' in d.name:
        r = r[(r[:,2]-r[:,1])%8==1]
    r = r[(r[:,0]>=d.mid)&(r[:,0]<=d.mid+5)]
    anc = np.load(g.UTIL/'survey-results'/('anchor_'+d.name.split('-')[0]+'.npz'))['an_pos']
    d.a,d.b = anc[r[:,1].astype(int)],anc[r[:,2].astype(int)]
    d.y = r[:,3]
    d.idx = np.ceil(100*(r[:,0]-d.mid)-1.e-9).astype(int)
    d.five = len(r)
    d.sigma = np.full(len(r),.1)
    l,r = x[12:]-.005*axis,x[12:]+.005*axis
    rm,jm,_ = g.model(d,x[:12],seed,l)
    rp,jp,_ = g.model(d,x[:12],seed,r)
    dx = np.zeros(12)
    dx[3:9] = np.linalg.lstsq(jm[:,3:9]+jp[:,3:9],rm-rp,rcond=1.e-9)[0]
    rl,_,L = g.model(d,x[:12]-dx,seed,l)
    rr,_,U = g.model(d,x[:12]+dx,seed,r)
    D = np.linalg.norm(rl-rr)
    imu = d.avg[H:]
    sep = np.linalg.norm(terminal(L,imu)-terminal(U,imu))
    # Diagnostic only. Recover world acceleration of first hypothesis for actual angular input.
    rot = L[0]@g.chain(imu,l)[0][:-1]@exp(.5*dt*(imu[:,3:]-l))
    acc = mv(rot,imu[:,:3]-L[4])+G
    s = (np.arange(len(acc))+.5)*dt
    dv = dt*acc.sum(0)
    disp = dt*(10-s)@acc
    rms = np.sqrt(np.mean(np.sum(acc**2,axis=1)))
    worst,optimal = worst_pair(L,U,imu[:,3:],disp,dv,rms)
    alt = np.c_[mv(rot.transpose(0,2,1),optimal-G)+L[4],imu[:,3:]]
    hit = np.linalg.norm(terminal(L,alt)-terminal(U,alt))
    assert worst>=sep-1.e-7 and abs(hit-worst)<1.e-7
    return dict(name=d.name,n=d.five,fit=row['ok'],D=D,radio_rms=.1*D/np.sqrt(d.five),
                dp=2*np.linalg.norm(dx[6:9]),dv=2*np.linalg.norm(dx[3:6]),
                theta=g.angle(g.chain(imu,l)[0][-1].T@g.chain(imu,r)[0][-1]),sep=sep,
                budget=rms,disp=np.linalg.norm(disp),worst=worst,hit=hit,
                **{f'e{mm}':norm.cdf(-D*50/mm) for mm in (50,100,150,360)})


def replay(d,delta=0.,cross=False):
    # 0.6 s TDoA prefix; historical bias and pre-midpoint tilt only.
    sp = d.idx<=60
    a,b = d.a[sp],d.b[sp]
    def cost(z):
        q = z[:3]+(.01*d.idx[sp,None]-.6)*z[3:]
        return np.linalg.norm(q-b,axis=1)-np.linalg.norm(q-a,axis=1)-d.y[sp]
    fit = least_squares(cost,np.r_[a.mean(0),Z],loss='soft_l1',f_scale=.2)
    R = exp(delta*I[2])@np.array(d.meta['R0'])
    x = np.r_[fit.x[3:],fit.x[:3]-R@arm,d.history,Z,Z]
    P = np.diag(np.repeat([.08,.45,.3,.015,.15,0.],3)**2)
    P[2,2] = .55**2
    Q = dt*np.diag(np.repeat([.005,.08,0.,.0001,.002,0.],3)**2)
    m = (d.idx>60)&(d.idx<=560)
    out = []
    for mode,reset in ([(0,0),(0,1),(1,0),(1,1)] if cross else [(0,0),(1,1)]):
        A,z,C,_,rob,_ = forward(R,x,P,Q,d.avg[60:560],arm,d.idx[m]-60,d.a[m],d.b[m],
                                True,d.y[m],d.sigma[m],mode,reset)
        C = C[:15,:15]
        state = (A,z[:3],z[3:6],z[6:9],z[9:12])
        B,_,_ = future(6.,Z,Z,1.5,A)
        robust,nom,_ = design(C,B)
        # Score after risk computation. Real acceleration and rotation need not meet design assumptions.
        p = terminal(state,d.avg[560:1160])
        method = 'EG'[mode]+'EG'[reset] if cross else ['ESKF','InEKF'][mode]
        out.append(dict(name=d.name,method=method,fit=fit.success,
                        n=m.sum(),down=rob,now=np.sqrt(np.trace(C[6:9,6:9])),
                        bias=np.trace(C[9:,9:]),gyro=np.trace(C[9:12,9:12]),
                        nom=nom,robust=robust,err=np.linalg.norm(p-d.truth[1160]),
                        start=np.linalg.norm(z[3:6]-d.truth[560]),
                        angle=g.angle(A.T@d.ref(5.6).as_matrix())))
    return out


def one(name):
    d = g.load(name)
    results = replay(d)
    return results,witness(d) if name in original else None


if __name__=='__main__':
    batch = pd.read_csv(g.OUT/'batch.csv')
    original = set(batch.loc[batch.site=='UTIL','name'])
    names = sorted(f.stem for f in (g.UTIL/'csv-data').glob('const*/*.csv'))
    assert len(names)==79
    tick = perf_counter()
    rows,checks = [],[]
    with ThreadPoolExecutor(4) as pool:
        for i,(r,w) in enumerate(pool.map(one,names)):
            rows.extend(r)
            if w is not None:
                checks.append(w)
            if i%10==0:
                print(i,round(perf_counter()-tick,1),flush=True)
    assert len(checks)==16
    for data,file in [(rows,'real'),(checks,'witness')]:
        df = pd.DataFrame(data)
        df.to_csv(OUT/(file+'.csv'),index=False,float_format='%.13g')
        print(df.median(numeric_only=True))
    print('elapsed',perf_counter()-tick)
