"""Disjoint packet blocks. The frozen IMU states are shared, so evidence is correlated."""
from bank import ARMS, CACHE, JOBS, np, pd, read, run
from align import window, predict, paths, MODES
from score import gap, norm, metrics

CASES = ('past','future','jointPast','jointLag')


def targets(d,arm,j):
    # Each block spans exactly 1 s on the 100 Hz grid. The middle block
    # contains the readout packet, the last block starts strictly later.
    k = 100*d.t[j]-60
    st = np.ascontiguousarray(getattr(d,arm)[:,j])
    tags = paths(d,k,st)
    out = np.empty((len(MODES),3,2))
    for l,(width,lo,hi) in enumerate([(200,-2.,-1.),(100,-1.,0.),(-200,0.,1.)]):
        st,w,q,args,_ = window(d,arm,j,width,tags)
        tau = args[0]
        take = (tau>lo)&(tau<=hi)
        reduced = tuple(a[take] if isinstance(a,np.ndarray) else a for a in args)
        for b,m in enumerate(MODES):
            src = q if m!='C' else tags[200]+tau[:,None,None]*st[:,9:12]
            out[b,l] = predict(st,w,src[take],reduced,m)[:2]
        if not np.any(take):
            out[:,l] = np.nan
    return out


def decision(p,centers):
    if not np.isfinite(centers).all():
        return np.zeros(2)
    # The convex hull of all differences is C - U.
    return gap((p[:,None]-centers[None]).reshape(-1,2),np.zeros(2))


def record(i):
    d = read(i)
    decisions = {arm: np.array([targets(d,arm,j) for j in range(len(d.t))]) for arm in ARMS}
    check = read(i,'fit')
    for arm in ARMS:
        z = decisions[arm][:,:,1]
        valid = np.isfinite(z).all(axis=-1)
        np.testing.assert_allclose(z[valid],getattr(check,arm)[:,0,:,:2][valid],atol=1.e-10)
    ref = read(i,'ref')
    rows = []
    for arm in ARMS:
        for j in np.flatnonzero(ref.valid):
            t = d.t[j]
            p = getattr(d,arm)[:,j,12:14].copy()
            x = ref.p[j]
            win = getattr(d,arm+'win')[j]
            good = abs(np.angle(np.exp(1j*(getattr(d,arm+'yaw')[win,j]-ref.yaw[j]))))<=np.pi/12
            for case,idx in zip(CASES,[[0],[2],[0,1],[1,2]]):
                s = dict(source=d.source,unit=d.unit,name=d.name,arm=arm,t=t,start=5 if t<30 else 30,
                         case=case,h=norm(gap(p,x)),win=norm(p[win]-x),
                         base_sq=norm(p[win]-x)**2,base_J=float(good and norm(p[win]-x)<=.2))
                for mode,est in zip(MODES,decisions[arm][j]):
                    centers = est[idx]
                    z = decision(p,centers)
                    s[mode] = norm(z)
                    s[mode+'_empty'] = not np.isfinite(centers).all()
                    for col,val in zip(('sq','J','gain','ok','move','rem'),metrics(p,x,win,good,z)):
                        s[mode+'_'+col] = val
                rows.append(s)
    return rows


if __name__=='__main__':
    rows = run(record)
    df = pd.DataFrame([r for seq in rows for r in seq])
    df.to_pickle(CACHE/'blocks.pkl')
    print('No data:',df.D_empty.sum())
