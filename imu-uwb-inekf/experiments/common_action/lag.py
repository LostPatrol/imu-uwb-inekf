"""Matched, one-second, frozen-state Kalman smoother using future innovations only."""
from bank import ARMS, CACHE, JOBS, np, pd, aau, estimate, load, read, rotation, run
from score import gap, metrics, norm


def record(i):
    job = JOBS[i]
    d = aau(job) if isinstance(job,int) else load(job)
    old = read(i)
    corrections = {}
    for arm in ARMS:
        lag = np.full((4,old.t[-1]+1,9),np.nan)
        paths,states = estimate(d,arm,decay=3,lag=lag)
        np.testing.assert_allclose(states[:,old.t],getattr(old,arm),rtol=0,atol=1.e-12)
        np.testing.assert_array_equal(paths[:,100*old.t-60,4].argmin(0),getattr(old,arm+'win'))
        assert np.isfinite(lag[:,old.t]).all()
        corrections[arm] = lag
    rows = []
    ref = read(i,'ref')
    for arm in ARMS:
        for j in np.flatnonzero(ref.valid):
            t = old.t[j]
            w = getattr(old,arm+'win')[j]
            p = getattr(old,arm)[:,j,12:14].copy()
            x = ref.p[j]
            good = abs(np.angle(np.exp(1j*(getattr(old,arm+'yaw')[w,j]-ref.yaw[j]))))<=np.pi/12
            dx = corrections[arm][w,t]
            da = dx[6:9]
            dg = rotation(dx[:3])[1]@da
            for mode,delta in [('KA',da[:2]),('KG',dg[:2])]:
                target = p[w]+delta
                z = gap(p,target)
                sq,J,gain,ok,move,rem = metrics(p,x,w,good,z)
                rows.append(dict(source=d.source,unit=d.unit,name=d.name,arm=arm,t=t,start=5 if t<30 else 30,
                                 method=mode,sq=sq,J=J,gain=gain,ok=ok,move=move,rem=rem,
                                 target=norm(target-x)**2,directJ=float(good and norm(target-x)<=.2),
                                 distance=norm(z),step=norm(da[:2]-dg[:2])))
    return rows


if __name__=='__main__':
    data = pd.DataFrame([r for seq in run(record) for r in seq])
    data.to_pickle(CACHE/'lag.pkl')
