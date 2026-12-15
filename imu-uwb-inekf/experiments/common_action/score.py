"""Offline scores. Decisions depend only on the bank and radio fits."""
from bank import ARMS, OUT, JOBS, np, pd, read, njit
from align import LENGTHS, MODES


@njit(cache=True)
def gap(p,x):
    """x minus its projection onto the convex hull, also for repeated positions."""
    best = x-p[0]
    for j in range(len(p)):
        for k in range(j):
            v = p[j]-p[k]
            u = x-p[k]
            denom = v@v
            if denom<=1.e-28:
                continue
            r = u-min(1.,max(0.,(u@v)/denom))*v
            if r@r < best@best:
                best = r
    # Segment minimizer is a hull projection iff it has a supporting plane.
    for j in range(len(p)):
        if (p[j]-x+best)@best>1.e-12:
            return np.zeros(2)
    return best


def norm(x):
    return np.sqrt((x*x).sum(axis=-1))


def metrics(p,x,w,good,delta):
    e = p-x
    z = norm(e+delta)
    gain = np.min(norm(e)**2-z**2)
    return (z[w]**2,float(good and z[w]<=.2), gain, float(gain>1.e-10),
            float(norm(delta)>1.e-6),float(norm(gap(p,x-delta))>.2))


def row(d,arm,j,length,st,win,yawerr,x,ests,nis):
    p = st[:,12:14].copy()
    t = d.t[j]
    h = norm(gap(p,x))
    e = norm(p-x)
    good = yawerr<=np.pi/12
    s = dict(source=d.source,unit=d.unit,name=d.name,arm=arm,t=t,start=5 if t<30 else 30,
             length=length,h=h,allerr=np.min(e),win=e[win],
             spread=norm(p-p.mean(0)).max(),velocity=norm(st[:,9:12]-st[:,9:12].mean(0)).max(),
             std=st[win,24],nis=nis,ga=norm(ests[2,:2]-ests[3,:2]),angle=norm(ests[3,2:]))
    s['base_sq'], s['base_J'] = e[win]**2, float(good and e[win]<=.2)
    for code,est in zip(MODES,ests):
        center = est[:2]
        z = gap(p,center)
        radius = norm(z)
        s[code] = radius
        s[code+'_target'] = norm(x-center)**2
        s[code+'_directJ'] = float(good and norm(x-center)<=.2)
        s[code+'_dir'] = 0. if radius<=1.e-6 else np.min((x-p)@z)/radius
        for name,val in zip(('sq','J','gain','ok','move','rem'),metrics(p,x,win,good,z)):
            s[code+'_'+name] = val
        # This pointwise equality checks the sign and factor of the minimax result.
        if radius>1.e-6:
            assert abs(s[code+'_gain']-(2*radius*s[code+'_dir']-radius**2))<1.e-8
    return s


def collect():
    rows = []
    for i in range(len(JOBS)):
        d,f,ref = read(i),read(i,'fit'),read(i,'ref')
        for arm in ARMS:
            for j in np.flatnonzero(ref.valid):
                st = getattr(d,arm)[:,j]
                win = getattr(d,arm+'win')[j]
                yawerr = abs(np.angle(np.exp(1j*(getattr(d,arm+'yaw')[win,j]-ref.yaw[j]))))
                for l,length in enumerate(LENGTHS):
                    rows.append(row(d,arm,j,length,st,win,yawerr,ref.p[j],
                                    getattr(f,arm)[j,l],getattr(f,arm+'nis')[j,l]))
    return pd.DataFrame(rows)


if __name__=='__main__':
    from bank import CACHE
    df = collect()
    df.to_pickle(CACHE/'scored.pkl')
    s = df.query('start==5 and length==100')
    print(s.assign(miss=s.win>.2,common=s.h>.2,allbad=s.allerr>.2).groupby(
        ['arm','source'])[['miss','common','allbad']].sum())
    k = [c for c in s if c.endswith(('_target','_sq'))]+['ga']
    panel = s.groupby(['arm','source','unit','name'])[k].mean()
    panel[k[:-1]] = panel[k[:-1]]**.5
    print(panel.groupby(['arm','source','unit']).mean().groupby(['arm','source']).mean().round(5).to_string())
