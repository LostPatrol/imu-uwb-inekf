"""Additional measured reacquisitions and conditional information at actual TWR updates."""
from inputs import prepare, names, recovery_times, insane, OUT, np, pd
from evaluate import gaps
from transport import ARMS, run, P0, Q, radio, propagate, retract, invariant_shift, orbit, njit
from signed import effects


@njit(cache=True)
def trace(R,x,u,lever,idx,a,y,sigma,group,shift):
    P = P0.copy()
    record = np.full((len(y),15),np.nan)
    j = 0
    for k in range(len(u)):
        R,x,F = propagate(R,x,u[k])
        P = F@P@F.T+Q
        while j<len(idx) and idx[j]==k+1:
            pred,h = radio(R,x,lever,a[j],a[j],False)
            r = y[j]-pred
            l = P@h
            noise = sigma**2*max(1.,abs(r)/(2.*np.sqrt(sigma**2+h@l)))
            S = noise+h@l
            inc = l*(r/S)
            n = orbit(x,a[j],0.)[:15,0].copy()
            if not np.isfinite(P).all() or not np.isfinite(n).all():
                return record
            try:
                record[j,0] = n@np.linalg.solve(P[:15,:15].copy(),n)
            except Exception:
                return record
            record[j,2] = h[:15]@n
            A,w,L = retract(R,x,inc,group)
            if shift:
                L = invariant_shift(w-x)
            C = P-np.outer(l,l)/S
            if not shift:
                record[j,5:] = effects(R,x,inc,C,a[j])
            R,x = A,w
            P = L@C@L.T
            P = .5*(P+P.T)
            n = orbit(x,a[j],0.)[:15,0].copy()
            if not np.isfinite(P).all() or not np.isfinite(n).all():
                return record
            try:
                record[j,1] = n@np.linalg.solve(P[:15,:15].copy(),n)
            except Exception:
                return record
            record[j,3] = np.sqrt(inc[:3]@inc[:3])
            record[j,4] = x[0]
            j += 1
    return record


def single_anchor(d,arm,paths,cut,matched):
    # At most one row per update and branch. Only include true single-anchor epochs.
    stamps = d.r[:,0]
    stamp = stamps[(stamps>d.t[0])&(stamps<=d.t[-1])]
    counts = np.searchsorted(stamps,stamp,'right')-np.searchsorted(stamps,stamp)
    use = np.flatnonzero((counts==1)&(stamp<cut))
    for j in range(4):
        c,s = np.cos(j*np.pi/2),np.sin(j*np.pi/2)
        R = np.array([[c,-s,0],[s,c,0],[0,0,1]])@d.tilt
        x = np.r_[np.zeros(3),d.tag-R@d.lever,np.zeros(9)]
        data = trace(R,x,d.imu,d.lever,d.idx,d.a,d.y,d.sigma,int(arm[0]=='G'),arm[1]=='N')
        last = np.r_[np.diff(d.idx)>0,True]&np.isfinite(data[:,4])
        np.testing.assert_allclose(data[last,4],paths[j,d.idx[last],6],atol=1.e-6,rtol=1.e-6)
        for i in use:
            b,e,null,turn,_ = data[i,:5]
            valid = np.isfinite(data[i,:5]).all() and b>0. and e>0.
            if arm in ('GG','EE'):
                assert valid and np.isfinite(data[i,5:]).all()
                cols = [s+k for s in 'EG' for k in ('linear','quadratic','exact','residue','length')]
                item = dict(zip(cols,data[i,5:]))
                item['identity_error'] = abs(item[arm[0]+'exact']-(e/b-1))
                np.testing.assert_allclose(item[arm[0]+'exact'],e/b-1,atol=1.e-7,rtol=1.e-6)
                matched.append(dict(arm=arm,branch=90*j,t=stamp[i]-d.base,turn=turn,**item))
            yield dict(name=d.name,arm=arm,branch=90*j,t=stamp[i]-d.base,init=d.t[0]-d.base,
                       before=b,after=e,delta=e/b-1 if valid else np.nan,null=null,turn=turn)


if __name__=='__main__':
    rows,ledger,matched = [],[],[]
    for f in list(names())[:3]:
        raw = insane(f)
        starts = recovery_times(raw)
        for start,cut in zip(starts,np.r_[starts[1:],np.inf]):
            if start>raw.acc[-1,0]:
                continue
            d = prepare(f,start,cut if np.isfinite(cut) else None,raw)
            for arm in ARMS:
                key = dict(name=d.name,arm=arm)
                paths,_,_,best = run(d,arm,check=False)
                for row in gaps(d,key,best):
                    if start-d.base<=row['start']<cut-d.base:
                        rows.append(row)
                # Audit all four branches of the held-out natural segments with reference coverage.
                if f.name=='transition_3' and start<=d.q[-1,0]:
                    ledger.extend(single_anchor(d,arm,paths,min(cut,d.q[-1,0]),matched))
        print(f.name,len(rows),len(ledger),flush=True)
    for key,data in [('recovery',rows),('packets',ledger),('matched',matched)]:
        pd.DataFrame(data).to_csv(OUT/(key+'.csv'),index=False,float_format='%.12g')
