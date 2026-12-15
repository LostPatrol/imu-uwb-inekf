"""Fixed five-second sampling, no alarms or references. True feedback derivative from the original R state."""
from scene import np,pd,read,OUT,norm,ARMS,run,samples
from stream import P0,Q,initial,track,arguments


def frames(d,b,par,arm):
    count = len(samples(d))
    dim = 1+par[11].max()
    weights = np.zeros((count,dim,2))
    cov = np.zeros((count,18,18))
    age = np.zeros(count,dtype=np.int64)
    winner = b[:,samples(d)*20-12,24].argmin(0)
    for j in np.unique(winner[::5]):
        mask = winner==j
        snap = (np.empty_like(cov),np.empty_like(weights),np.empty_like(age))
        z = np.empty_like(b[j])
        track(*initial(d,j),P0,Q,int(arm=='GG'),*par,None,None,z,None,snap)
        np.testing.assert_allclose(z,b[j],atol=1.e-10,rtol=1.e-10)
        cov[mask],weights[mask],age[mask] = (a[mask] for a in snap)
    return cov,weights,age,winner


def response(d,b,par,arm,cache,l,eps):
    cov,weights,age,winner = cache
    k = (5+l)*100-60
    j = winner[l]
    old = b[j,k//5]
    m = slice(*np.searchsorted(d.idx,[k,k+95],side='right'))
    seg = (d.imu[k:k+95],d.lever,d.idx[m]-k,par[3][m],par[4][m],d.diff,
           d.y[m],par[7][m],*par[8:11],par[11][m],par[12])
    tape = np.empty((len(d.idx[m]),24))
    def track_from(dx,flags):
        out = np.empty((20,26))
        x = old[9:24].copy()
        x[3:5] += dx
        track(old[:9].reshape(3,3).copy(),x,cov[l].copy(),Q,int(arm=='GG'),
              *seg,None,None,out,None,None,(weights[l],age[l]),(flags,tape))
        return out
    base = track_from(np.zeros(2),0)
    discrepancy = np.max(np.abs(base[:,:24]-b[j,k//5:k//5+20,:24]))
    assert discrepancy<1.e-8
    values = {}
    for flags in ([8,1,2,4,7] if eps==.0005 else [8]):
        cols = []
        for dx in eps*np.eye(2):
            z = track_from(dx,flags)-track_from(-dx,flags)
            cols.append(z[:,12:14]/(2.*eps))
        mat = np.stack(cols,-1)
        assert np.max(np.abs(mat[0]-np.eye(2)))<1.e-6
        values[flags] = np.linalg.eigvalsh(.5*(mat+mat.transpose(0,2,1)))
    return values,discrepancy


def evaluate(i):
    d,banks = read(i),read(i,'bank')
    par = arguments(d,'R')
    rows = []
    for arm in ARMS:
        b = getattr(banks,arm)
        cache = frames(d,b,par,arm)
        for l in range(0,len(samples(d)),5):
            s,err = response(d,b,par,arm,cache,l,.0005)
            discrepancy = np.nan
            if l==0:
                second,_ = response(d,b,par,arm,cache,l,.001)
                discrepancy = np.max(abs(second[8]-s[8]))
            for flags,a in s.items():
                trace = {f'hi{q*5}':v for q,v in enumerate(a[:,1])}
                rows.append(dict(record=i,unit=d.unit,source=d.source,arm=arm,t=5+l,
                                 clamp=flags&7,low=a[-1,0],high=a[-1,1],any_axis=(a[:,0]<0).any(),
                                 every_axis=(a[:,1]<0).any(),resume=err,
                                 step=discrepancy if flags==8 else np.nan,**trace))
    return rows


if __name__=='__main__':
    rows = run(evaluate)
    pd.DataFrame([x for row in rows for x in row]).to_csv(
        OUT/'survey.csv',index=False,float_format='%.12g')
