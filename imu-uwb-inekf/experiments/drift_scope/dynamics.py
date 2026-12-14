"""Finite prefix diagnostics and complete replay central differences."""
from panel import *
from transfer import evaluate

@njit(cache=True)
def linear(g,u):
    # Scaled recursion avoids using determinant of a nearly rank-one product.
    V = np.eye(2)*.01
    F = np.eye(2)
    area = 0.
    for i in range(len(u)):
        v = u[i].copy()
        w = g[i].copy()
        k = V@v/(SD2+v@V@v)
        F = F-np.outer(k,w@F)
        area += np.log(abs(1.-w@k))/2
        V -= np.outer(k,v@V)
    return F,area

@njit(cache=True)
def path(t,ii,rr,U,Y,A,X,P):
    Xh,Ph = X.copy(),P.copy()
    b = np.zeros(6)
    flags = np.zeros((len(t)-1,2),np.int8)
    out = np.empty((len(t)-1,3))
    last = 0.
    for k in range(len(t)-1):
        i,j = ii[k],rr[k]
        if i>=0:
            Xh,Ph = f.predict(X,P,b,U[i,1:],t[k+1]-last)
            X,P = Xh,Ph
            last = t[k+1]
            flags[k,0] = int(Xh[2,4]==0.)
        if j>=0:
            X,P,b,ok = f.correction(Xh,Ph,b,Y[j,1:],A,SD2,0,0,ARM)
            flags[k,1] = int(not ok)
        out[k,:2] = X[:2,4]
        out[k,2] = np.arctan2(X[1,0],X[0,0])
    return out,flags

def run(d,pos):
    X,P,A = setup(dict(d,p0=pos),0.,'physical')
    return path(d['t'],d['ii'],d['rr'],d['imu'],d['radio'],A,X,P)

def derivatives(d,indices):
    base,gate = run(d,d['p0'])
    same = np.ones(len(indices),bool)
    check = evaluate(d,0.,'physical')
    np.testing.assert_allclose(base[indices,:2],np.array(check[3])[[0,3],:2],atol=1.e-8,rtol=0)
    mats = []
    for step in [1.e-4,5.e-5]:
        cols = []
        for dp in np.eye(3)[:2]*step:
            y,plus = run(d,d['p0']+dp)
            z,minus = run(d,d['p0']-dp)
            changed = ((plus!=gate)|(minus!=gate)).any(axis=1)
            same &= np.cumsum(changed)[indices]==0
            cols.append((y[indices,:2]-z[indices,:2])/(2*step))
        mats.append(np.stack(cols,axis=-1))
    rel = np.linalg.norm(mats[1]-mats[0],axis=(1,2))/np.maximum(1.,np.linalg.norm(mats[1],axis=(1,2)))
    return base[indices],same,mats[1],rel

def worker(rec):
    rows=[]
    for meta,d in windows(*rec):
        if d is None:
            continue
        horizons = [.5,5.]
        indices = np.searchsorted(d['t'][1:],horizons,side='right')-1
        base,same,mat,rel = derivatives(d,indices)
        g = d['G']
        fixed = g@rz(meta['yaw0']).T
        c,s = np.cos(d['psi']),np.sin(d['psi'])
        varying = np.column_stack([g[:,0]*c-g[:,1]*s,g[:,0]*s+g[:,1]*c])
        for h,sec in enumerate(horizons):
            end = np.searchsorted(d['radio'][:,0],sec,side='right')
            sv = np.linalg.svd(mat[h],compute_uv=False)
            row = dict(session=rec[0],device=rec[1],start=meta['start'],time=sec,
                       yaw0=meta['yaw0'],span=np.ptp(np.degrees(d['psi'][:end])),
                       tilt=meta['tilt'],same=same[h],rel=rel[h],stable=same[h] and rel[h]<=1.e-3,
                       full_min=sv[1],full=sv[0],n=end,
                       actual_xy=np.linalg.norm(base[h,:2]-d['positions'][[0,3][h],:2]))
            for tag,u in [('fixed',fixed),('vary',varying),('tilted',d['tilted'])]:
                w = g[:end,:2]
                v = u[:end,:2]
                F,area = linear(w,v)
                a,b = np.linalg.svd(F,compute_uv=False)
                G,C = v.T@v,v.T@w
                B = np.linalg.solve(G,C)
                row.update({tag:a,tag+'_min':b,tag+'_area':area,
                            tag+'_complex':np.trace(B)**2<4*np.linalg.det(B),
                            tag+'_alpha':np.trace(B)/2,tag+'_log_norm':np.log(a)/np.log(end)})
                if tag=='fixed':
                    assert abs(row[tag+'_alpha']-np.cos(np.radians(meta['yaw0'])))<1.e-8
                assert abs(np.linalg.slogdet(F)[1]/2-area)<1.e-5
            rows.append(row)
    return rows

if __name__=='__main__':
    print('test',worker(RECORDS[0])[0])
    execute(worker,'dynamics',6)
