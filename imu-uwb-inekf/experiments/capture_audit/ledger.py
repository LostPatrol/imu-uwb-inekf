"""Exact path accounting for world-z rotation increments of the published update."""
from concurrent.futures import ProcessPoolExecutor
from inputs import E,initial,load,yaw,np,pd,verify
from mechanism import read,DATA,BETAS
from kernels import f,njit

@njit(cache=True)
def crossrow(X,P):
    return P[2,6:9]+P[2,:3].copy()@f.wedge(X[:3,4])

@njit(cache=True)
def ledger(t,ii,rr,imu,radio,A,X,P,transport):
    last = 0.
    bias = np.zeros(6)
    Xh,Ph = X.copy(),P.copy()
    # Split actual world-z physical cross row into prior, chart shift, propagation.
    C = np.zeros((3,3))
    C[0] = crossrow(X,P)
    ledger = np.zeros((len(t),10))
    total = np.zeros(3)
    y0 = np.arctan2(X[1,0],X[0,0])
    prev = y0
    yaw_change,imu_yaw = 0.,0.
    err = 0.
    discarded = 0
    for k in range(1,len(t)):
        i,j = ii[k-1],rr[k-1]
        effective = True
        if i>=0:
            old = crossrow(X,P)
            Xh,Ph = f.predict(X,P,bias,imu[i],t[k]-last)
            X,P = Xh,Ph
            C[2] += crossrow(X,P)-old
            last = t[k]
            dy = np.arctan2(X[1,0],X[0,0])-prev
            imu_yaw += np.arctan2(np.sin(dy),np.cos(dy))
        if j>=0:
            # Author code overwrites consecutive corrections from a stale prior.
            # Only the last survives. Intermediate bias changes remain in predict.
            effective = k+1==len(t) or ii[k]>=0
            X,P,bias,keep = f.correction(Xh,Ph,bias,radio[j,1:],A,.13,0,0,f.LEVER)
            if not effective:
                discarded += 1
            elif keep:
                R = Xh[:3,:3].copy()
                q = Xh[:3,4]+R@f.LEVER
                a,b,y = radio[j,1:]
                l,r = q-A[int(a)],q-A[int(b)]
                dl,dr = np.linalg.norm(l),np.linalg.norm(r)
                u = R@(r/dr-l/dl)
                z = y-(dr-dl)
                M = np.zeros((3,15))
                M[:,:3] = -f.wedge(Xh[:3,4])
                M[:,6:9] = np.eye(3)
                V = M@Ph@M.T
                S = u@V@u+.13
                total += (C@u)*(z/S)
                C = C@(np.eye(3)-np.outer(u,u@V)/S)
                dp = X[:3,4]-Xh[:3,4]
                if transport:
                    D = np.eye(15)
                    D[6:9,:3] = f.wedge(dp)
                    P = D@P@D.T
                else:
                    C[1] += P[2,:3].copy()@f.wedge(dp)
        if j<0 or effective:
            err = max(err,np.max(np.abs(C.sum(axis=0)-crossrow(X,P))))
        cur = np.arctan2(X[1,0],X[0,0])
        delta = cur-prev
        yaw_change += np.arctan2(np.sin(delta),np.cos(delta))
        prev = cur
        ledger[k,0:3] = total
        ledger[k,3] = imu_yaw
        ledger[k,4] = yaw_change-imu_yaw-total.sum()
        ledger[k,5] = yaw_change
        ledger[k,6] = cur
        ledger[k,7] = err
        ledger[k,8] = discarded
        ledger[k,9] = np.linalg.norm(X[:3,4])
    return ledger

def cases(d,name,items):
    rows = []
    for mode,prior,offset,frame,transport,beta in items:
        X,P,A = initial(d,'I',offset,frame,mode,prior)
        t = d['t']
        idx = np.searchsorted(t,[.1,.5,1.,2.,5.])
        m = ledger(t[:idx[-1]+1],d['ii'],d['rr'],d['imu'],d['radio'],A,X,P,transport)
        for j in idx:
            h = m[j]
            z = np.degrees(h[:7])
            rows.append(dict(name=name,mode=mode,prior=prior,offset=offset,frame=frame,
                             transport=transport,beta=beta,time=round(t[j],1),
                             initial=z[0],shift=z[1],prop=z[2],imu=z[3],remainder=z[4],
                             total=z[5],axis=z[6],closure=h[7],overwrites=h[8],norm_p=h[9]))
    return rows

def panel(path):
    d = read(path)
    y0 = np.degrees(yaw(d['R0']))
    return cases(d,path.stem,[('common',p,0,b-y0,u,b)
                 for b in BETAS+[-x for x in BETAS] for p in ['native','physical'] for u in [False,True]])

if __name__=='__main__':
    verify()
    rows = []
    for key in ['M1','M2','M3']:
        rows.extend(cases(load(key),key,[('native','native',a,r,u,0)
                   for a in [0,180] for r in [0,180] for u in [False,True]]))
    a = pd.DataFrame(rows)
    print(a[(a.time==5)&(a.offset==180)&(a.frame==0)].round(4).to_string(index=False))
    a.to_csv(E/'ledger.csv',index=False,float_format='%.12g')
    with ProcessPoolExecutor(6) as pool:
        parts = []
        for i,part in enumerate(pool.map(panel,sorted((DATA/'csv-data').glob('const*/*tdoa2*.csv')))):
            parts.extend(part)
            if i%10==0:
                print(i+1,flush=True)
    b = pd.DataFrame(parts)
    print(b.closure.max(),b.overwrites.max())
    assert b.closure.max()<1.e-8 and a.closure.max()<1.e-8
    b.to_csv(E/'panel.csv',index=False,float_format='%.12g')
    verify()
