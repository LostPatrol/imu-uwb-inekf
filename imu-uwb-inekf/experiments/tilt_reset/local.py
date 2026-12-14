"""Evaluate a one-reset intervention at the next packet along a shared EE trajectory."""
from evaluate import *

@c.njit(cache=True)
def update(P,h,e,r):
    u = P@h
    nis = e*e/(h@u+r)
    den = h@u+r*max(1.,np.sqrt(nis)/2)
    gain = u/den
    if nis>25:
        gain = np.zeros(15)
    return -e*gain,gain,nis,u,den

@c.njit(cache=True,nogil=True)
def trace(R,x,P,U,Y,idx,A,l,r,ref):
    count = 0
    out = np.zeros((idx[25],15))
    worst = 0.
    anchor = np.zeros(15)
    peak = 0.
    last = False
    Pf = P.copy()
    Ux = np.eye(15)
    Vx = np.eye(15)
    Ppre = P.copy()
    for i in range(25):
        R,x,F = c.predict(R,x,U[i])
        P = F@P@F.T+c.Q
        if last:
            Pf = F@Pf@F.T+c.Q
            Ux,Vx = F@Ux,F@Vx
        for j in range(idx[i],idx[i+1]):
            e,h = c.observation(R,x,Y[j],A,l,(i+1)*DT)
            z,K,nis,u,den = update(P,h,e,r)
            if last:
                zz,Kf,nisf,uf,denf = update(Pf,h,e,r)
                # The attitude rows of F G_G and F G_E are identical.
                diff = Vx-Ux
                pred = Ux[:3]@(Ppre@(diff.T@h))
                terr = np.max(np.abs(pred-(uf[:3]-u[:3])))
                worst = max(worst,terr)
                if nis<=25 and nisf<=25:
                    dK = (pred-K[:3]*(denf-den))/denf
                    worst = max(worst,np.max(np.abs(dK-(Kf[:3]-K[:3]))))
                aa = c.rot(z[:3])[0]@R
                bb = c.rot(zz[:3])[0]@R
                truth = ref[i+1]
                dc = (bb[2]-aa[2])@truth[2]
                dr = .5*np.sum((bb-aa)*truth)
                dpsi = np.cos(np.arctan2(bb[1,0],bb[0,0])-np.arctan2(truth[1,0],truth[0,0]))-np.cos(
                    np.arctan2(aa[1,0],aa[0,0])-np.arctan2(truth[1,0],truth[0,0]))
                d = zz[:3]-z[:3]
                dK = Kf[:3]-K[:3]
                out[count,0] = 1.
                out[count,1] = int((nis<=25)!=(nisf<=25))
                out[count,2] = d[:2]@d[:2]
                out[count,3] = d[2]**2
                out[count,4] = dK@dK
                out[count,5] = dc
                out[count,6] = abs(dc)
                out[count,7] = int(dc>0)
                out[count,8] = int(dc<0)
                out[count,9] = dr
                out[count,10] = dpsi
                out[count,11] = int(nis>25)
                out[count,12] = int(nisf>25)
                out[count,13] = np.linalg.norm(diff[3:9,:3])
                out[count,14] = np.linalg.norm(pred)
                count += 1
            last = False
            if nis>25.:
                continue
            Ppre = P-np.outer(u,u)/den
            _,_,Vx = f.retract(R,x,z,0,1)
            R,x,Ux = f.retract(R,x,z,0,0)
            P = Ux@Ppre@Ux.T
            P = .5*(P+P.T)
            Pf = Vx@Ppre@Vx.T
            Pf = .5*(Pf+Pf.T)
            last = True
            size = np.linalg.norm(z[:9])
            if size>peak:
                peak = size
                anchor = z.copy()
    return out[:count],worst,anchor,R,x,P

def finite(z):
    # Direct derivative of the actual finite retraction in velocity and position.
    def mean(w):
        B = SO.from_rotvec(w[:3]).as_matrix()
        return np.r_[SO.from_matrix(B@SO.from_rotvec(-z[:3]).as_matrix()).as_rotvec(),
                     c.rot(w[:3])[1].T@w[3:6],c.rot(w[:3])[1].T@w[6:9],w[9:]]
    J = np.column_stack([(mean(z+e)-mean(z-e))/2e-6 for e in 1e-6*np.eye(15)])
    M = f.retract(np.eye(3),np.arange(12,dtype=float)*.4,z,1,1)[2]
    return abs(J-M).max()

def case_local(args):
    name,offset,rows = args
    d = frame(name,raw(name),offset)
    ref = reference(d)
    result = []
    for row in rows:
        R,x,P = initial(row,0)
        q,error,z,A,v,C = trace(R,x,P,d['U'],d['Y'],d['idx'],d['A'],d['l'],d['r'],ref['R'])
        test = dict(d,U=d['U'][:25])
        s,g,Q = solve(test,row,0,'EE')
        diff = max(abs(np.r_[A.ravel(),v]-s[-1]).max(),abs(Q-C).max())
        fd = finite(z)
        assert fd<1.e-6 and diff<1e-8 and error<1e-8
        n,flip,tilt,vert,gain,dc,mag,pos,neg,dr,dy,rej,rej2,cross,du = q.sum(0)
        result.append(dict(**meta(name),offset=offset,method=row['method'],packets=len(q),flip=flip,
                           horizontal=np.degrees(np.sqrt(tilt/n)),vertical=np.degrees(np.sqrt(vert/n)),
                           gain=np.sqrt(gain/n),cosTilt=dc/n,absTilt=mag/n,pos=int(pos),neg=int(neg),
                           cosSO=dr/n,cosYaw=dy/n,rejectE=int(rej),rejectSwap=int(rej2),
                           cross=cross/n,dU=du/n,check=diff,identity=error,finite=fd))
    return result

if __name__=='__main__':
    df = inputs().query("offset>0 and method!='Full3'")
    jobs = [(n,t,g.to_dict('records')) for (n,t),g in df.groupby(['name','offset'])]
    r = case_local(jobs[0])
    with ThreadPoolExecutor(4) as pool:
        for out in pool.map(case_local,jobs[1:]):
            r.extend(out)
    z = save(r,'local')
    print(z[['finite','identity','check']].max())
    print(z.groupby(['domain','method'])[['packets','flip','pos','neg']].sum())
