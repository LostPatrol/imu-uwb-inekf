"""Coordinate-paired static and moving probes. Reference states used only for design/scoring."""
from concurrent.futures import ProcessPoolExecutor
import time
from inputs import (DATA,initial,matrices,np,pd,praser,rz,yaw,verify,E,TMP)
from kernels import f,njit

BETAS = [30,60,90,120,150]
ARMS = ['native','physical','transport','consistent']
SECONDS = [.1,.5,1.,2.,5.]

def read(path):
    df = pd.read_csv(path,nrows=8500)
    truth = praser.extract_gt(df)
    acc,gyro = praser.extract_acc(df),praser.extract_gyro(df)
    radio = praser.extract_tdoa(df)
    origin = min(acc[0,0],radio[0,0],truth[0,0])
    imu = np.column_stack([acc[:,1:],*[np.interp(acc[:,0],gyro[:,0],a) for a in gyro[:,1:].T]])
    radio = np.concatenate(praser.extract_tdoa_meas(radio[:,0]-origin,radio[:,1:4]))
    radio = radio[np.argsort(radio[:,0])]
    anchors = np.load(DATA/'survey-results'/('anchor_'+path.stem.split('-')[0]+'.npz'))['an_pos']
    it = acc[:,0]-origin
    assert min(it[-1],radio[-1,0],truth[-1,0]-origin,gyro[-1,0]-origin)>5.
    t = np.unique(np.r_[it,radio[:,0]])
    def index(times):
        idx = np.full(len(t),-1,np.int64)
        stamps,ii = np.unique(times,return_index=True)
        idx[np.searchsorted(t,stamps)] = ii
        return idx
    ii,rr = index(it),index(radio[:,0])
    t = t[:np.searchsorted(t,5.)+1]
    gt = truth[:,0]-origin
    ref = np.interp(t,gt,np.unwrap(yaw(matrices(truth[:,4:]))))
    p0 = truth[gt>0,1:4][0]
    return dict(t=t,ii=ii,rr=rr,imu=imu,radio=radio,anchors=anchors,R0=matrices(truth[:1,4:])[0],
                p0=p0,ref=ref,motion=np.linalg.norm(truth[gt<=5,1:4]-p0,axis=1).max())

@njit(cache=True)
def probe(t,ii,rr,imu,radio,A,X,P,arm):
    bias = np.zeros(6)
    Xh,Ph = X.copy(),P.copy()
    angles = np.empty(len(t))
    angles[0] = np.arctan2(X[1,0],X[0,0])
    last,count,reject = 0.,0,0
    ok,first,pair = True,-1,-1
    for k in range(1,len(t)):
        i,j = ii[k-1],rr[k-1]
        if i>=0:
            Xh,Ph = f.predict(X,P,bias,imu[i],t[k]-last)
            X,P = Xh,Ph
            last = t[k]
        if j>=0:
            X,P,bias,keep = f.correction(Xh,Ph,bias,radio[j,1:],A,.13,int(arm==3),0,f.LEVER)
            count += 1
            reject += int(not keep)
            if count==1:
                first = k
            if count==2:
                pair = k
                ok = reject==0 and last>t[first-1]
            if arm==2 and keep:
                # Preserve the posterior physical position covariance and cross
                # covariance on moving the reference point. No velocity change.
                D = np.eye(15)
                D[6:9,:3] = f.wedge(X[:3,4]-Xh[:3,4])
                P = D@P@D.T
        angles[k] = np.arctan2(X[1,0],X[0,0])
    return angles,pair,ok,reject

def linear_pair(d,beta):
    # Antenna is fixed in the original frame. Only horizontal yaw can vary.
    q = d['p0']+d['R0']@f.LEVER
    def grad(packet):
        a,b,y = packet[1:]
        A,B = q-d['anchors'][int(a)],q-d['anchors'][int(b)]
        da,db = np.linalg.norm(A),np.linalg.norm(B)
        return B/db-A/da,y-db+da
    rows = d['rr'][d['rr']>=0][:2]
    (g,z),(h,w) = [grad(d['radio'][j]) for j in rows]
    s,r,a = .01,.13,1.
    scale = s*z/(r+s*g@g)
    c = h[1]*g[0]-h[0]*g[1]
    C = s*np.eye(3)-s*s*np.outer(g,g)/(r+s*g@g)
    D = r+h@C@h+a*(scale*c)**2
    return -np.degrees(a*(scale*c)**2*np.sin(np.radians(beta))/D)

def static_pair(d,frame):
    # Exact nonlinear ranges, same real observations, planar attitude and no propagation.
    S = rz(frame)
    anchors = d['anchors']@S.T
    X,P,_ = initial(d,'I',0.,frame,'common','physical')
    X[:3,:3] = rz(frame+np.degrees(yaw(d['R0'])))
    # Keep initial tag position identical even if flight starts with a tilt.
    X[:3,4] = S@(d['p0']+d['R0']@f.LEVER)-X[:3,:3]@f.LEVER
    P = np.zeros((15,15))
    P[2,2] = 1.
    P[6:9,6:9] = np.eye(3)*.01
    L = np.eye(15)
    L[6:9,:3] = f.wedge(X[:3,4])
    P = L@P@L.T
    b = np.zeros(6)
    y0 = yaw(X)
    for j in d['rr'][d['rr']>=0][:2]:
        X,P,b,keep = f.correction(X,P,b,d['radio'][j,1:],anchors,.13,0,0,f.LEVER)
        if not keep:
            return np.nan
    return np.degrees(np.angle(np.exp(1j*(yaw(X)-y0))))

def record(path):
    d = read(path)
    start = np.degrees(yaw(d['R0']))
    ids = np.searchsorted(d['t'],SECONDS)
    rows = []
    for beta in BETAS:
        frames = [b-start for b in [beta,-beta]]
        pos,neg = [static_pair(d,v) for v in frames]
        pred = linear_pair(d,beta)
        for arm,method in enumerate(ARMS):
            row = dict(name=path.stem,development=path.stem.startswith('const4-trial7'),
                       beta=beta,method=method,linear=pred,static=(pos-neg)/2,
                       yaw0=start,max_motion=d['motion'])
            for frame,label in zip(frames,['plus','minus']):
                X,P,A = initial(d,'I',0.,frame,'common','native' if arm==0 else 'physical')
                angles,k,ok,reject = probe(d['t'],d['ii'],d['rr'],d['imu'],d['radio'],A,X,P,arm)
                assert np.isfinite(angles).all() and k>0
                drift = np.degrees(np.unwrap(angles)-angles[0])
                err = np.degrees(np.angle(np.exp(1j*(angles-np.radians(frame)-d['ref']))))
                row[label+'_pair'] = drift[k]
                row[label+'_valid'] = ok
                row[label+'_reject'] = reject
                for j,s in zip(ids,SECONDS):
                    row[f'{label}_drift{s}'] = drift[j]
                    row[f'{label}_abs{s}'] = abs(np.degrees(angles[j]))
                    row[f'{label}_err{s}'] = err[j]
            row['odd_pair'] = (row['plus_pair']-row['minus_pair'])/2
            for s in SECONDS:
                row[f'odd{s}'] = (row[f'plus_drift{s}']-row[f'minus_drift{s}'])/2
            rows.append(row)
    return rows

if __name__=='__main__':
    verify()
    paths = sorted((DATA/'csv-data').glob('const*/*tdoa2*.csv'))
    assert len(paths)==41
    start = time.perf_counter()
    rows = record(paths[0])
    print('First including compilation',time.perf_counter()-start)
    with ProcessPoolExecutor(6) as pool:
        for i,part in enumerate(pool.map(record,paths[1:])):
            rows.extend(part)
            if i%8==0:
                print(i+2,round(time.perf_counter()-start,2))
    df = pd.DataFrame(rows)
    df.to_csv(E/'mechanism.csv',index=False,float_format='%.12g')
    print(df.groupby('method')[['odd_pair','odd0.1','odd0.5','odd1.0','odd2.0','odd5.0']].median())
    verify()
