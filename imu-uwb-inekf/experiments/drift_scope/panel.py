"""Per-window inputs and summaries shared across implementations."""
from streams import *
from concurrent.futures import ProcessPoolExecutor
import time

TICKS = [.5,1.,2.,5.]

def windows(session,name):
    u,z,x,R,A = load(session,name)
    zero = int(np.ceil(max(u[0,0],z[0,0],x[0,0]+.05)))
    end = min(u[-1,0],z[-1,0],x[-1,0])
    r = Slerp(x[:,0],R)
    def position(t):
        return np.array([np.interp(t,x[:,0],v) for v in x[:,1:4].T]).T
    for start in range(zero,int(end)-4,5):
        meta = dict(session=session,device=name,start=start,first=start==zero)
        probe = start+np.r_[-.05,0.,.05,TICKS]
        j = np.searchsorted(x[:,0],probe).clip(1,len(x)-1)
        valid = np.max(x[j,0]-x[j-1,0])<=.1
        if not valid:
            yield meta,None
            continue
        ref = r(probe).as_matrix()
        xyz = position(probe)
        v = (xyz[2]-xyz[0])/.1
        i = np.searchsorted(u[:,0],[start,start+5.])
        a,b = np.searchsorted(z[:,0],[start,start+5.])
        imu = u[i[0]-1:i[1]].copy()
        imu[:,0] -= start
        radio = z[a:b].copy()
        radio[:,0] -= start
        t = np.unique(np.r_[imu[1:,0],radio[:,0],5.])
        ii = np.full(len(t),-1)
        rr = ii.copy()
        ii[np.searchsorted(t,imu[1:,0])] = np.arange(1,len(imu))
        rr[np.searchsorted(t,radio[:,0])] = np.arange(len(radio))
        gt_t = start+radio[:,0]
        rot = r(gt_t)
        tag = position(gt_t)+rot.apply(ARM)
        da = tag-A[radio[:,1].astype(int)]
        db = tag-A[radio[:,2].astype(int)]
        norm = lambda a: np.linalg.norm(a,axis=1)
        pred = norm(db)-norm(da)
        G = db/norm(db)[:,None]-da/norm(da)[:,None]
        turn = np.degrees(np.unwrap(yaw(rot.as_matrix())))
        meta.update(yaw0=np.degrees(yaw(ref[1])),tilt=np.degrees(np.arccos(ref[1,2,2])),
                    speed=np.linalg.norm(v),span=turn.max()-turn.min(),n=len(radio),imu=len(imu)-1,
                    med_abs_res=np.median(abs(pred-radio[:,3])),opposite=np.median(abs(pred+radio[:,3])),
                    radio_dt=radio[1,0]-radio[0,0],usable=bool(np.any((imu[:,0]>radio[0,0])&(imu[:,0]<=radio[1,0]))))
        yield meta,dict(t=t,ii=ii,rr=rr,imu=imu,radio=radio,anchors=A,R0=ref[1],p0=xyz[1],
                        velocity=v,ref=ref[3:],positions=xyz[3:],G=G,psi=np.radians(turn),
                        tilted=rot.apply(G),z=radio[:,3]-pred)

def setup(d,frame,prior):
    X,P,A = initial(d,'I',0,frame,'common','native')
    X[:3,3] = rz(frame)@d['velocity']
    if prior=='physical':
        L = np.eye(15)
        L[3:6,:3] = author.SO3_wedge(X[:3,3])
        L[6:9,:3] = author.SO3_wedge(X[:3,4])
        P = L@P@L.T
    return X,P,A

def theory(d):
    q = d['p0']+d['R0']@ARM
    gs = []
    for j,(t,a,b,y) in enumerate(d['radio'][:2]):
        A,B = q-d['anchors'][int(a)],q-d['anchors'][int(b)]
        da,db = np.linalg.norm(A),np.linalg.norm(B)
        gs.append(B/db-A/da)
        if j==0:
            z = y-db+da
    g,h = gs
    s = .01
    scale = s*z/(SD2+s*g@g)
    det = h[1]*g[0]-h[0]*g[1]
    C = s*np.eye(3)-s*s*np.outer(g,g)/(SD2+s*g@g)
    k = (scale*det)**2
    return -np.degrees(k*np.sin(abs(yaw(d['R0'])))/(SD2+h@C@h+k))

def score(d,meta,mode,method):
    result = dict(**meta,method=mode,pred=theory(d))
    for j,frame in enumerate([0.,-2.*meta['yaw0']]):
        tag = 'real' if j==0 else 'mirror'
        (pair,keep,angles,positions,reject) = method(d,frame,mode)
        result[tag+'_accepted'] = keep
        result[tag+'_reject'] = reject
        result[tag+'_pair'] = np.degrees(wrap(pair-yaw(d['R0'])-np.radians(frame)))
        for k,t in enumerate(TICKS[:len(angles)]):
            result[f'{tag}_err{t:g}'] = np.degrees(wrap(angles[k]-np.radians(frame)-yaw(d['ref'][k])))
            result[f'{tag}_pos{t:g}'] = np.linalg.norm(rz(-frame)@positions[k]-d['positions'][k])
    sign = np.sign(meta['yaw0'])
    result['odd'] = sign*(result['real_pair']-result['mirror_pair'])/2
    result['toward'] = sign*result['real_pair']
    result['basis'] = abs(np.degrees(wrap(np.radians(result['real_err0.5']-result['mirror_err0.5']))))
    return result

def execute(worker,filename,n=5):
    verify()
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(n) as pool:
        for j,part in enumerate(pool.map(worker,RECORDS)):
            rows.extend(part)
            if j%5==0:
                print(j+1,len(rows),round(time.monotonic()-start,2),flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(E/(filename+'.csv'),index=False,float_format='%.12g')
    print(filename,len(df),time.monotonic()-start,flush=True)
    verify()
