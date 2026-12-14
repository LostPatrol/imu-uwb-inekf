"""Full-event checks with unchanged original ESKF and InEKF, including original initialization."""
from concurrent.futures import ProcessPoolExecutor
import warnings
import time
from inputs import author, ESKF, Quaternion, verify, initial, load, np, TMP, matrices

PRIMARY = [('M1',a,f) for a in 'EI' for f in [0,180]]+[('M2','I',0),('M3','I',0)]

def original(job):
    key,method,frame = job[:3]
    offset = job[3] if len(job)>3 else 180
    d = load(key)
    X,P,anchors = initial(d,method,offset,frame)
    t,ii,rr = d['t'],d['ii'],d['rr']
    start = time.perf_counter()
    if method=='E':
        q = Quaternion(np.roll(d['q0'],1))*Quaternion(axis=(0.,0.,1.),radians=np.radians(offset))
        if frame:
            q = Quaternion(axis=(0.,0.,1.),radians=np.radians(frame))*q
        est = ESKF(np.r_[X[:3,4],np.zeros(3)].reshape(-1,1),q,P,len(t))
        est.std_uwb_tdoa = np.sqrt(.13)
    else:
        est = author.InEKF(X.copy(),P.copy(),np.zeros(6))
        est.w_tdoa = np.array([np.sqrt(.13)])
    warnings.filterwarnings('ignore',category=DeprecationWarning)
    out = np.empty((len(t),12))
    last = 0.
    out[0] = np.r_[X[:3,4],X[:3,:3].flatten()]
    for k in range(1,len(t)):
        i,j = ii[k-1],rr[k-1]
        if method=='E':
            est.predict(d['imu'][max(i,0)],t[k]-t[k-1],i>=0,k)
            if j>=0:
                est.correct(d['radio'][j,1:],anchors,k)
        else:
            if i>=0:
                est.predict(d['imu'][i],t[k]-last)
                last = t[k]
            if j>=0:
                est.correct(d['radio'][j,1:],anchors)
            out[k,:3] = est.X[:3,4]
            out[k,3:] = est.X[:3,:3].reshape(-1)
        if k==15000:
            print(job,'15k',round(time.perf_counter()-start,2),flush=True)
    if method=='E':
        out[:,:3] = est.Xpo[:,:3]
        out[:,3:] = matrices(np.roll(est.q_list,-1,axis=1)).reshape(-1,9)
    prefix = 'oracle' if offset==180 else f'check{offset}'
    np.savez(TMP/f'{prefix}_{key}_{method}_{frame}.npz',out=out,reject=est.rej_cnt)
    print(job,est.rej_cnt,round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':
    verify()
    with ProcessPoolExecutor(6) as p:
        list(p.map(original,PRIMARY))
    verify()
