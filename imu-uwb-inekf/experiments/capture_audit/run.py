"""Batch controls. Jobs are indexed by physical recordings, not independent trials."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
import sys
import time
from scipy.spatial.transform import Rotation
from inputs import E,TMP,load,verify,initial,logs,yaw,rz,np,pd
from kernels import f,group,eskf
from oracle import PRIMARY

data = lru_cache(maxsize=1)(load)
KEYS = ['M1','M2','M3']
ANGLES = np.arange(16)*22.5
def run(job):
    key,method,offset,frame,mode,prior,row,gate = job
    d = data(key)
    X,P,anchors = initial(d,method,offset,frame,mode,prior)
    args = (d['t'],d['ii'],d['rr'],d['imu'],d['radio'],anchors,X,P)
    start = time.perf_counter()
    if method=='E':
        out,reject = eskf(*args)
    else:
        out,reject = group(*args,row,gate,f.LEVER)
    dt = time.perf_counter()-start
    base = dict(key=key,method=method,offset=offset,frame=frame,mode=mode,
                prior=prior,row=row,gate=gate,reject=reject,events=len(out))
    base['max_pos'] = np.max(abs(out[:,:3]))
    base['failed'] = len(out)!=len(d['t']) or not np.isfinite(out).all()
    if base['failed']:
        print('Failed',job,len(out),flush=True)
        return base,dt
    if mode=='native' and offset==180 and (key,method,frame) in PRIMARY:
        path = TMP/f'oracle_{key}_{method}_{frame}.npz'
        if path.exists():
            ref = np.load(path)
            base['max_abs_diff'] = np.max(abs(ref['out']-out))
            base['reject_diff'] = int(ref['reject'])-reject
    S = rz(frame)
    R = S.T@out[:,3:].reshape(-1,3,3)
    p = out[:,:3]@S
    t = d['t']
    error = np.angle(np.exp(1j*(yaw(R)-d['ref_yaw'])))
    # Original trace/sin formula can exceed pi near a half-turn in floating point.
    phi = logs(R)
    unstable = np.linalg.norm(phi,axis=1)>np.pi+1.e-5
    base['log_outside'] = int(unstable.sum())
    if unstable.any():
        phi[unstable] = Rotation.from_matrix(R[unstable]).as_rotvec()
    rv = phi-d['ref_phi']
    def rms(x):
        return np.sqrt(np.sum(x**2)/len(x))
    result = dict(**base,yaw_rad=rms(error),yaw_deg=np.degrees(rms(error)),
                  log_z=rms(rv[:,2]),log_all=rms(rv),position=rms(p-d['ref_p']),
                  xy=rms(p[:,:2]-d['ref_p'][:,:2]),initial_deg=np.degrees(error[0]),
                  early_deg=np.degrees(rms(error[(t>=1)&(t<5)])),
                  late_deg=np.degrees(rms(error[t>=t[-1]-5])))
    for s in [.1,.5,1,2,5,10]:
        k = np.searchsorted(t,s)
        result[f'axis_{s}'] = np.degrees(yaw(S@R[k]))
        result[f'err_{s}'] = np.degrees(error[k])
    ids = np.searchsorted(t,np.arange(0.,t[-1],.05))
    np.save(TMP/('_'.join(map(str,job))+'.npy'),np.column_stack([t[ids],error[ids],yaw(R[ids]),p[ids]]))
    return result,dt

def jobs(stage):
    if stage=='validate':
        for k,m,fm in PRIMARY:
            yield k,m,180.,fm,'native','native',0,0
    if stage=='native':
        for k,m,a,r in product(KEYS,'IE',ANGLES,[0,180]):
            yield k,m,a,r,'native','native',0,0
    if stage=='common':
        for k,m,a,r in product(KEYS,'IE',ANGLES,[0,180]):
            yield k,m,a,r,'common','physical',0,0
    if stage=='factor':
        for k,a,r,p,h,g in product(KEYS,[0.,180.],[0,180],['native','physical'],[0,1],[0,1]):
            yield k,'I',a,r,'common',p,h,g
    if stage=='middle':
        for k,a,r in product(KEYS,[0.,180.],range(30,360,30)):
            if r!=180:
                yield k,'I',a,r,'native','native',0,0

def batch(stage,workers=7):
    verify()
    batch_jobs = list(jobs(stage))
    assert batch_jobs and len(set(batch_jobs))==len(batch_jobs)
    print(stage,len(batch_jobs),flush=True)
    start = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(workers) as p:
        futures = [p.submit(run,j) for j in batch_jobs]
        for task in as_completed(futures):
            row,dt = task.result()
            rows.append(row)
            if len(rows)%24==0 or len(rows)==len(futures) or len(rows)<=2:
                print(len(rows),round(time.perf_counter()-start,2),round(dt,2),flush=True)
    df = pd.DataFrame(rows).sort_values(['key','method','offset','frame','prior','row','gate'])
    df.to_csv(E/f'{stage}.csv',index=False,float_format='%.12g')
    print(df.groupby(['method','frame']).yaw_deg.median())
    if stage=='validate':
        print(df[['key','method','frame','log_z','log_all','yaw_rad','max_abs_diff','reject_diff']])
        assert len(df)==6 and df.max_abs_diff.max()<1.e-6 and df.reject_diff.eq(0).all()
    verify()

if __name__=='__main__':
    for stage in sys.argv[1:]:
        if stage=='warm':
            for m in 'IE':
                print(run(('M1',m,180.,0,'native','native',0,0)))
        else:
            batch(stage)
