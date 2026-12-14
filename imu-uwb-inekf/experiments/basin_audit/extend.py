from profile_yaw import *
from filters import replay,assess

def screening(name):
    d=data(name)
    y=d['Y']
    l=np.linalg.norm(d['A'][y[:,1].astype(int)]-d['A'][y[:,2].astype(int)],axis=1)
    keep=abs(y[:,3])<=l+5*np.sqrt(d['r'])
    q=d['pos']+d['ref']@d['l']
    tag=np.column_stack([np.interp(y[:,0],d['t'],v) for v in q.T])
    ra,rb=[np.linalg.norm(tag-d['A'][y[:,i].astype(int)],axis=1) for i in (1,2)]
    e=y[:,3]-rb+ra
    ids=np.unique(y[:,1:3],axis=0)
    shifts=[abs(np.median(e[((y[:,1:3]==i).all(axis=1))])) for i in ids]
    meta=dict(name=name,n=len(y),removed=sum(~keep),peak=abs(e).max(),median=np.median(abs(e)),
       rms=np.sqrt(np.mean(e**2)),rms_keep=np.sqrt(np.mean(e[keep]**2)),max_link_bias=max(shifts),
       start=np.degrees(d['yaw'][0]),motion=np.max(np.linalg.norm(d['pos']-d['pos'][0],axis=1)))
    z=y[keep].copy()
    return dict(d,Y=z,idx=np.searchsorted(z[:,0],d['t'],side='right')),meta

def check_bad(d):
    rows=[]
    for arm in ['EE','GG']:
        for a in [None]+ANGLES:
            x,v,_=replay(d,a,arm)
            rows.append(dict(name=d['name'],angle='natural' if a is None else str(a),arm=arm,
                             **assess(d,x),radio=len(d['Y'])))
    return rows

if __name__=='__main__':
    t=time.monotonic()
    obs,fix,frees,online=[],[],[],[]
    with ThreadPoolExecutor(5) as pool:
        for name in DEV+HOLD:
            d,meta=screening(name)
            obs.append(meta)
            if name in HOLD or meta['removed']:
                a,b=study(d,20.,pool)
                fix.extend(a)
                frees.extend(b)
                best=min(a+b,key=lambda row:row['cost'])
                print(name,round(best['error'],1),meta['removed'],sum(not q['converged'] for q in a),
                      round(time.monotonic()-t,1),flush=True)
                save(fix,'profile_extra')
                save(frees,'free_extra')
            if meta['removed']:
                online.extend(check_bad(d))
                save(online,'screened')
    save(obs,'channels')
