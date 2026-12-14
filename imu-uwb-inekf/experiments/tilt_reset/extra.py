"""Post-audit equal-time comparison and all-segment IMU diagnostic."""
from study import *
from evaluate import inputs,reference,startcheck,solve,score
from align import position_alignment
from scipy.spatial.transform import Slerp

def shortcase(name):
    arr = raw(name)
    starts,checks = [],[]
    for t in OFFSETS[1:]:
        d = frame(name,arr,t)
        end = d['start']
        x = d['base']
        w,s = position_alignment(cropped(arr,end,.6),end,x,.6)
        checks.append(dict(**meta(name),offset=t,**s))
        z = x.copy()
        z[:2] = w[:2]
        starts.append(pack(name,t,end,'Tilt06',z))
        starts.append(pack(name,t,end,'Full06',w))
    return starts,checks

def paired(job):
    name,t,lookup = job
    d = frame(name,raw(name),t)
    ref = reference(d)
    ans = []
    for row in lookup:
        out = startcheck(d,ref,row)
        for arm in ['EE','GG']:
            s,g,_ = solve(d,row,0,arm)
            out.update({k+arm:v for k,v in score(ref,s,g).items()})
        ans.append(out)
    return ans

def survey(name):
    from vqf import VQF
    a,g,y,*_ = raw(name)
    start = max(a[0,0],g[0,0],y[0,0])
    length = min(a[-1,0],g[-1,0],y[-1,0])-start
    n = int(length/.6)
    if name in MY:
        _,_,x,r,_ = c.my.load(*MY[name])
    else:
        keys = 't_pose pose_qx pose_qy pose_qz pose_qw'.split()
        x = pd.read_csv(FILES[name],usecols=keys)[keys].dropna().to_numpy(float)
        x = x[np.unique(x[:,0],return_index=True)[1]]
        r = SO.from_quat(x[:,1:])
    ref = Slerp(x[:,0],r)
    live = VQF(.005)
    starts = []
    for k in range(n):
        end = start+.6*(k+1)
        step = end-.005*np.arange(119,-1,-1)
        # No samples following the relevant endpoint.
        def get(q):
            i,j = np.searchsorted(q[:,0],[end-.6,end],side='right')
            return sample(q[i:j],step)
        u,b = np.ascontiguousarray(np.radians(get(g))),np.ascontiguousarray(9.81*get(a))
        gyro = np.degrees(np.sqrt(np.mean(np.sum(u*u,axis=1))))
        def measure(alg):
            quat = alg.updateBatch(u,b)['quat6D'][-1]
            return SO.from_quat(quat[[1,2,3,0]]).as_matrix()[2]
        new,old = measure(VQF(.005)),measure(live)
        j = np.searchsorted(x[:,0],end)
        z = dict(**meta(name),segment=k,gyro=gyro,peak=np.linalg.norm(b,axis=1).max())
        good = 0<j<len(x) and x[j,0]-x[j-1,0]<=.1
        if good:
            truth = ref(end).as_matrix()[2]
            def tilt(direction):
                return np.degrees(np.arccos(np.clip(direction@truth,-1.,1.)))
            z.update(fresh=tilt(new),history=tilt(old),mean=tilt(b[:40].mean(0)/np.linalg.norm(b[:40].mean(0))))
        z.update(valid=int(good))
        starts.append(z)
    return starts

if __name__=='__main__':
    sys.path.insert(0,str(ROOT/'agent/codex/tilt_reset/vendor'))
    mode = sys.argv[1]
    if mode=='starts':
        a,b = zip(*prev.each(shortcase,RECS))
        save([x for z in a for x in z],'short_inputs')
        save([x for z in b for x in z],'short_fits')
        (E/'short.sha256').write_text(digest('short_inputs')+'  short_inputs.csv\n',encoding='utf8')
    elif mode=='outcomes':
        assert (E/'short.sha256').read_text().split()[0]==digest('short_inputs')
        jobs = [(n,t,v.to_dict('records')) for (n,t),v in tab('short_inputs').groupby(['name','offset'])]
        z = save([x for r in prev.each(paired,jobs) for x in r],'short')
        print(z.groupby(['domain','method'])[['tilt','yaw','capEE','capGG']].mean())
    elif mode=='survey':
        z = save([x for r in prev.each(survey,RECS) for x in r],'survey')
        print(z.groupby('domain')[['fresh','history','mean','valid']].mean())
    else:
        raise ValueError(mode)
