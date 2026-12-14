"""Paired replays. Input CSV is frozen before any optical scoring."""
from study import *
from scipy.spatial.transform import Slerp

def reference(d):
    name = d['name']
    if name in MY:
        _,_,x,R,_ = c.my.load(*MY[name])
        x = np.c_[x[:,:4],R.as_quat()]
    else:
        keys = 't_pose pose_x pose_y pose_z pose_qx pose_qy pose_qz pose_qw'.split()
        x = pd.read_csv(FILES[name],usecols=keys)[keys].dropna().to_numpy(float)
    x = x[np.unique(x[:,0],return_index=True)[1]]
    t = d['start']+d['t']
    assert t[0]>=x[0,0] and t[-1]<=x[-1,0],name
    R = Slerp(x[:,0],SO.from_quat(x[:,4:]))(t).as_matrix()
    j = np.searchsorted(x[:,0],t)
    gap = x[j,0]-x[j-1,0]
    return dict(yaw=np.arctan2(R[:,1,0],R[:,0,0]),pos=sample(x[:,:4],t),R=R,gap=gap)

def initial(row,k,iso=False):
    x = vec(row)
    x[2] = c.wrap(x[2]+k*2*np.pi/N)
    R,b,P = c.initial({'base':x},None)
    if iso:
        P[:3,:3] = np.diag(c.SD[:3]**2)
    return R,b,P

def solve(d,row,k,arm,iso=False):
    R,x,P = initial(row,k,iso)
    a,b = [int(q=='G') for q in arm]
    return f.run(R,x,P,d['U'],d['Y'],d['idx'],d['A'],d['l'],d['r'],a,b,False,True,25,0,0)

def score(ref,state,diag):
    yaw = abs(c.wrap(np.arctan2(state[:,3],state[:,0])-ref['yaw']))
    xy = np.linalg.norm(state[:,12:14]-ref['pos'][:,:2],axis=1)
    cos = .5*((state[:,:9]*ref['R'].reshape(-1,9)).sum(1)-1)
    geod = np.arccos(np.clip(cos,-1.,1.))
    good = (yaw<=np.pi/12)&(xy<=.2)
    so = (geod<=np.pi/12)&(xy<=.2)
    def hit(mask):
        ids = np.flatnonzero(np.convolve(mask[25:],np.ones(101),mode='valid')==101)
        return int(len(ids)>0),((ids[0]+125)*DT if len(ids) else 20.)
    cap,delay = hit(good)
    bad = ref['gap']>.1
    abort = not np.isfinite(state).all()
    div = abort or np.nanmax(xy)>10
    fail = abort or np.sqrt(np.mean(xy[-250:]**2))>.5 or np.sqrt(np.mean(yaw[-250:]**2))>np.pi/6
    tilt = np.degrees(np.arccos(np.clip((state[:,6:9]*ref['R'][:,2,:]).sum(1),-1.,1.)))
    return dict(cap=cap,angle=hit(so)[0],lo=hit(good&~bad)[0],hi=hit(good|bad)[0],delay=delay,
                stable=int(cap and not div and not fail),J=good[250:].mean(),Jso=so[250:].mean(),
                abort=int(abort),div=int(div),fail=int(fail),reject=diag[:,4].sum(),
                tilt05=tilt[25],yaw05=np.degrees(yaw[25]),pos05=xy[25],angle05=np.degrees(geod[25]))

def startcheck(d,ref,row):
    R,x,_ = initial(row,0)
    truth = ref['R'][0]
    tilt = np.degrees(np.arccos(np.clip(R[2]@truth[2],-1.,1.)))
    return dict(**meta(d['name']),offset=row['offset'],method=row['method'],gap=ref['gap'].max(),
                tilt=tilt,yaw=np.degrees(abs(c.wrap(row['x2']-ref['yaw'][0]))),
                pos=np.linalg.norm(x[3:6]-ref['pos'][0]),speed=np.linalg.norm(x[:3]),
                roll=row['x0'],pitch=row['x1'],motion=np.linalg.norm(ref['pos'][25]-ref['pos'][0]),
                imu=abs(np.linalg.norm(d['U'][:25,3:],axis=1)-9.81).mean())

def case(job):
    name,offset,lookup,mode = job
    arr = raw(name)
    d = frame(name,arr,offset)
    ref = reference(d)
    starts,results = [],[]
    for row in lookup:
        method = row['method']
        assert abs(row['end']-d['start'])<1e-8
        z = vec(row)
        if method!='Full3':
            assert np.max(abs(z[2:]-d['base'][2:]))<1e-8
        if method=='Old':
            assert np.max(abs(z-d['base']))<1e-8
        if mode=='audit':
            starts.append(startcheck(d,ref,row))
            continue
        if mode=='main':
            if offset==0 and method=='History':
                continue
            if offset and method=='Old':
                continue
            ks = [0] if not offset or method=='Full3' else range(N)
            arms = ['EE','GG']
        elif mode=='old':
            if not offset or method!='Old':
                continue
            ks,arms = range(N),['EE','GG']
        elif mode in ('cross','iso'):
            if name not in MY or not offset or method!='Fresh':
                continue
            ks = range(N)
            arms = ['EG','GE'] if mode=='cross' else ['EE','GG']
        for k in ks:
            out = dict(**meta(name),offset=offset,method=method,k=k)
            for arm in arms:
                s,g,_ = solve(d,row,k,arm,mode=='iso')
                out.update({key+arm:v for key,v in score(ref,s,g).items()})
            results.append(out)
    return starts,results

def inputs():
    assert (E/'inputs.sha256').read_text().splitlines()==[digest(k)+'  '+k+'.csv' for k in ['inventory','starts','fits']]
    return tab('starts')

if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('main','audit','old','cross','iso')
    inp = inputs()
    jobs = [(n,t,v.to_dict('records'),mode) for (n,t),v in inp.groupby(['name','offset'],sort=False)
            if mode in ('main','audit') or (t and (n in MY or mode=='old'))]
    s = time.monotonic()
    # JIT warmup with the first case; accumulate in input order.
    index = 0 if mode=='audit' else 1
    out = case(jobs[0])[index]
    print(mode,len(jobs),jobs[0][:2],round(time.monotonic()-s,1))
    with ThreadPoolExecutor(5) as pool:
        for j,x in enumerate(pool.map(case,jobs[1:]),1):
            out.extend(x[index])
            if j%10==0 or j==len(jobs)-1:
                print(mode,jobs[j][:2],len(out),round(time.monotonic()-s,1))
    z = save(out,mode)
    if mode=='audit':
        print(z.groupby(['domain','offset','method']).tilt.mean().unstack().round(2))
    else:
        print(z.groupby(['domain','offset','method'])[list(z.filter(regex='^cap'))].mean().round(3))
