"""Optical scoring only after prediction tables have been frozen."""
from cases import *
from predict import digest
from scipy.spatial.transform import Slerp

def truth(d):
    name = d['name']
    if name in MY:
        directory,n,survey,cal = paths(name)
        _,_,x,R,_ = c.my.load(MY[name][0],n)
        pose = R.as_quat()
        x = np.c_[x[:,:4],pose]
    else:
        keys = 't_pose pose_x pose_y pose_z pose_qx pose_qy pose_qz pose_qw'.split()
        x = pd.read_csv(util_file(name),usecols=keys)[keys].dropna().to_numpy(float)
    x = x[np.unique(x[:,0],return_index=True)[1]]
    t = d['start']+d['t']
    assert t[0]>=x[0,0] and t[-1]<=x[-1,0], name
    R = Slerp(x[:,0],SO.from_quat(x[:,4:]))(t).as_matrix()
    z = x[np.searchsorted(x[:,0],t[0])-1:np.searchsorted(x[:,0],t[-1])+1]
    return dict(yaw=np.arctan2(R[:,1,0],R[:,0,0]),pos=sample(x[:,:4],t,np.inf)),np.diff(z[:,0]).max()

def outcomes(d,k,g,ref,count):
    s,diag,_ = run(d,k,g,count)
    out = f.assess(ref,s)
    yaw = c.wrap(np.arctan2(s[:,3],s[:,0])-ref['yaw'])
    xy = np.linalg.norm(s[:,12:14]-ref['pos'][:,:2],axis=1)
    good = (abs(yaw)<=np.pi/12)&(xy<=.2)
    for start,end in [(25,'cap'),(100,'late')]:
        ids = np.flatnonzero(np.convolve(good[start:],np.ones(101),mode='valid')==101)
        out[end] = int(len(ids)>0)
        if start==25:
            out['delay'] = (ids[0]+start+100)*DT if len(ids) else 20.
    del out['capture']
    for i,suffix in [(25,'05'),(100,'20')]:
        out['a'+suffix] = np.arctan2(s[i,3],s[i,0])
        out['cos'+suffix] = np.cos(yaw[i])
        out['hit'+suffix] = int(abs(yaw[i])<=np.pi/12)
    return out

def case(name,count=N):
    d = data(name,1000)
    ref,gap = truth(d)
    targets = dict(**meta(name),gap=gap,init=ref['yaw'][0],yaw05=ref['yaw'][25],yaw20=ref['yaw'][100],
                   move05=np.linalg.norm(ref['pos'][25,:2]-ref['pos'][0,:2]),
                   move20=np.linalg.norm(ref['pos'][100,:2]-ref['pos'][0,:2]),
                   move5=np.linalg.norm(ref['pos'][250,:2]-ref['pos'][0,:2]))
    rows = []
    for k in range(count):
        row = dict(**meta(name),k=k)
        for g,suffix in enumerate('EG'):
            result = outcomes(d,k,g,ref,count)
            row.update({key+suffix:val for key,val in result.items()})
        rows.append(row)
    return targets,rows

if __name__=='__main__':
    assert (E/'freeze.sha256').read_text().splitlines()==list(digest())
    targets,scores = zip(*each(case))
    tab = pd.DataFrame([row for r in scores for row in r])
    b = pd.read_csv(E/'branches.csv')
    for t,tag in [(.5,'05'),(2.,'20')]:
        q = b[b.t==t].set_index(['name','k']).sort_index()
        for s in 'EG':
            y = tab.set_index(['name','k']).sort_index()['a'+tag+s]
            assert (abs(c.wrap(y-q['yaw'+s]))<1.e-8).all()
    save(targets,'references')
    save(tab,'outcomes')
    print(tab.groupby('domain')[['capE','capG','JE','JG','abortE','abortG']].mean())
