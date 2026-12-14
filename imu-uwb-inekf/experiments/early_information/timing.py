"""Offline time-alignment control. Transport only initial vertical, keep yaw seeds."""
from tilt import *
from score import outcomes,truth
from scipy.spatial.transform import Slerp

def synced(name,offset):
    raw = stream(name,offset)
    d = data(name,1000,raw)
    t = d['start']
    g = sample(raw[1],t-.5+np.arange(50)*.01+.005,t)
    v = init(d,0)[0].T@c.Z
    for r in SO.from_rotvec((np.radians(g)-d['base'][9:12])*.01):
        v = r.inv().apply(v)
    base = d['base'].copy()
    base[:2] = np.arctan2(v[1],v[2]),np.arctan2(-v[0],np.hypot(v[1],v[2]))
    assert base[2]==d['base'][2]
    return dict(d,base=base)

def experiment(item):
    name,offset = item
    w = synced(name,offset)
    ref,_ = truth(w)
    _,_,x,R,_ = c.my.load(*MY[name])
    v = Slerp(x[:,0],R)(w['start']).inv().apply(c.Z)
    tilt = np.degrees(np.arccos(np.clip(v@(init(w,0)[0].T@c.Z),-1.,1.)))
    rows = []
    for k in range(N):
        row = dict(**meta(name),offset=offset,k=k,tilt=tilt)
        for g,arm in enumerate('EG'):
            o = outcomes(w,k,g,ref,N)
            row.update({key+arm:o[key] for key in ['cap','J','diverged','abort','fail','cos05']})
        rows.append(row)
    return rows

def timing_table():
    rows = []
    for t,x in tab('timing').groupby('offset'):
        z = x.assign(net=x.capG-x.capE,dJ=x.JG-x.JE)
        z0 = z[z.k==0]
        rows.append(dict(**macro(z).to_dict(),**ci(z,['net','dJ']),
                         natE=macro(z0).capE,natG=macro(z0).capG))
    print(save(rows,'timing_summary').round(4).to_string(index=False))

if __name__=='__main__':
    if len(sys.argv)==1:
        save([x for z in each(experiment,[(n,t) for n in MY for t in (20.6,41.2)]) for x in z],'timing')
    timing_table()
