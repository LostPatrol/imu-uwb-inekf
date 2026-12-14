"""Pointwise worst-case gap analysis. Mark optical interpolation over >100 ms as unknown."""
from score import *
from restart import stream
from analysis import macro,tab

def one(pair):
    name,prefix,offset = pair
    d = data(name,1000,stream(name,offset))
    ref,gap = truth(d)
    _,_,x,_,_ = c.my.load(*MY[name])
    t = d['t']+d['start']
    j = np.searchsorted(x[:,0],t)
    bad = (x[j,0]-x[j-1,0]>.1)&(x[j,0]!=t)
    z = tab(prefix+'outcomes')
    rows = []
    for r in z[z.name==name].itertuples():
        row = dict(**meta(name),k=r.k,offset=offset,gap=gap,unknown=int(bad.sum()))
        for g,arm in enumerate('EG'):
            cap = getattr(r,'cap'+arm)
            lo,hi = cap,cap
            if bad.any():
                s = run(d,r.k,g)[0]
                yaw = c.wrap(np.arctan2(s[:,3],s[:,0])-ref['yaw'])
                xy = np.linalg.norm(s[:,12:14]-ref['pos'][:,:2],axis=1)
                ok = (abs(yaw)<=np.pi/12)&(xy<=.2)
                test = lambda good: int(np.any(np.convolve(good[25:],np.ones(101),mode='valid')==101))
                lo,hi = test(ok&~bad),test(ok|bad)
                assert lo<=cap<=hi and test(ok)==cap
            row['lo'+arm],row['hi'+arm] = lo,hi
        row.update(lower=row['loG']-row['hiE'],upper=row['hiG']-row['loE'])
        rows.append(row)
    return rows

if __name__=='__main__':
    items = [(name,pr,t) for name in MY for pr,t in [('earlier_',20.6),('restart_',41.2)]]
    z = save([x for r in each(one,items) for x in r],'gaps')
    for t,a in z.groupby('offset'):
        print(t,macro(a)[['lower','upper']])
