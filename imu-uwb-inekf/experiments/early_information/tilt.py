"""Post hoc attribution only. The optical tilt intervention never enters a predictor."""
from restart import *
from analysis import tab,macro,ci
from supplement import EXTRA

def rotation_proxy(d,raw):
    t = d['start']
    g = sample(raw[1],t-.5+np.arange(50)*.01+.005,t)
    nominal = init(d,0)[0].T@c.Z
    v = nominal.copy()
    for r in SO.from_rotvec((np.radians(g)-d['base'][9:12])*.01):
        v = r.inv().apply(v)
    return np.arccos(np.clip(v@nominal,-1.,1.))

def proxy(item):
    name,offset = item
    raw = stream(name,offset) if offset else raw_sensors(name)
    a = rotation_proxy(data(name,25,raw),raw)
    return dict(**meta(name),offset=offset,sweep=np.degrees(a),
                select=int(a>.08*np.sqrt(-2*np.log(.05))))

def oracle_tilt(item):
    from score import outcomes,truth
    from scipy.spatial.transform import Slerp
    name,offset = item
    d = data(name,1000,stream(name,offset))
    ref,gap = truth(d)
    _,_,x,R,_ = c.my.load(*MY[name])
    v = Slerp(x[:,0],R)(d['start']).inv().apply(c.Z)
    base = d['base'].copy()
    base[:2] = np.arctan2(v[1],v[2]),np.arctan2(-v[0],np.hypot(v[1],v[2]))
    w = dict(d,base=base)
    rows = []
    for k in range(N):
        A = init(w,k)[0]
        assert np.max(abs(A.T@c.Z-v))<1e-10
        assert abs(c.wrap(np.arctan2(A[1,0],A[0,0])-d['base'][2]-k*2*np.pi/N))<1e-10
        row = dict(**meta(name),offset=offset,k=k)
        for g,arm in enumerate('EG'):
            o = outcomes(w,k,g,ref,N)
            row.update({key+arm:o[key] for key in ['cap','J','diverged','abort','fail','cos05']})
        rows.append(row)
    return rows

def reports():
    rows = []
    for offset,g in tab('tilt_only').groupby('offset'):
        a = g.assign(net=g.capG-g.capE,dJ=g.JG-g.JE)
        rows.append(dict(**macro(a).to_dict(),**ci(a,['net','dJ'])))
    print(save(rows,'tilt_summary').round(4).to_string(index=False))
    q = []
    p = tab('proxy')
    for prefix,t in [('',0.)]+EXTRA:
        z = tab(prefix+'records').query('t==.5')
        a = z.merge(p[p.offset==t][['name','sweep','select']],on='name',validate='1:1')
        assert len(a)==len(z)
        for domain,g in a.groupby('domain'):
            b = g.assign(chosen=np.where(g.select,g.G,g.E),overE=g.select*g.net,
                         overG=(g.select-1)*g.net,natural=np.where(g.select,g.natG,g.natE))
            keys = ['block','sweep','select','E','G','chosen','overE','overG','natural']
            q.append(dict(domain=domain,offset=t,n=len(g),picks=g.select.sum(),
                          **macro(b[keys]).to_dict(),**ci(b,['overE','overG'])))
    print(save(q,'proxy_summary').round(4).to_string(index=False))

if __name__=='__main__':
    if len(sys.argv)==1:
        items = [(n,0.) for n in RECS]+[(n,20.6) for n in MY]+[(n,41.2) for n in TEST]
        save(list(each(proxy,items)),'proxy')
        save([x for z in each(oracle_tilt,[(n,t) for n in MY for t in (20.6,41.2)]) for x in z],'tilt_only')
    reports()
