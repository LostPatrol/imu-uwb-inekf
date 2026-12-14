"""One more nonoverlapping start, plus paired attribution and prior checks."""
from restart import *
from functools import partial
from analysis import tab

def manifest2():
    return '\n'.join(sha256((E/('earlier_'+k+'.csv')).read_bytes().replace(b'\r\n',b'\n')).hexdigest()+'  earlier_'+k+'.csv'
                     for k in ['predictions','branches','profile'])+'\n'

def attribution(pair):
    from score import truth
    from scipy.spatial.transform import Slerp
    name,offset = pair
    d = data(name,1000,stream(name,offset))
    ref,gap = truth(d)
    _,_,x,R,_ = c.my.load(*MY[name])
    gravity = Slerp(x[:,0],R)(d['start']).inv().apply(c.Z)
    nominal = init(d,0)[0].T@c.Z
    tilt = np.degrees(np.arccos(np.clip(gravity@nominal,-1.,1.)))
    rows = []
    for k in range(N):
        R,x,P = init(d,k)
        for arm in ['EG','GE','wideE','wideG']:
            mean,reset = int(arm[-1]=='G'),int(arm[-1]=='G')
            P0 = P.copy()
            if arm.startswith('wide'):
                P0[:3,:3] += (.32**2-.08**2)*np.diag([1.,1.,0.])
            else:
                mean = int(arm[0]=='G')
            state,g,_ = f.run(R,x,P0,d['U'],d['Y'],d['idx'],d['A'],d['l'],d['r'],
                              mean,reset,False,True,25,0,0)
            o = f.assess(ref,state)
            yaw = c.wrap(np.arctan2(state[:,3],state[:,0])-ref['yaw'])
            xy = np.linalg.norm(state[:,12:14]-ref['pos'][:,:2],axis=1)
            good = (abs(yaw)<=np.pi/12)&(xy<=.2)
            cap = int(np.any(np.convolve(good[25:],np.ones(101),mode='valid')==101))
            rows.append(dict(**meta(name),offset=offset,tilt=tilt,k=k,arm=arm,cap=cap,J=o['J'],
                             abort=o['abort'],diverged=o['diverged'],fail=o['fail'],
                             cos05=np.cos(yaw[25]),reject=g[:,4].sum()))
    return rows

if __name__=='__main__':
    if sys.argv[1]=='predict':
        a,b,p = zip(*each(partial(forecast,offset=20.6),list(MY)))
        save(a,'earlier_predictions')
        save(pd.concat(b),'earlier_branches')
        save(pd.concat(p),'earlier_profile')
        (E/'earlier.sha256').write_text(manifest2(),encoding='utf8')
    elif sys.argv[1]=='eval':
        assert (E/'earlier.sha256').read_text()==manifest2()
        r,o = zip(*each(partial(evaluate,offset=20.6),list(MY)))
        br = tab('earlier_branches')
        z = pd.DataFrame([x for q in o for x in q])
        for k in 'EG':
            assert np.max(abs(c.wrap(br['yaw'+k]-z['a05'+k])))<1e-8
        save(z,'earlier_outcomes')
        save(r,'earlier_references')
    elif sys.argv[1]=='sensitivity':
        pairs = [(n,t) for t in [20.6,41.2] for n in MY]
        save([x for v in each(attribution,pairs) for x in v],'motion')
    else:
        raise ValueError(sys.argv[1])
