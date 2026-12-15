"""Check archived decisions without replay. Use --raw for sensor-level tests."""
import sys
from policy import OUT,ARMS,load,critical,train,translate,norm,np,pd,RHO
from metrics import distance


def archive_checks():
    meta,data = load()
    s = np.load(OUT/'sensitivity.npy')
    assert len(meta)==7655 and meta.record.nunique()==143
    assert (meta.shared_loss<=meta.base_loss+1.e-6).all()
    assert (meta.split_loss<=meta.base_loss+1.e-6).all()
    assert s[:,11].min()>-1.e-8 and (s[:,8]<=s[:,9]+1.e-10).all()
    assert data['valid'][:,0].sum()==7648
    for j,arm in enumerate(ARMS):
        rel = data[arm+'_rel'][:,0]
        h = data[arm+'_h'][:,0]
        ok = data['valid'][:,0]
        assert (np.abs(distance(rel[ok])-h[ok])<1.e-7).all()
        assert ((h>.2)&ok).sum()==[266,255][j]
        for l in range(4):
            v = data['delete'][:,j,l]
            assert (norm(v)<=norm(data['full'][:,j,l])+1.e-6).all()
            need = critical(v,h,rel)
            guard,table = train(meta,ok,need)
            for src in meta.source.unique():
                changed = need.copy()
                mask = meta.source.to_numpy()==src
                changed[mask] += 1.e4
                t,_ = train(meta,ok,changed)
                assert np.array_equal(t[mask],guard[mask])
            for bound in [guard,0.,.05,.2,1.]:
                action = translate(v,bound)
                step = norm(action)
                inc = np.einsum('ijk,ik->ij',rel,action).min(1)
                fail = (step>1.e-9)&((h<=RHO)|(inc<step**2-1.e-10))
                np.testing.assert_array_equal(fail[ok],(need>bound+1.e-9)[ok])
    survey = pd.read_csv(OUT/'survey.csv')
    assert len(survey)==1531*2*5 and survey.resume.max()<1.e-8 and survey.step.max()<1.e-5
    assert np.allclose(survey.high,survey.hi95)
    assert np.all(survey.high>=survey.low)
    assert not survey.duplicated(['record','arm','t','clamp']).any()
    profile = survey.assign(neg=survey.high<0).groupby(['arm','clamp']).neg.sum()
    assert profile['GG',0]==1476 and profile['EE',0]==1475
    assert profile['GG',1]==profile['EE',1]==0
    details = pd.read_csv(OUT/'results.csv')
    chosen = details.query("source=='ALL' and phase=='both' and arm=='GG' and mode=='info_gate'").iloc[0]
    assert (chosen.act,chosen.hit,chosen.safe)==(22,20,20)
    derivatives = pd.read_csv(OUT/'derivative.csv')
    check = derivatives.groupby(['arm','record','t']).q95.agg(['min','max'])
    assert (check['max']-check['min']).max()<1.e-5
    print('archive OK, 7655 times, two arms, feedback survey and derivatives')


def numerical():
    from scene import read,preintegrate,rotation,samples
    from motion import fit,packet,STD,cost,move
    from proposals import compute,proposals,bridge
    from disks import shortest,circle
    from types import SimpleNamespace
    rng = np.random.default_rng(431)
    rows = []
    seen = set()
    for i in range(143):
        d = read(i)
        if d.source in seen:
            continue
        seen.add(d.source)
        banks,old = read(i,'bank'),proposals(i)
        for j,t in enumerate(samples(d)[:20]):
            k = t*100-60
            data,edges = packet(d,k)
            inp,state,shared,w,split,g = fit(d,data,True)
            np.testing.assert_allclose(shared[2:5],shared[5:],atol=1.e-11)
            err = 0.
            for sw,x,z in [(False,shared,w),(True,split,g)]:
                loss,H,rhs = cost(x,z,*inp,sw)
                step = rng.normal(size=len(rhs))
                step /= norm(step)
                def trial(dt):
                    return cost(*move(x,z,dt*step),*inp,sw)[0]
                der = (trial(1.e-6)-trial(-1.e-6))/2.e-6
                err = max(err,abs(der+rhs@step)/(1+norm(rhs)+loss))
            # At the same physical pose eliminating the extra rotation recovers the old normal matrix.
            L,H0,h0 = cost(shared,w,*inp,False)
            S,H1,h1 = cost(shared,w,*inp,True)
            T = np.vstack([np.eye(15),np.eye(15)[6:9]])
            np.testing.assert_allclose(T.T@H1@T,H0,rtol=1.e-8,atol=1.e-7)
            np.testing.assert_allclose(T.T@h1,h0,atol=1.e-7)
            assert abs(S-L)<1.e-7
            u = rng.normal(size=6)
            def sense(dt):
                x = d.imu[k-200:k].copy()
                x[:,:3] -= dt*STD[3:]*u[3:]
                x[:,3:] -= dt*STD[:3]*u[:3]
                return preintegrate(x,d.lever)[200+np.rint(data[0]*100).astype(int)]
            tangent = (sense(.0001)-sense(-.0001))/.0002
            sensor = norm(tangent-data[2]@u).max()
            # Physically remove future packets. The old states are frozen at t.
            fields = vars(d).copy()
            n = np.searchsorted(d.idx,k,side='right')
            for key in ['idx','y','a','b','pair']:
                fields[key] = fields[key][:n]
            fields['imu'] = d.imu[:k]
            ss = np.stack([getattr(banks,arm)[:,k//5,12:14] for arm in ARMS])
            full,deleted,_,_ = compute(SimpleNamespace(**fields),ss,k)
            prefix = max(np.max(np.abs(full-old['full'][j])),np.max(np.abs(deleted-old['delete'][j])))
            # Rigid frame change at the geometric decision step.
            Q = rotation(np.array([0.,0.,.47]))[0][:2,:2]
            a,p = ss[0],ss[1]+full[1,0]
            eq = norm(bridge(a,p)@Q-bridge(a@Q+3.,p@Q+3.))
            P = (p[:,None]-a[None,:]).reshape(-1,2)
            x,y,r = circle(P)
            if r>1.e-6:
                assert np.isnan(shortest(P,r-1.e-7)[0])
            radius = r+.01
            target = shortest(P,radius)
            assert np.isfinite(target).all() and norm(target-P).max()<=radius+1.e-8
            if norm(target)>1.e-7:
                inward = np.where(abs(norm(target-P)-radius)<1.e-7)[0]
                from scipy.optimize import nnls
                assert nnls((P[inward]-target).T,target)[1]<1.e-6
            rows.append(dict(source=d.source,t=t,grad=err,imu=sensor,prefix=prefix,rigid=eq))
    a = pd.DataFrame(rows)
    print(a.max(numeric_only=True))
    assert a.grad.max()<1.e-6 and a.imu.max()<1.e-7 and a.prefix.max()<1.e-9 and a.rigid.max()<1.e-7
    a.to_csv(OUT/'checks.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    archive_checks()
    if '--raw' in sys.argv:
        numerical()
