"""Replay invariants, causal input checks and all evidence counts."""
from evaluate import *
from align import position_alignment

def check():
    sys.path.insert(0,str(ROOT/'agent/codex/tilt_reset/vendor'))
    z = inputs()
    for k,p in [('short','short_inputs'),('more','more_inputs')]:
        assert (E/(k+'.sha256')).read_text().split()[0]==digest(p)
    checks = []
    old = tab('old').query('domain=="Myhal"')
    for t,pref in [(20.6,'earlier_'),(41.2,'restart_')]:
        v = pd.read_csv(prev.E/(pref+'outcomes.csv')).merge(old[old.offset==t],on=['name','k'])
        assert len(v)==19*N
        for arm in 'EG':
            assert (v['cap'+arm]==v['cap'+arm*2]).all()
            assert max(abs(v['J'+arm]-v['J'+arm*2]))<1e-10
        checks.append(dict(check='old_replay',subject=t,n=len(v),error=max(abs(v.JG-v.JGG))))
    for name,t in [('M12E',20.6),('M21E',41.2),('U31',20.6),('U43',41.2)]:
        a = raw(name)
        d = frame(name,a,t)
        end = d['start']
        q = frame(name,cropped(a,end),t)
        diff = abs(d['base']-q['base']).max()
        for method,dt in [('Fresh',.6),('History',None),('Full3',3.)]:
            r = z[(z.name==name)&(z.offset==t)&(z.method==method)].iloc[0]
            b = cropped(cropped(a,end),end,dt)
            if method=='Full3':
                value,_ = position_alignment(b,end,q['base'])
            else:
                value = q['base'].copy()
                value[:2] = vec2angles(vqf_direction(*b[:2],end))
            diff = max(diff,abs(value-vec(r)).max())
        assert diff<1e-7,diff
        checks.append(dict(check='cutoff',subject=name,n=3,error=diff))
    for item in ['main','old','more','wide','gaussian','iso','cross','short']:
        p = tab(item)
        if item=='short':
            p = p.assign(k=0)
        assert not p.duplicated(['name','method','offset','k']).any()
        for arm in (['EG','GE'] if item=='cross' else ['EE','GG']):
            assert (p['lo'+arm]<=p['cap'+arm]).all() and (p['cap'+arm]<=p['hi'+arm]).all()
            assert (p['J'+arm].between(0,1)).all()
            assert (p['stable'+arm]<=p['cap'+arm]).all()
        checks.append(dict(check='event_bounds',subject=item,n=len(p),error=0))
    s = tab('summary')
    assert abs(s.capGG-s.capEE-s.net).max()<1e-12
    assert abs(s.win-s.loss-s.net).max()<1e-12
    p = tab('local')
    assert len(p)==208
    for k in ['check','identity','finite']:
        assert p[k].max()<1e-7
        checks.append(dict(check='local',subject=k,n=len(p),error=p[k].max()))
    for fname in ['fits','short_fits','more_fits']:
        a = tab(fname)
        assert a.jacerr.max()<2e-5
        checks.append(dict(check='alignment',subject=fname,n=len(a),error=a.jacerr.max()))
    u = tab('factorial')
    assert abs(u.net-u.meanOnly-u.reset-u.interaction).max()<1.e-10
    print(save(checks,'checks').to_string(index=False))

if __name__=='__main__':
    check()
