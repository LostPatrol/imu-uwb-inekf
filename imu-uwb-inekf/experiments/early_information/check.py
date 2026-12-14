"""Numerical, causal and artifact checks; no post-hoc threshold selection."""
from analysis import *
from predict import digest
from restart import manifest
from motion import manifest2
from supplement import EXTRA

def audit():
    assert (E/'freeze.sha256').read_text().splitlines()==list(digest())
    assert (E/'restart.sha256').read_text()==manifest()
    assert (E/'earlier.sha256').read_text()==manifest2()
    for (prefix,t),n in zip([('',0.)]+EXTRA,[67,19,43]):
        b = tab(prefix+'branches')
        s = tab(prefix+'outcomes')
        z = tab(prefix+'records')
        assert len(s)==n*N and len(z)==n*(1 if prefix else 2)
        assert not s.duplicated(['name','k']).any()
        for arm in 'EG':
            assert b['check'+arm].max()<1e-8
            assert (s['J'+arm].between(0.,1.)).all()
            for sec,tag in [(.5,'05'),(2.,'20')][:1 if prefix else 2]:
                a = b[b.t==sec].set_index(['name','k'])['yaw'+arm]
                y = s.set_index(['name','k'])['a'+tag+arm]
                assert np.max(abs(c.wrap(y-a)))<1e-8
        assert np.max(abs(z.net-z.W+z.L))<1e-9
        assert np.max(abs(z.raw-z.W-z.L))<1e-9
        assert (z.best+1e-9>=abs(z.net)).all()
        assert (z.ceiling+1e-9>=abs(z.deltacos)).all()
        assert (z.admissible+1e-9>=abs(z.dlap)).all()
        for name in z.name.unique():
            a = z[z.name==name].iloc[0]
            r = s[s.name==name].sort_values('k')
            y = np.mean(np.roll(r.capE.to_numpy(),-int(a.kshift))!=r.capG)
            assert abs(y-a['shift'])<1e-9
        print(prefix or 'native',n,'records',len(s),'paired launches, OK')
    assert len(tab('motion'))==38*24*4
    for key in ['timing','tilt_only','gaps']:
        assert len(tab(key))==38*24
    assert len(tab('dense_extra'))==43*48
    assert len(tab('proxy'))==129
    for key in ['motion_metrics','tilt_summary','timing_summary','dense_summary','robust']:
        assert tab(key).notna().all().all()
    print('Input hashes, bounds, geometry, group sizes and finite tables verified.')

if __name__=='__main__':
    audit()
