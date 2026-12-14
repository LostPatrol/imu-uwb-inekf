"""Descriptive test of the single-arc approximation. No effect on the original rules."""
from analysis import *
from supplement import EXTRA

def arc_table():
    rows = []
    for prefix,offset in [('',0.)]+EXTRA:
        z = tab(prefix+'outcomes')
        for _,o in tab(prefix+'records').query('t==.5').iterrows():
            name = o['name']
            r = z[z.name==name].sort_values('k')
            e = r.capE.to_numpy()
            g = r.capG.to_numpy()
            k = int(o.kshift)
            shifted = np.roll(e,-k)
            s = np.mean(shifted!=e)
            count = lambda a: int(np.sum(a!=np.roll(a,1))//2)
            # A single arc of unknown width. Half-circle width saturates this upper bound.
            bound = 2*abs(k)/N
            exact = min(bound,2*e.mean(),2*(1-e.mean()))
            if count(e)<=1:
                assert abs(s-exact)<1e-9
            assert abs(s-o.raw)<=o['shift']+1e-9
            rows.append(dict(**meta(name),offset=offset,arcE=count(e),arcG=count(g),
                             one=int(count(e)==1 and count(g)==1),
                             exactE=exact,translation=s,upper=bound,observed=o.raw,
                             abswidth=abs(o.net),aligned=o.raw-o.best,excess=o.best-abs(o.net),
                             credit=o.raw-o['shift'],residual=o['shift'],mean_error=abs(bound-o.raw),
                             negative=int(o.raw<o['shift']-1e-9)))
    a = save(rows,'arc')
    q = []
    for (dom,t),z in a.groupby(['domain','offset']):
        q.append(dict(domain=dom,n=len(z),**macro(z).to_dict()))
    print(save(q,'arc_summary').round(4).to_string(index=False))

if __name__=='__main__':
    arc_table()
