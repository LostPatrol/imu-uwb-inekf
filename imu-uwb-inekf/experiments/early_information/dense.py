"""Numerical quadrature check, using the precomputed shift."""
from restart import TEST
from score import *
from analysis import tab,compare,macro,ci

def case_dense(name):
    d = data(name,1000)
    ref,_ = truth(d)
    rows = []
    for k in range(72):
        if k%3==0:
            continue
        row = dict(**meta(name),k=k)
        for g,suffix in enumerate('EG'):
            o = outcomes(d,k,g,ref,72)
            row.update({key+suffix:o[key] for key in ['cap','J','abort','diverged']})
        rows.append(row)
    return rows

def tables():
    z = tab('outcomes')
    z = z[z.domain!='Dev'].copy()
    z.k *= 3
    z = pd.concat([z,tab('dense_extra')]).sort_values(['name','k'])
    p = tab('records').query('t==0.5').set_index('name')
    records = []
    for name,x in z.groupby('name'):
        assert np.array_equal(x.k,np.arange(72))
        o = p.loc[name]
        q = compare(x.capE.to_numpy(),x.capG.to_numpy(),o.D)
        records.append(dict(**meta(name),**q,deltaJ=(x.JG-x.JE).mean(),base=o.net,
                            abschange=abs(q['net']-o.net),flip=float(q['net']*o.net<0.),
                            gap=o.gap,abort=x.abortE.sum()+x.abortG.sum()))
    s = save(records,'dense')
    out = []
    for domain,q in s.groupby('domain'):
        for mask in (False,True):
            a = q[q.gap<=.1] if mask else q
            out.append(dict(domain=domain,screen=mask,n=len(a),blocks=a.block.nunique(),
                            **macro(a).to_dict(),**ci(a,['net','deltaJ'])))
    print(save(out,'dense_summary')[['domain','screen','n','E','G','net','netLo','netHi','raw','shift','best']].round(4).to_string(index=False))

if __name__=='__main__':
    if len(sys.argv)==1:
        save([x for r in each(case_dense,TEST) for x in r],'dense_extra')
    tables()
