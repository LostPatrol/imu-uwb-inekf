"""All post hoc robustness checks. Keep native starts and restarts separate."""
from analysis import *

EXTRA = [('earlier_',20.6),('restart_',41.2)]
def geometry(prefix,offset):
    b = tab(prefix+'branches')
    z = tab(prefix+'outcomes')
    rows = []
    for _,p in tab(prefix+'records').query('t==0.5').iterrows():
        name = p['name']
        y = b[(b.name==name)&(b.t==.5)].sort_values('k')
        e,g = np.exp(1j*y.yawE.to_numpy()),np.exp(1j*y.yawG.to_numpy())
        x = z[z.name==name].sort_values('k')
        dist = np.array([np.mean(abs(np.roll(e,-k)-g)**2) for k in range(N)])
        k = dist.argmin()
        err = np.mean(np.roll(x.capE.to_numpy(),-k)!=x.capG)
        lower = abs(np.mean(g-e))
        assert lower**2<=dist[k]+1e-10
        assert abs(np.mean(abs(e*np.exp(1j*p.D)-g)**2)-2*(1-p.rho))<1e-9
        assert abs(p.net)<=p.best+1e-9
        assert p.best<=err+1e-9
        rows.append(dict(**meta(name),offset=offset,rightshift=k,right=err,mse=dist[k],
            raw=p.raw,shift=p['shift'],best=p.best,net=p.net,reduction=p.raw-p['shift'],
            E=p.E,G=p.G,deltaJ=p.deltaJ,gap=p.gap,laperr=p.laperr,strength=p.strength,
            varwin=int(p.dP>0),improved=int(p.net>0),coswin=int(p.deltacos>0),
            strong=int(p.strength>.8),wrong90=int(p.laperr>90 and p.strength>.8),
            large=int(p.initerr>90),stableE=np.mean(x.capE*(~x.divergedE)*(~x.failE)),
            stableG=np.mean(x.capG*(~x.divergedG)*(~x.failG))))
    return rows

def motion_tables():
    motion = tab('motion')
    data = []
    for prefix,t in EXTRA:
        z = tab(prefix+'outcomes').query('domain=="Myhal"')
        diag = motion[motion.offset==t]
        tilt = diag.groupby('name').tilt.first()
        for arm in ['E','G']:
            a = z[['name','block','k']].copy()
            for key in ['cap','J','cos05','fail','diverged','abort']:
                a[key] = z[key+arm]
            data.append(a.assign(arm=arm,offset=t,tilt=a.name.map(tilt)))
        data.append(diag)
    v = pd.concat(data,ignore_index=True)
    v['stable'] = v.cap*(~v.diverged)*(~v.fail)
    out = []
    for (t,arm),q in v.groupby(['offset','arm']):
        out.append(dict(offset=t,arm=arm,**macro(q[['block','cap','stable','J','cos05','fail','diverged','abort','tilt']]).to_dict()))
    save(out,'motion_metrics')
    a = v.pivot_table(index=['offset','block','name','tilt'],columns='arm',values='cap').reset_index()
    a['mean'] = a.GE-a.E
    a['reset'] = a.EG-a.E
    a['interaction'] = a.G-a.GE-a.EG+a.E
    a['net'] = a.G-a.E
    a['wide'] = a.wideG-a.wideE
    save(a,'factorial')
    out = []
    for t,g in a.groupby('offset'):
        for b in ['all']+list(g.block.unique()):
            z = g[g.block!=b]
            out.append(dict(offset=t,omit=b,**macro(z.drop(columns='offset')).to_dict(),
                            **ci(z,['net','wide','mean','reset','interaction'])))
    save(out,'leaveone')

if __name__=='__main__':
    for prefix,t in EXTRA:
        tables(*compute(prefix),prefix=prefix)
    v = save([x for prefix,t in [('',0.)]+EXTRA for x in geometry(prefix,t)],'geometry')
    rows = []
    for (offset,dom),g in v.groupby(['offset','domain']):
        for screen in (False,True):
            q = g[g.gap<=.1] if screen else g
            rows.append(dict(domain=dom,screen=screen,n=len(q),blocks=q.block.nunique(),
                             **macro(q).to_dict(),**ci(q,['net','reduction','deltaJ'])))
    save(rows,'robust')
    if (E/'motion.csv').exists():
        motion_tables()
