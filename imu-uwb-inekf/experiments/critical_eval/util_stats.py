"""Combine remaining UTIL with original nonmanual trials. Distinct recording/cluster estimands."""
from evidence_review import *
from trial import HOLD

def flight(n):
    if n.startswith('X'):
        return n[1]+n[3]
    return n[1]+dict(T='6',U='2',V='5')[n[0]]

def combined():
    prior=read('records')
    prior=prior[prior.platform.isin(['T','U','V'])].copy()
    x=read('extra')
    assert x.name.nunique()==48 and x.groupby(['name','arm']).size().eq(27).all()
    rows=[]
    for (name,k),g in x.groupby(['name','arm']):
        for region,values in dict(single=['180'],half=['-150','-170','180','170','150'],
               grid=list(map(str,range(-150,181,30))),offset=list(map(str,range(-165,180,30))),
               circle=list(map(str,range(-165,181,15))),natural=['natural']).items():
            t=g[g.angle.isin(values)].set_index('angle').loc[values]
            rows.append(dict(name=name,arm=k,region=region,capture=t.capture.mean(),J=t.J.mean(),delay=t.delay.mean(),
                              stable=(t.capture&~t.fail).mean()))
    sub=pd.DataFrame(rows).pivot(index=['name','region'],columns='arm')
    out=sub.capture.copy()
    out['diff']=out.L-out.EE
    out['J']=sub.J.L-sub.J.EE
    out['delay']=sub.delay.L-sub.delay.EE
    out['stable']=sub.stable.L-sub.stable.EE
    fields=list(out.columns)
    out=out.reset_index()
    prior['batch']='first24'
    out['batch']='extra48'
    full=pd.concat([prior[out.columns],out],ignore_index=True)
    full['trial']=full.name.map(flight)
    assert full.trial.nunique()==24 and full.name.nunique()==72
    save(full,'flight_records')
    reports=[]
    random=np.random.default_rng(113)
    for label,gp in [('all',full)]+list(full.groupby('batch'))+list(full.groupby(full.trial.str[1])):
        for r,g in gp.groupby('region'):
            for unit in ('name','trial'):
                xx=g.groupby(unit)[fields].mean()
                y=xx['diff'].to_numpy()
                indices=random.integers(0,len(y),(10000,len(y)))
                lo,hi=np.quantile(y[indices].mean(axis=1),[.025,.975])
                reports.append(dict(sample=label,region=r,unit=unit,blocks=len(y),**xx.mean().to_dict(),
                                    wins=sum(y>1.e-10),losses=sum(y< -1.e-10),lo=lo,hi=hi))
    stats=pd.DataFrame(reports)
    save(stats,'flight')
    print(stats[stats['sample'].isin(['all','first24','extra48'])&stats.region.isin(['single','half','circle','natural'])].round(4).to_string(index=False))
    print('extra',x.diverged.sum(),x.abort.sum(),x[x.angle=='natural'].initial.abs().max())
    return full

def widths():
    path=HERE.parent/'basin_audit/evidence'
    p=pd.read_csv(path/'widths.csv',dtype={'angle':str})
    q=pd.read_csv(path/'online_hold.csv',dtype={'angle':str})
    q=q[(q.guard==1)&q.arm.isin(['EE','GG'])].copy()
    q['sd']=2.
    group=pd.concat([p[(~p.legacy)&p.name.isin(HOLD)],q])
    rows=[]
    for sd,z in group.groupby('sd'):
        assert len(z)==360
        for region,angles in [('half',['-150','-170','180','170','150']),('grid',list(map(str,range(-150,181,30)))),('natural',['natural'])]:
            g=z[z.angle.isin(angles)].groupby('arm').capture.mean()
            rows.append(dict(sd=sd,region=region,EE=g.EE,L=g.GG,diff=g.GG-g.EE))
    save(pd.DataFrame(rows),'prior_widths')

if __name__=='__main__':
    widths()
    combined()
