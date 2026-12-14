"""Full coverage, prior sensitivity and ranking checks against the frozen matched runs."""
from util_stats import *

def evaluate():
    x=read('width_raw')
    assert x.groupby(['name','arm','sd']).size().eq(15).all() and len(x)==6480
    base=results.panel()
    cmp=pd.concat([base.loc[base.group.isin(['T','U','V'])&base.arm.isin(['EE','L'])],
                   read('grid_extra').loc[lambda x:x.name.str[0].isin(['T','U','V'])&x.angle.isin(['-170','170'])],
                   read('extra')])
    k=['angle','arm','name']
    joint=x[x.sd==2].merge(cmp,on=k,validate='1:1',suffixes=['','_ref'])
    assert len(joint)==2160 and (joint.capture==joint.capture_ref).all()
    print('J difference',abs(joint.J-joint.J_ref).max())
    assert abs(joint.J-joint.J_ref).max()<1e-7
    sets={'half':['-170','170','150','-150','180'],'grid':list(map(str,range(-150,181,30))),
          'natural':['natural'],'single':['180']}
    rows=[]
    for key,angles in sets.items():
        sub=x[x.angle.isin(angles)]
        for s,g in sub.groupby('sd'):
            a=g.pivot(index=['name','angle'],columns='arm',values='capture').astype(float).groupby(level=0).mean()
            for unit in ['name','trial']:
                v=a if unit=='name' else a.groupby(a.index.map(flight)).mean()
                rows.append(dict(region=key,sd=s,unit=unit,L=v.L.mean(),EE=v.EE.mean(),diff=(v.L-v.EE).mean(),
                                 Lwins=(v.L>v.EE).sum(),EEwins=(v.L<v.EE).sum()))
    s=pd.DataFrame(rows)
    save(s,'widths')
    print(s[s.unit=='name'].round(4))
    print(x.groupby(['sd','arm'])[['diverged','abort']].sum())

def diagnostics():
    a=read('flight_records')
    pv=a.pivot(index='name',columns='region',values='diff')
    save(pd.crosstab(np.sign(pv.half),np.sign(pv.circle)).reset_index(),'signs')
    b=a.assign(layout=a.trial//10)
    r=[]
    for part,g in list(b.groupby('layout'))+[(f'exclude{j}',b[b.layout!=j]) for j in range(1,5)]:
        for reg,z in g.groupby('region'):
            r.append(dict(group=part,region=reg,n=len(z),EE=z.EE.mean(),L=z.L.mean(),diff=z['diff'].mean()))
    save(pd.DataFrame(r),'layouts')
    print(a.groupby('region')[['L','EE']].sum().mul(pd.Series(dict(circle=24,half=5,single=1,natural=1,grid=12,offset=12)),axis=0))
    print(pd.DataFrame(r).query("region in ('circle','half')").round(4))

if __name__=='__main__':
    diagnostics()
    evaluate()
