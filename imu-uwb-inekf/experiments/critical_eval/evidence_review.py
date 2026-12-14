"""Pair by physical recording. Avoid treating any yaw grid as independent trials."""
from grid_check import *
import results
import numpy as np

def read(name):
    return pd.read_csv(OUT/(name+'.csv'),dtype={'angle':str})
def save(table,name):
    table.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
def block(n):
    if n[0] in 'BD':
        return 'Myhal'+n[1:]
    return n if n.startswith('M') else n[:2]

def baseline():
    panel=results.panel()
    orig=panel[panel.arm.isin(['EE','L'])]
    ext=read('grid_extra')
    key=['name','angle','arm']
    overlap=orig.merge(ext,on=key,validate='1:1',suffixes=['0',''])
    assert len(overlap)==160 and (overlap.capture==overlap.capture0).all()
    print('repeat',len(overlap),abs(overlap.J-overlap.J0).max())
    assert abs(overlap.J-overlap.J0).max()<1e-8
    a=pd.concat([orig,ext[~ext.angle.isin(['180','natural'])]],ignore_index=True)
    assert len(a)==40*27*2 and not a.duplicated(key).any()
    yaw30=list(map(str,range(-150,181,30)))
    alt=list(map(str,range(-165,180,30)))
    sets=dict(single=['180'],half=['-150','-170','180','170','150'],grid=yaw30,offset=alt,
              circle=yaw30+alt,natural=['natural'])
    rows=[]
    for k,angles in sets.items():
        for name,q in a[a.angle.isin(angles)].groupby('name'):
            assert len(q)==2*len(angles)
            E=q[q.arm=='EE'].set_index('angle').loc[angles]
            L=q[q.arm=='L'].set_index('angle').loc[angles]
            d=L.capture.astype(int)-E.capture.astype(int)
            rows.append(dict(name=name,region=k,n=len(angles),EE=E.capture.mean(),L=L.capture.mean(),
                diff=d.mean(),gain=(d>0).sum(),loss=(d<0).sum(),J_E=E.J.mean(),J_L=L.J.mean(),J=(L.J-E.J).mean(),
                stable=((L.capture&~L.fail).astype(int)-(E.capture&~E.fail).astype(int)).mean(),
                delay=(L.delay-E.delay).mean()))
    return pd.DataFrame(rows),panel

def into(p):
    prior=HERE.parent/'output_lift/evidence'
    data=[pd.read_csv(prior/(f+'.csv'),dtype={'angle':str}) for f in ['controls','transfer','cross']]
    data.append(pd.read_csv(HERE.parent/'group_moments/evidence/paired.csv',dtype={'angle':str}))
    extra=pd.concat(data)
    extra=extra[extra.arm.isin(['A','EA','EF'])]
    cur=pd.concat([p[p.arm.isin(['F','EE','KA','L'])],extra],ignore_index=True)
    assert not cur.duplicated(['name','angle','arm']).any()
    assert cur.groupby(['name','arm']).size().eq(13).all() and len(cur)==40*13*7
    cur['region']=np.where(cur.angle=='natural','natural','grid')
    rows=[]
    for metric in ['capture','J']:
        v=cur.groupby(['name','region','arm'])[metric].mean().unstack()
        v['obsG']=v.F-v.A
        v['obsE']=v.EF-v.EA
        v['retG']=v.F-v.EF
        v['retA']=v.A-v.EA
        v['interact']=v.obsG-v.obsE
        v['F_EE']=v.F-v.EE
        v['F_KA']=v.F-v.KA
        v['L_EE']=v.L-v.EE
        v['metric']=metric
        rows.append(v.reset_index())
    return pd.concat(rows)

def collect(x):
    x['panel']=np.where(x.name.isin(OLD),'old','new')
    x['block']=x.name.map(block)
    x['platform']=x.name.str[0]
    return x

def summaries(x,values):
    rng=np.random.default_rng(823)
    rows=[]
    for panel in ['old','new','all']+list('TUBVMD'):
        s=x[(x.panel==panel)|(panel=='all')|(x.platform==panel)]
        for (reg,metric),g in s.groupby(['region','metric']):
            for unit in ['name','block']:
                a=g.groupby(unit)[values].mean()
                n=len(a)
                ids=rng.integers(n,size=(10000,n))
                means=a.to_numpy()[ids].mean(axis=1)
                for j,k in enumerate(values):
                    lo,hi=np.quantile(means[:,j],[.025,.975])
                    y=a[k]
                    rows.append(dict(panel=panel,region=reg,metric=metric,unit=unit,term=k,n=n,value=y.mean(),
                        win=(y>1.e-10).sum(),loss=(y< -1.e-10).sum(),low=lo,high=hi,
                        omitmin=(y.sum()-y.max())/(n-1),omitmax=(y.sum()-y.min())/(n-1)))
    return pd.DataFrame(rows)

def main():
    z,p=baseline()
    z=collect(z)
    z['metric']='replay'
    save(z,'records')
    s=summaries(z,['EE','L','diff','J','delay','stable'])
    save(s,'grid')
    d=collect(into(p))
    save(d,'factor_records')
    q=summaries(d,['obsG','obsE','retG','retA','interact','F_EE','F_KA','L_EE'])
    save(q,'factor')
    print(z.groupby(['panel','region'])[['EE','L','diff','J','stable']].mean().round(4))
    print(s[(s.term=='diff')&(s.panel=='all')].round(4).to_string(index=False))
    print(d[d.metric=='capture'].groupby(['panel','region'])[['obsG','obsE','retG','retA','interact','F_EE','F_KA']].mean().round(4))
    ds=read('law')
    for k in ['paired','marginal','noisy']:
        ds[k]=.5*(ds[k+'0']+ds[k+'1'])
    totals=ds.groupby('slot')[['paired','marginal','noisy','repeat','noisy_repeat','sd']].median().reset_index()
    save(totals,'distance_summary')
    print(totals.round(4))

if __name__=='__main__':
    main()
