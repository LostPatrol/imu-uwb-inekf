"""Read committed CSVs only; export all comparisons with the selection and denominators."""
import numpy as np
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
E=HERE/'evidence'
def tab(s):
    return pd.read_csv(E/(s+'.csv'))
def save(df,s):
    df.to_csv(E/(s+'.csv'),index=False,float_format='%.10g')
    return df
def dist(a):
    return abs((a+180)%360-180)

def profile():
    rows=[]
    allcurves=[]
    for extra in (False,True):
        s='_extra' if extra else ''
        free=tab('free'+s)
        x=tab('profile'+s)
        ref=tab('refined')
        for (n,t),a in x.groupby(['name','sec']):
            screen=extra and n in ('C2','T13','T23','T33','T43')
            f=free[(free.name==n)&(free.sec==t)]
            z=ref[(ref.name==n)&(ref.screen==screen)]
            if t==20:
                updated=z[z.tag=='retry']
                for _,v in updated.iterrows():
                    mask=abs(a.seed-v.seed)<1.e-6
                    assert mask.sum()==1
                    if v.cost<a.loc[mask,'cost'].item():
                        for col in ['cost','grad','GN','dec','converged','score']:
                            a.loc[mask,col]=v[col]
            cir=a[a.tag=='circle']
            assert len(cir)==24
            best=f.loc[f.cost.idxmin()]
            mc=a.cost.min()
            b=best if best.cost<mc else a.loc[a.cost.idxmin()]
            loc=a[a.tag=='local'].set_index('offset')
            k=a[a.tag=='minimum'].set_index('offset')
            cur=(k.cost[-2]+k.cost[2]-2*k.cost[0])/np.radians(2)**2
            pair=(loc.cost[180]-b.cost)-.5*(np.radians(dist(b.error-180))/2)**2
            far=cir[dist(cir.heading-b.heading)>=60].cost.min()-b.cost
            desc=dict(name=n,sec=t,screen=screen,err=b.error,cost=b.cost,ptp=cir.cost.max()-cir.cost.min(),
                truthgap=loc.cost[0]-b.cost,anti=loc.cost[180]-b.cost,prior_gap=pair,
                gap60grid=far,curvature=cur,GN=b.GN,free_min=best.cost,free_span=f.cost.max()-best.cost,
                nfree=f.converged.sum(),failed=(~a.converged).sum(),
                yaw_rms=b.yaw_rms,pos_rms=b.pos_rms,gradanti=loc['grad'][180],
                gneg=loc['grad'][175],gpos=loc['grad'][185],score=loc.score[180],
                cost_mismatch=(a.cost1-a.cost2).abs().max(),score_min=b.score)
            if t==20:
                edge=z[z.tag=='edge']
                u=z[z.tag=='anti'].set_index('offset')
                assert len(u)==3
                for deg in [30,60]:
                    desc['gap'+str(deg)]=min(cir[dist(cir.heading-b.heading)>=deg].cost.min(),
                              edge[abs(edge.offset)>=deg].cost.min())-b.cost
                desc.update(anti_slope=(u.cost[1]-u.cost[-1])/(2*np.radians(1)),
                    anti_curv=(u.cost[1]+u.cost[-1]-2*u.cost[0])/np.radians(1)**2,
                    anti_branch=abs(u.cost1-u.cost2).max(),
                    opposite_sign=loc['grad'][175]*loc['grad'][185]<0,
                    far_robust=desc['gap60']>=5 and abs(b.error)<=15 and f.converged.all()
                               and desc['free_span']<.01 and desc['failed']==0 and z.converged.all())
            rows.append(desc)
            c=cir[['name','sec','error','cost','converged']].copy()
            c['screen']=screen
            c['relative']=c.cost-b.cost
            allcurves.append(c)
    save(pd.concat(allcurves),'curves')
    return save(pd.DataFrame(rows),'separation')

def panels():
    a=[]
    for split in ['dev','hold']:
        m=tab('online_'+split)
        m['split']=split
        m['sd']=2.
        a.append(m)
    v=tab('widths')
    v['split']=np.where(v.name.isin(a[0].name),'dev','hold')
    v['guard']=1
    a.append(v[~v.legacy])
    x=pd.concat(a,ignore_index=True)
    off=pd.to_numeric(x.angle,errors='coerce')
    out=[]
    for tag,mask in [('circle',off.notna()&(off.abs()!=170)),('stress',off.abs()>=150),('natural',off.isna())]:
        z=x[mask].groupby(['split','name','sd','guard','arm'])[['capture','delay','J','fail','diverged','abort','rejected']].mean().reset_index()
        z['panel']=tag
        z['block']=z.name.map(lambda a:a[:2] if a.startswith('T') else a)
        out.append(z)
    paired=save(pd.concat(out),'per_record')
    fields=['capture','delay','J','fail','diverged','abort','rejected']
    labels=['split','panel','sd','guard','arm']
    summary=paired.groupby(labels)[fields].mean().reset_index()
    save(summary,'summary')
    z=paired.groupby(labels+['block'])[fields].mean().reset_index()
    save(z.groupby(labels)[fields].mean().reset_index(),'blocks')
    contrasts=[]
    for key,m in paired[(paired.sd==2)&(paired.split=='hold')].groupby(['guard','panel']):
        for label in ['capture','J','fail']:
            u=m.pivot(index='name',columns='arm',values=label)
            d=u.GG-u.EE
            rng=np.random.default_rng(119)
            boot=rng.choice(d.to_numpy(),(20000,len(d))).mean(axis=1)
            contrasts.append(dict(guard=key[0],panel=key[1],metric=label,n=len(u),win=(d>1e-9).sum(),
                   loss=(d< -1e-9).sum(),delta=d.mean(),lower=np.quantile(boot,.025),upper=np.quantile(boot,.975),
                   mean=(u.GE-u.EE).mean(),reset=(u.EG-u.EE).mean(),
                   interaction=(u.GG-u.GE-u.EG+u.EE).mean()))
    save(pd.DataFrame(contrasts),'contrasts')
    return summary

def pool():
    x=pd.concat([tab('online_'+s) for s in ['dev','hold']])
    y=tab('screened')
    x=x[(x.guard==0)&(~x.name.isin(y.name))&x.arm.isin(['EE','GG'])]
    a=pd.concat([x,y],ignore_index=True)
    b=tab('separation')
    b=b[(b.sec==20)&~((b.name=='C2')&~b.screen)]
    agg=[]
    for n,w in a.groupby('name'):
        o=pd.to_numeric(w.angle,errors='coerce')
        rec={'name':n}
        for code,mask in [('circle',o.abs().isin(range(0,181,30))),('stress',o.abs()>=150),('pi',o==180)]:
            for arm in ['EE','GG']:
                p=w[mask&(w.arm==arm)]
                rec[code+'_'+arm]=p.capture.mean()
                rec[code+'_J_'+arm]=p.J.mean()
        agg.append(rec)
    return save(b.merge(pd.DataFrame(agg),on='name',validate='one_to_one'),'matched_profile')

def shifts():
    a=tab('shift_predictions')
    a['chosen']=np.where(a.predict=='GG',a.cap_G,a.cap_E)
    a['winsG']=a.winner=='GG'
    a['winsE']=a.winner=='EE'
    a['hit']=a.winner==a.predict
    return save(a.groupby('name').agg(dict(D='first',err='median',base='median',cap_E='sum',cap_G='sum',
             winsG='sum',winsE='sum',hit='sum',chosen='sum',shift_miss='sum',original_miss='sum')).reset_index(),'shift_score')

if __name__=='__main__':
    profile()
    s=panels()
    c=pool()
    print(c[['name','err','gap30','gap60','far_robust','prior_gap','score','anti_slope','anti_curv',
         'opposite_sign','stress_EE','stress_GG','pi_EE','pi_GG']].round(2).to_string(index=False))
    print(s.query('split=="hold" and guard==1 and arm in ["EE","GG"]').round(3).to_string(index=False))
    print(shifts().round(2).to_string(index=False))
