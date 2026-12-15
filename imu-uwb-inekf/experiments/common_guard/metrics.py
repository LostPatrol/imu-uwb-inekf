"""Reference-only scoring and aggregation. The same corrections are evaluated at 1 and 20 Hz."""
from policy import OUT,ARMS,np,pd,RHO,norm,load,plans,train,critical,translate


def distance(points):
    """Distance of the origin to each translated 4-point hull."""
    best = points[:,0].copy()
    squared = (best*best).sum(1)
    for j in range(4):
        for k in range(j):
            x = points[:,j]
            u = points[:,k]-x
            t = np.clip(-(x*u).sum(1)/np.maximum((u*u).sum(1),1.e-28),0.,1.)
            y = x+t[:,None]*u
            w = (y*y).sum(1)
            smaller = w<squared
            best[smaller] = y[smaller]
            squared = np.minimum(squared,w)
    inside = np.einsum('ijk,ik->ij',points-best[:,None],best).min(1)<-1.e-10
    return np.where(inside,0.,np.sqrt(squared))


def assess(action,data,arm):
    rel = data[arm+'_rel']
    w = data[arm+'_w']
    ok = data['valid']
    yaw = data[arm+'_yaw']
    h = data[arm+'_h']
    winner = rel[np.arange(len(rel))[:,None],np.arange(20),w]
    size = norm(action)
    act = size>1.e-9
    h1 = h.copy()
    if act.any():
        h1[act] = distance((rel[act]-action[act,None,None]).reshape(-1,4,2)).reshape(-1,20)
    e0,e1 = norm(winner),norm(winner-action[:,None])
    gain = 2.*np.einsum('itjk,ik->itj',rel,action).min(-1)-size[:,None]**2
    good = gain>=size[:,None]**2-1.e-10
    a = act&ok[:,0]
    hit = a&(h[:,0]>RHO)
    safe = hit&good[:,0]
    row = dict(n=ok[:,0].astype(int),risk=(ok[:,0]&(h[:,0]>RHO)).astype(int),
               act=a,hit=hit,safe=safe,violate=a&~safe,worse=a&(gain[:,0]<-1.e-10),
               smaller=a&(gain[:,0]>1.e-10),length=size*a,real=act)
    for label,mask in [('now',ok[:,:1]),('hold',ok)]:
        L = mask.shape[1]
        for name,val in dict(samples=ok,hbad=h>RHO,after=h1>RHO,
                             loss0=e0>RHO,loss1=e1>RHO,
                             J0=yaw&(e0<=RHO),J1=yaw&(e1<=RHO),
                             fix=(e0>RHO)&(e1<=RHO),harm=(e0<=RHO)&(e1>RHO),
                             fixed=(h>RHO)&(h1<=RHO),spoiled=(h<=RHO)&(h1>RHO),
                             changed=np.broadcast_to(act[:,None],ok.shape),
                             joint=good&act[:,None],
                             err0=e0,err1=e1,sq0=e0**2,sq1=e1**2).items():
            row[label+'_'+name] = np.where(mask,val[:,:L],0).sum(1)
    return pd.DataFrame(row)


def more(meta,data,arm):
    j = ARMS.index(arm)
    h = data[arm+'_h'][:,0]
    rel = data[arm+'_rel'][:,0]
    valid = data['valid'][:,0]
    with np.load(OUT/'conditional.npz') as z:
        a,names = z['v'][:,j],z['modes']
    for l,name in enumerate(names):
        v = a[:,l,1]
        yield name+'_raw',translate(v,0.),None
        guard,table = train(meta,valid,critical(v,h,rel))
        yield name,translate(v,guard),table
        if name=='motion':
            yield 'motion_single',translate(a[:,l,0],0.),None
            yield 'motion_gate',translate(v,0.)*(data[arm+'_gate']>np.log(1200))[:,None],None
    other = 1-j
    yield 'swap_raw',translate(data['delete'][:,other,0],0.),None


def save(name,df):
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')


def aggregate(records):
    ix = ['arm','mode','phase']
    group = ix+['source','unit']
    counts = records.groupby(group).sum(numeric_only=True).drop(columns='record')
    counts['active_units'] = counts.act>0
    counts['unsafe_units'] = counts.violate>0
    counts['good_units'] = counts.safe>0
    counts['units'] = 1
    units = counts.reset_index()
    measures = {}
    for label in ['now','hold']:
        for name in ['hbad','after','loss0','loss1','J0','J1','err0','err1','sq0','sq1']:
            col = label+'_'+name
            means = records[col]/records[label+'_samples']
            measures['m_'+col] = np.sqrt(means) if name.startswith('sq') else means
    rates = records[group].join(pd.DataFrame(measures))
    rates = rates.groupby(group).mean().reset_index().groupby(ix+['source']).mean(numeric_only=True)
    per_source = units.groupby(ix+['source']).sum(numeric_only=True).join(rates).reset_index()
    total = units.groupby(ix).sum(numeric_only=True).join(rates.groupby(ix).mean()).reset_index()
    total['source'] = 'ALL'
    return pd.concat([total,per_source],ignore_index=True)


def summarize():
    meta,data = load()
    records,tables,alerts = [],[],[]
    keep = ['record','source','unit','name','t']
    from secondary import extras
    for arm in ARMS:
        for seq in [plans(meta,data,arm),more(meta,data,arm),extras(meta,data,arm)]:
            for name,shift,cal in seq:
                stats = assess(shift,data,arm)
                parts = meta[keep].join(stats)
                parts['phase'] = np.where(meta.t<30,'first','later')
                fired = parts.real
                detail = parts.loc[fired,keep+['n','hit','safe','worse','length','now_after','hold_harm']].copy()
                detail['dx'],detail['dy'] = shift[fired].T
                detail['h'] = data[arm+'_h'][fired,0]
                alerts.append(detail.assign(mode=name,arm=arm))
                rec = parts.drop(columns='t').groupby(keep[:-1]+['phase']).sum().reset_index()
                records.append(rec.assign(mode=name,arm=arm))
                if cal is not None:
                    tables.append(cal.assign(mode=name,arm=arm))
    df = pd.concat(records,ignore_index=True)
    save('guards',pd.concat(tables))
    save('alerts',pd.concat(alerts))
    df.to_csv(OUT/'records.csv.gz',index=False,float_format='%.11g',
              compression=dict(method='gzip',mtime=0))
    alltime = df.drop(columns='phase').groupby(['arm','mode','record','source','unit','name']).sum().reset_index()
    alltime['phase'] = 'both'
    summary = aggregate(pd.concat([df,alltime],ignore_index=True))
    save('results',summary)
    return summary


if __name__=='__main__':
    summarize()
