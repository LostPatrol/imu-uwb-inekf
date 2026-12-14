"""Preserve every failure, distinguish circular quadrature, sensor start and recording block."""
from study import *
from itertools import product

keys = ['domain','block','name','offset','method']
cols = ['cap','stable','angle','J','Jso','delay','abort','div','fail','lo','hi','tilt05','yaw05','pos05']
def interval(a):
    a = np.asarray(a)
    rng = np.random.default_rng(151226)
    sims = a[rng.integers(len(a),size=(20000,len(a)))].mean(axis=1)
    return np.quantile(sims,[.025,.975],axis=0)

def summarize(z,factors,outcomes):
    rows = []
    for index,g in z.groupby(factors):
        by = g.groupby('block')[outcomes].mean()
        lo,hi = interval(by.to_numpy())
        a = dict(zip(factors,index))
        a.update(n=len(g),blocks=len(by))
        for j,col in enumerate(outcomes):
            a[col] = by[col].mean()
            a[col+'Lo'] = lo[j]
            a[col+'Hi'] = hi[j]
        if 'net' in outcomes:
            x = by.net.to_numpy()
            if len(x)>1:
                left = (x.sum()-x)/(len(x)-1)
                a.update(omitMin=left.min(),omitMax=left.max())
            signs = np.array(list(product([-1,1],repeat=len(by))))
            a['flipP'] = (abs(signs@x)>=abs(x.sum())-1e-12).mean()
        rows.append(a)
    return pd.DataFrame(rows)

def aggregate():
    a = tab('audit')
    more = tab('more_audit')
    sh = tab('short')
    z = pd.concat([tab('main'),tab('old'),tab('more'),tab('wide'),tab('gaussian'),sh.assign(k=0),
                   tab('iso').assign(method='Iso')],ignore_index=True)
    cols0 = keys+['tilt','yaw','gap']
    aug = pd.concat([a,more,sh])
    q = aug.query('method=="Fresh"')
    base = pd.concat([aug[cols0],q[cols0].assign(method='Wide'),q[cols0].assign(method='Gaussian'),q[cols0].assign(method='Iso')])
    assert not z.duplicated(keys+['k']).any()
    rows = []
    for group,g in z.groupby(keys):
        assert len(g) in [1,N]
        for mode in (['sensor','circle'] if len(g)>1 else ['sensor']):
            v = g[g.k==0] if mode=='sensor' else g
            row = dict(zip(keys,group))
            for c0 in cols:
                for arm in ['EE','GG']:
                    row[c0+arm] = v[c0+arm].mean()
                row['d'+c0] = row[c0+'GG']-row[c0+'EE']
            row.update(mode=mode,net=row['dcap'],win=(v.capGG>v.capEE).mean(),
                       loss=(v.capGG<v.capEE).mean(),lower=row['loGG']-row['hiEE'],
                       upper=row['hiGG']-row['loEE'])
            rows.append(row)
    z = pd.DataFrame(rows).merge(base,on=keys,validate='many_to_one')
    assert len(z)==len(rows)
    z['set'] = np.where(z.offset==0,'start',np.where(z.offset<=41.2,'main','extra'))
    save(z,'records')
    report = ['tilt','yaw','capEE','capGG','net','angleEE','angleGG','dangle','stableEE','stableGG','dstable',
              'JEE','JGG','dJ','dJso','ddelay','divEE','divGG','abortEE','abortGG','win','loss','lower','upper']
    result = summarize(z,['domain','set','mode','method'],report)
    save(result,'summary')
    save(summarize(z,['domain','offset','mode','method'],report),'by_clock')
    save(z.groupby(['domain','set','mode','method','block'],as_index=False)[report].mean(),'blocks')
    m = z.query('mode=="circle" and domain=="Myhal" and offset>0')
    w = m.pivot_table(index=['block','name','offset','set'],columns='method',values='net')
    contrasts = []
    for method in ['Old','History','Tilt3','Wide','Iso','Gaussian']:
        t = (w.Fresh-w[method]).dropna().rename('net').reset_index()
        contrasts.append(t.assign(other=method))
    save(summarize(pd.concat(contrasts),['set','other'],['net']),'contrasts')
    v = m[m.method.isin(['Fresh','Wide','Gaussian','Iso'])].copy()
    v['large'] = v.tilt>30
    hh = v.groupby(['set','method','large']).agg(n=('net','size'),sessions=('block','nunique'),
         net=('net','mean'),wins=('net',lambda a:(a>0).sum()),losses=('net',lambda a:(a<0).sum()),
         J=('dJ','mean'),angle=('dangle','mean'),EE=('capEE','mean'),GG=('capGG','mean'))
    save(hh.reset_index(),'strata')
    return result

def factorial():
    u = tab('main').merge(tab('cross'),on=keys+['k'])
    u['meanOnly'] = u.capGE-u.capEE
    u['reset'] = u.capEG-u.capEE
    u['interaction'] = u.capGG-u.capGE-u.capEG+u.capEE
    u['net'] = u.capGG-u.capEE
    columns = ['capEE','capGE','capEG','capGG','net','meanOnly','reset','interaction']
    a = pd.concat([u.assign(mode='circle'),u[u.k==0].assign(mode='sensor')])
    z = a.groupby(keys+['mode'],as_index=False)[columns].mean()
    save(z,'factorial')
    save(summarize(z,['offset','mode'],columns),'terms')
    save(summarize(z,['domain','mode'],columns),'pooled_terms')

def survey_table():
    z = tab('survey')
    counts = z.groupby('domain').valid.agg(['size','sum'])
    p = z[z.valid==1].copy()
    for k in ['fresh','history','mean']:
        p[k+'30'] = (p[k]>30).astype(float)
    cols = ['fresh','history','mean','fresh30','history30','mean30']
    v = p.groupby(['domain','block','name'],as_index=False)[cols].mean()
    save(v,'survey_by_record')
    q = v.groupby(['domain','block'])[cols].mean().groupby('domain').mean()
    save(q.join(counts).reset_index(),'survey_summary')

def local_table():
    q = tab('local')
    cols = ['horizontal','vertical','gain','cosTilt','absTilt','cosSO','cosYaw','cross','dU']
    v = q.groupby(['domain','method','block'])[cols].mean().groupby(level=[0,1]).mean()
    totals = q.groupby(['domain','method'])[['packets','pos','neg','flip','rejectE','rejectSwap']].sum()
    save(v.join(totals).reset_index(),'local_summary')

if __name__=='__main__':
    survey_table()
    local_table()
    factorial()
    result = aggregate()
    print(result.query('mode=="circle"')[['domain','set','method','n','blocks','capEE','capGG','net','netLo','netHi','dJ']].round(4).to_string(index=False))
