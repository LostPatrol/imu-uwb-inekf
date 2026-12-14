"""All outcomes are paired over the same initialization. No seed-level inference."""
from cases import *

def tab(key):
    return pd.read_csv(E/(key+'.csv'))

def macro(z):
    return z.groupby('block').mean(numeric_only=True).mean()

def ci(z,cols):
    x = z.groupby('block')[cols].mean().to_numpy()
    rng = np.random.default_rng(151226)
    means = x[rng.integers(len(x),size=(20000,len(x)))].mean(axis=1)
    return {key+tag:v for key,vals in zip(cols,np.quantile(means,[.025,.975],axis=0).T)
            for tag,v in zip(['Lo','Hi'],vals)}

def compare(e,g,D):
    n = len(e)
    k = int(np.rint(n*D/(2*np.pi)))
    loss = np.array([np.mean(np.roll(e,-j)!=g) for j in range(n)])
    net = g.mean()-e.mean()
    return dict(E=e.mean(),G=g.mean(),net=net,W=np.mean(g>e),L=np.mean(g<e),both=np.mean(g*e),
                raw=loss[0],shift=loss[k%n],best=loss.min(),absnet=abs(net),
                shape=loss.min()-abs(net),bestk=np.argmin(loss),kshift=k)

def design(z):
    # Frozen train set, standardization on train only. Ridge penalty n_train.
    dev = z.domain=='Dev'
    X = z[['dP','dNIS','dNLL','mix','conc','rho','ceiling','dlap','strength','dplain','dgyro']].copy()
    X['sinD'] = np.sin(z.D)
    X['cosD'] = np.cos(z.D)
    X = ((X-X[dev].mean())/X[dev].std()).to_numpy()
    y = z.net[dev].to_numpy()
    A = X[dev]
    w = np.linalg.solve(A.T@A+np.eye(X.shape[1])*len(y),A.T@(y-y.mean()))
    return X@w+y.mean(),y.mean()

def compute(prefix=""):
    pred,br,s,ref = map(lambda key:tab(prefix+key),['predictions','branches','outcomes','references'])
    rec,detail = [],[]
    for _,row in pred.iterrows():
        t = row.t
        key = '05' if t==.5 else '20'
        name = row['name']
        z = s[s.name==name].sort_values('k')
        b = br[(br.name==name)&(br.t==t)].sort_values('k')
        r = ref[ref.name==name].iloc[0]
        truth = r['yaw'+key]
        x = {**row.to_dict(),'truth':truth,'initerr':abs(np.degrees(z.initialE.iat[0]*np.pi/180)),
             'laperr':abs(np.degrees(c.wrap(row.lap-truth))),
             'plainerr':abs(np.degrees(c.wrap(row.plain-truth))),
             'gyroerr':abs(np.degrees(c.wrap(row.gyro-truth))),
             'move':r['move'+key],'gap':r.gap,'deg':np.degrees(abs(row.D))}
        x['initlaperr'] = abs(np.degrees(c.wrap(row.init-r.init)))
        which = 'cap' if t==.5 else 'late'
        e,g = (z[which+i].to_numpy() for i in 'EG')
        x.update(compare(e,g,row.D))
        x['gridA'] = (g-e)[::2].mean()
        x['gridB'] = (g-e)[1::2].mean()
        x['gridflip'] = float(x['gridA']*x['gridB']<0.)
        x['natE'],x['natG'] = e[0],g[0]
        x['pos'],x['neg'] = int(x['net']>0),int(x['net']<0)
        x['admissible'] = x['ceiling']*x['strength']
        for j in ['J','delay','fail','diverged','abort','cos'+key,'hit'+key]:
            base = j[:-2] if j.endswith(key) else j
            for arm in 'EG':
                x[base+arm] = z[j+arm].mean()
            x['delta'+base] = x[base+'G']-x[base+'E']
        assert abs(x['deltacos'])<=x['ceiling']+1e-9
        assert abs(x['dlap'])<=x['admissible']+1e-9
        rec.append(x)
        view = b.copy()
        view['E'],view['G'] = e,g
        view['cosE'],view['cosG'] = (z['cos'+key+i].to_numpy() for i in 'EG')
        view['hitE'],view['hitG'] = (z['hit'+key+i].to_numpy() for i in 'EG')
        detail.append(view)
    records = pd.DataFrame(rec)
    for t,z in records.groupby('t'):
        if prefix:
            dev = tab('records').query('domain=="Dev" and t==@t')
            z = pd.concat([dev,z],ignore_index=True)
            ridge,const = design(z)
            records['ridge'],records['constant'] = ridge[len(dev):],const
        else:
            records.loc[z.index,'ridge'],records.loc[z.index,'constant'] = design(z)
    return save(records,prefix+'records'),pd.concat(detail,ignore_index=True)

def performance(z,signal,mode,name):
    pick = np.asarray(signal)>0
    group = z.assign(chosen=np.where(pick,z.G,z.E),chooseG=pick*1.,
                     delta=np.where(pick,z.G-z.E,0.),discord=(z.G!=z.E)*1.,
                     hits=((z.G!=z.E)&(pick==(z.G>z.E)))*1.,
                     cosine=np.where(pick,z.cosG,z.cosE),hit=np.where(pick,z.hitG,z.hitE))
    metrics = ['chosen','delta','chooseG','discord','hits','cosine','hit']
    q = group.groupby('block')[metrics].mean().mean().to_dict()
    q['accuracy'] = q['hits']/q['discord'] if q['discord'] else np.nan
    q.update(ci(group,['delta']))
    if mode=='record':
        q['J'] = macro(z.assign(val=np.where(pick,z.JG,z.JE)))['val']
        if name in ('ridge','constant','E'):
            y = signal if name!='E' else np.zeros(len(z))
            q['mae'] = macro(z.assign(err=abs(y-z.net)))['err']
    return dict(t=z.t.iat[0],domain=z.domain.iat[0],mode=mode,rule=name,
                correct=int(group.hits.sum()),pairs=int(group.discord.sum()),**q)

def tables(records,branches,prefix=''):
    summaries,perf = [],[]
    for (dom,t),z in records.groupby(['domain','t']):
        cols = ['net','deltaJ','deltadelay','deltacos','deltahit','shift','raw','best']
        vals = macro(z).to_dict()
        summaries.append(dict(domain=dom,n=len(z),blocks=z.block.nunique(),**vals,**ci(z,cols)))
        b = branches[(branches.domain==dom)&(branches.t==t)]
        for mode,v in [('record',z),('grid',b),('natural',b[b.k==0])]:
            rules = (['conc','dP','dNIS','dNLL','mix','dlap','dplain','dgyro','ridge','constant']
                     if mode=='record' else ['P','NIS','NLL','lap','plain','gyro'])
            for rule in ['E','G']+rules+['oracle']:
                sig = {'E':np.zeros(len(v)), 'G':np.ones(len(v)), 'oracle':v.G-v.E}.get(rule,v.get(rule))
                perf.append(performance(v,sig,mode,rule))
    save(summaries,prefix+'summary')
    save(perf,prefix+'policy')

if __name__=='__main__':
    tables(*compute())
    print(tab('summary')[['domain','t','E','G','raw','shift','best','net','netLo','netHi','natE','natG']].round(3))
