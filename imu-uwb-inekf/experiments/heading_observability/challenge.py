"""Paired loss-of-direction intervention on real trajectories, identical counts per 250 ms."""
from interventions import *
METHODS = ['Base','Speed','Unconditional']

def matched(s):
    t,u,z,a,l = s
    stamp = z[:,0]
    if z.shape[1]==4:
        ids = np.minimum(z[:,1],z[:,2])*len(a)+np.maximum(z[:,1],z[:,2])
    else:
        ids = z[:,1]
    link = np.bincount(ids[(stamp>=1.2)&(stamp<8)].astype(int)).argmax()
    block = (stamp>=8.)&(stamp<20.)
    single = block&(ids==link)
    allray = np.zeros(len(z),dtype=bool)
    rng = np.random.default_rng(20261214)
    for j in range(32,80):
        b = (stamp>=j/4)&(stamp<(j+1)/4)
        select = rng.choice(np.flatnonzero(b),int((single&b).sum()),replace=False)
        allray[select] = True
        assert (allray&b).sum()==(single&b).sum()
    return {k:(t,u,z[~block|mask].copy(),a,l) for k,mask in [('Mixed',allray),('Single',single)]}


def trial(r):
    s,x,sd,gt = data(r)
    cue,spread = (r.cue,r.spread) if r.restart else (None,None)
    result = []
    for policy,sensors in matched(s).items():
        z = sensors[2]
        count = ((z[:,0]>=8.)&(z[:,0]<20.)).sum()
        for method in METHODS:
            path,_ = estimate(sensors,x,sd,cue,spread,*CASES[method])
            score = observed(path,gt)
            pos = align(path,gt)[0]
            idx = (gt[:,0]>=8.)&(gt[:,0]<20.)&np.isfinite(gt).all(1)
            assert idx.any()
            dist = np.linalg.norm(pos[idx,1:3]-gt[idx,1:3],axis=1)
            angle = abs(np.degrees(frozen.wrap(frozen.heading(pos[idx])-gt[idx,3])))
            sel = path[(path[:,0]>=8.)&(path[:,0]<20.)]
            result.append(dict(group=r.group,dataset=r.dataset,unit=r.unit,file=r.file,policy=policy,
                              method=method,packets=count,pos=sel[:,21].mean(),head=sel[:,22].mean(),
                              outage=np.sqrt(np.mean(dist**2)),ok=((dist<=.2)&(angle<=15)).sum()/240.,
                              xy=score['xy'],joint=score['joint']))
    return result


if __name__=='__main__':
    lock()
    stem = 'challenge'
    if 'controls' in __import__('sys').argv:
        METHODS = ['ESKF','Physical','Guard']
        stem += '_controls'
    if 'recover' in __import__('sys').argv:
        METHODS = ['Recover']
        stem += '_online'
    df = legacy().sort_values(['file','start']).groupby(['dataset','unit']).tail(1)
    df = df.sort_values('file').groupby('dataset').tail(4)
    results = run(df,trial,workers=4)
    out = pd.DataFrame([d for row in results for d in row]).sort_values(['file','policy','method'])
    out.to_csv(OUT/(stem+'.csv'),index=False,float_format='%.11g')
    print(out.groupby(['policy','method'])[['pos','head','outage','ok','xy','joint']].median().round(4))
