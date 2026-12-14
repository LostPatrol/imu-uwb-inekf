"""Identify why the physical comparison recovers differently on matched link removal."""
from challenge import matched
from interventions import *
from opportunity import EARLY, DURING, AFTER, HYBRID, MEAN_ONLY, RESET_ONLY, RECOVER

CASES.update({'Before':(EARLY,1),'During':(DURING,1),'After':(AFTER,1),'Hybrid':(HYBRID,1)})
CASES.update({'MeanOnly':(MEAN_ONLY,1),'ResetOnly':(RESET_ONLY,1),'Recover':(RECOVER,1)})


def trial(r):
    s,x,sd,gt = data(r)
    cue,spread = (r.cue,r.spread) if r.restart else (None,None)
    s = matched(s)['Single']
    rows = []
    for method in ['Base','ESKF','Before','During','After','Hybrid','MeanOnly','ResetOnly','Recover']:
        path,_ = estimate(s,x,sd,cue,spread,*CASES[method])
        out = align(path,gt)[0]
        dist = np.linalg.norm(out[:,1:3]-gt[:,1:3],axis=1)
        yaw = abs(np.degrees(frozen.wrap(frozen.heading(out)-gt[:,3])))
        row = dict(dataset=r.dataset,unit=r.unit,file=r.file,method=method)
        for name,a,b in [('early',5,8),('loss',8,20),('return',20,30),('all',5,30)]:
            ix = (gt[:,0]>=a)&(gt[:,0]<b)
            assert ix.sum()==(b-a)*20
            row[name] = np.mean((dist[ix]<=.2)&(yaw[ix]<=15.))
            row[name+'_xy'] = np.mean(dist[ix]<=.2)
            row[name+'_yaw'] = np.mean(yaw[ix]<=15.)
            row[name+'_rmse'] = np.sqrt(np.nanmean(dist[ix]**2))
        rows.append(row)
    return rows


if __name__=='__main__':
    lock()
    df = legacy()
    ids = pd.read_csv(OUT/'challenge.csv').file.unique()
    selected = df[df.file.isin(ids)]
    assert len(selected)==34
    out = pd.DataFrame([v for group in run(selected,trial) for v in group]).sort_values(['file','method'])
    out.to_csv(OUT/'phase.csv',index=False,float_format='%.11g')
    print(out.groupby('method')[['early','loss','return','all','return_xy','return_yaw','all_rmse']].mean().round(4).to_string())
