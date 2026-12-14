"""Post hoc timing and coverage decomposition. Never used to change the candidate."""
from roster import blocks, reduced
from recovery_study import (data, replay, np, frozen, moments, score, row, lock, collect)


def diagnostic(r):
    sensors,x,sd,gt = data(r)
    s = reduced(sensors,10,1)
    grid = gt[(gt[:,0]>=8.)&(gt[:,0]<28.)]
    assert len(grid)==400 and np.isfinite(grid).all()
    preds = {}
    trials = []
    for label,method,when in [('GG','GG',0.),('Moment','Moment',0.),
                              ('GE_return','GE',18.),('Moment_return','Moment',18.)]:
        path,bank = replay(r,s,x,sd,method,when)
        idx = np.searchsorted(path[:,0],grid[:,0]+1.e-10,side='right')-1
        assert np.all(idx>=0)
        sample = path[idx]
        if label=='GG':
            prefix = sample[:200,:21]
        elif when==18.:
            np.testing.assert_allclose(prefix,sample[:200,:21],atol=1.e-9,rtol=0.)
        err = np.column_stack([sample[:,1:3]-grid[:,1:3],frozen.wrap(frozen.heading(sample)-grid[:,3])])
        S = moments(r,path,bank)[0][idx]
        preds[label] = err[200:],S[200:]
        z = s[2][:,0]
        before = np.linalg.norm(err[:200,:2],axis=1)
        after = np.linalg.norm(err[200:,:2],axis=1)
        trials.append(dict(**row(r),method=label,kept=sum((z>=8.)&(z<18.)),
                           packets_after=sum((z>=18.)&(z<28.)),
                           pre_last=before[-1],pre_max=before.max(),post_max=after.max(),
                           **score(r,path,bank,gt,18.)))
    for entry in trials:
        label = entry['method']
        e = preds[label][0]
        for donor in ['GG','Moment']:
            S = preds[donor][1]
            q = (e*np.linalg.solve(S,e[:,:,None])[:,:,0]).sum(1)
            entry['using_'+donor] = np.mean(q<=7.814728)
            if donor==label:
                np.testing.assert_allclose(entry['using_'+donor],entry['joint95'])
    return trials


if __name__=='__main__':
    lock()
    d = collect(blocks(),diagnostic,'cross')
    print(d.groupby('method')[['joint','xy','yaw','joint95','using_GG','using_Moment']].mean().round(5))
    print(d.groupby('method')[['kept','packets_after']].min())
