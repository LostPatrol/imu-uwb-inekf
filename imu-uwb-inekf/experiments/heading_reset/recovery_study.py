"""Paired truth-blind recovery replays and post hoc mixture calibration."""
from transport import *
from opportunity import resolve
from challenge import matched
from replication import unseen_units


def moments(r,path,bank):
    """Within-branch plus between-branch spread around the actual published estimate."""
    if r.restart:
        p = resolve(bank,r.spread)[1]['mass']
        w = np.vstack([p,softmax(-bank[1:,:,19],axis=0)*(1.-p)])
    else:
        w = softmax(-bank[:,:,19],axis=0)
    z = np.zeros((*bank.shape[:2],3,3))
    ii,jj = [2,0,0,1,0,1],[2,0,1,1,2,2]
    z[:,:,ii,jj] = bank[:,:,20:26]
    z[:,:,jj,ii] = bank[:,:,20:26]
    delta = np.empty((*w.shape,3))
    delta[:,:,:2] = bank[:,:,1:3]-path[:,1:3]
    delta[:,:,2] = frozen.wrap(frozen.heading(bank)-frozen.heading(path))
    mix = ((z+delta[:,:,:,None]*delta[:,:,None,:])*w[:,:,None,None]).sum(0)
    return mix,w


def score(r,path,bank,gt,onset,span=10.,probes=False):
    truth = gt[(gt[:,0]>=onset)&(gt[:,0]<onset+span)]
    assert len(truth)==int(span*20)
    ix = np.searchsorted(path[:,0],truth[:,0]+1.e-10,side='right')-1
    assert np.all(ix>=0)
    y = path[ix]
    valid = np.isfinite(truth).all(1)
    dxy = y[:,1:3]-truth[:,1:3]
    dist = np.linalg.norm(dxy,axis=1)
    yaw = frozen.wrap(frozen.heading(y)-truth[:,3])
    posok = dist<=.2
    angok = abs(np.degrees(yaw))<=15.
    joint = posok&angok
    res = dict(coverage=valid.mean(),joint=joint.mean(),xy_ok=posok.mean(),yaw_ok=angok.mean(),
               xy=np.sqrt(np.mean(dist[valid]**2)) if valid.any() else np.nan,
               yaw=np.degrees(np.sqrt(np.mean(yaw[valid]**2))) if valid.any() else np.nan,
               sustained=np.any(np.convolve(joint.astype(int),np.ones(41),'valid')>=41))
    if not valid.any():
        return res
    S,w = moments(r,path,bank)
    cov = S[ix[valid]]
    err = np.column_stack([dxy,yaw])[valid]
    pos = cov[:,:2,:2]
    # Gaussian reference ellipses only. The projected mixture need not be Gaussian.
    np.linalg.cholesky(cov)
    def quadratic(x,M):
        return (np.linalg.solve(M,x[:,:,None])[:,:,0]*x).sum(1)
    xy2 = quadratic(err[:,:2],pos)
    a2 = err[:,2]**2/cov[:,2,2]
    all2 = quadratic(err,cov)
    sigma = np.sqrt(np.trace(pos,axis1=1,axis2=2))
    sd = np.degrees(np.sqrt(cov[:,2,2]))
    res.update(xy95=np.mean(xy2<=5.991465),yaw95=np.mean(a2<=3.841459),joint95=np.mean(all2<=7.814728),
               xy_sd=sigma.mean(),yaw_sd=sd.mean(),median_nse=np.median(all2)/3,
               xy_nse=xy2.mean()/2,yaw_nse=a2.mean(),nse=all2.mean()/3,
               logscore=.5*(all2+np.linalg.slogdet(cov)[1]+3*np.log(2*np.pi)).mean())
    if probes:
        first = (path[:,0]>=onset)&(path[:,0]<onset+1.)
        weighted = (bank[:,:,26:31]*w[:,:,None]).sum(0)
        for k,key in enumerate(['rhoP','rhoV','angle','step','used']):
            res[key] = weighted[first,k].max()
        cross = cov[:,:2,2]
        res['cross'] = np.sqrt(quadratic(cross,pos)/cov[:,2,2]).mean()
    return res


def primary_cases():
    names = pd.read_csv(PREVIOUS/'challenge.csv').file.unique()
    df = legacy()
    selected = df[df.file.isin(names)]
    assert len(selected)==34
    return selected


def row(r):
    return dict(file=r.file,dataset=r.dataset,unit=r.unit,group=r.group,name=r.name,restart=r.restart)


def development(r):
    sensors,x,sd,gt = data(r)
    single = matched(sensors)['Single']
    results = []
    for name in MODES:
        # Only GG and EE are run everywhere in this diagnostic panel.
        first = 0. if name in ['GG','EE'] else 20.
        path,bank = replay(r,single,x,sd,name,first,True)
        results.append(dict(**row(r),method=name,**score(r,path,bank,gt,20.,probes=True)))
    return results


def collect(df,fn,stem,workers=7):
    rows = run(df,fn,workers=workers)
    records = pd.DataFrame([r for block in rows for r in block])
    records = records.sort_values(['file','method'],kind='stable')
    records.to_csv(OUT/(stem+'.csv'),index=False,float_format='%.12g')
    return records


if __name__=='__main__':
    lock()
    results = collect(primary_cases(),development,'mechanism')
    print(results.groupby('method')[['joint','xy','yaw','xy_ok','yaw_ok','xy95','yaw95','joint95','median_nse']].mean().round(4).to_string())
