"""Offline-only truth, paired effects and decision audit. Each row covers one second."""
from stream import ARMS,OUT,np,pd,read,samples,run,gap,norm,njit
from trial import LIMIT,MODES
from decide import choose

@njit(cache=True,nogil=True)
def gaps(p,x):
    y = np.empty_like(x)
    for i in range(len(p)):
        y[i] = gap(p[i],x[i])
    return y


def residuals(z,p,R,yaw,v):
    e = norm(z[...,12:14]-p[...,:2])
    yawdiff = np.arctan2(z[...,3],z[...,0])-yaw
    phi = np.rad2deg(np.arccos(np.clip(np.cos(yawdiff),-1.,1.)))
    trace = (z[...,:9]*R.reshape(*e.shape,9)).sum(-1)
    rot = np.rad2deg(np.arccos(np.clip(.5*(trace-1.),-1.,1.)))
    return dict(err=e,err2=e*e,fail=(e>.2).astype(float),big=(e>.5).astype(float),
                J=((e<=.2)&(phi<=15.)).astype(float),yaw=phi,att=rot,speed=norm(z[...,9:12]-v))


def measure(i):
    d,banks,ref,tr,pl = (read(i,n) for n in ('input','bank','ref','trial','policy'))
    vars(tr).update(vars(read(i,'refresh')))
    times = samples(d)
    start = times*20-12
    idx = start[:,None]+np.arange(20)
    ok = ref.valid[idx]
    xy = ref.p[idx,:2]
    vel = np.full_like(ref.p,np.nan)
    vel[2:-2] = (ref.p[4:]-ref.p[:-4])/.2
    vel[2:-2][~(ref.valid[4:]&ref.valid[:-4])] = np.nan
    truth = ref.p[idx],ref.R[idx],ref.yaw[idx],vel[idx]
    rows = []
    for arm,opposite in zip(ARMS,ARMS[::-1]):
        b = getattr(banks,arm)
        old = np.stack([choose(b,c) for c in start])
        hull = np.ascontiguousarray(b[:,idx,12:14].transpose(1,2,0,3))
        def offset(x):
            return gaps(hull.reshape(-1,4,2),np.ascontiguousarray(x.reshape(-1,2))).reshape(xy.shape)
        h = norm(offset(xy))
        base = dict(record=i,source=d.source,unit=d.unit,name=d.name,arm=arm,t=times,
                    n=ok.sum(1),now=ok[:,0].astype(int),amp=tr.info[:,0],fit=tr.info[:,1],
                    packets=tr.info[:,2],h=h[:,0],hh=(h[:,0]>.2).astype(int),
                    hmax=h.max(1),hbad=((h>.2)&ok).sum(1),hlarge=((h>.5)&ok).sum(1),
                    hmetre=((h>1.)&ok).sum(1))
        oldscore = (b[:,start,24]-b[:,start-10,24]).min(0)
        def gains(a,bank):
            z = getattr(tr,a+'_finite')
            return (bank[:,start,24]-bank[:,start-10,24]).min(0)-z[:,10,24]
        other = gains(opposite,getattr(banks,opposite))
        for mode in ('bank',*MODES,'retain','cross','refresh'):
            meta = base.copy()
            log = getattr(pl,arm+'_log')
            if mode=='bank' or mode=='retain':
                z = old if mode=='bank' else getattr(pl,arm)
                active = log[:,2].astype(bool) if mode=='retain' else np.zeros(len(z),bool)
                meta.update(score=np.nan,active=active.astype(int),switch=log[:,0],back=log[:,1])
            else:
                out = getattr(tr,arm+'_'+('finite' if mode=='cross' else mode))
                score = other if mode=='cross' else oldscore-out[:,10,24]
                z = np.where(np.isfinite(score)[:,None,None],out[:,10:30],old)
                active = score>LIMIT
                seed = out[:,0]
                c = start-10
                seeded = residuals(seed,ref.p[c],ref.R[c],ref.yaw[c],vel[c])
                meta.update(score=score,active=active.astype(int),seed_ok=ref.valid[c].astype(int),
                            seed_err=seeded['err'],seed_att=seeded['att'],seed_speed=seeded['speed'])
            res = residuals(z,*truth)
            for key,val in res.items():
                counts = (ok&np.isfinite(val)).sum(1)
                meta[key] = np.where(ok&np.isfinite(val),val,0.).sum(1)
                meta['first_'+key] = val[:,0]
                if key=='speed':
                    meta['nv'] = counts
            delta = offset(z[...,12:14])
            after = norm(offset(xy-delta))
            gain = 2.*np.sum((xy[:,:,None,:]-hull)*delta[:,:,None,:],-1).min(-1)-norm(delta)**2
            meta.update(mode=mode,shift=norm(delta)[:,0],all_gain=gain[:,0],
                        reduce=((gain>1.e-10)&ok).sum(1),after=((after>.2)&ok).sum(1),
                        fix=((h>.2)&(res['err']<=.2)&ok).sum(1),
                        harm=((h<=.2)&(res['err']>.2)&ok).sum(1),
                        winfix=((norm(old[...,12:14]-xy)>.2)&(res['err']<=.2)&ok).sum(1),
                        winharm=((norm(old[...,12:14]-xy)<=.2)&(res['err']>.2)&ok).sum(1))
            rows.append(pd.DataFrame(meta))
    return pd.concat(rows,ignore_index=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    df = pd.concat(run(measure),ignore_index=True)
    df.to_csv(OUT/'decisions.csv.gz',float_format='%.12g',index=False,
              compression=dict(method='gzip',mtime=0))
