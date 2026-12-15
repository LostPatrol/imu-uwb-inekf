"""Offline evaluation only. Save relative errors and proposed translations, no absolute poses."""
from scene import OUT,np,pd,ARMS,read,norm,samples,run
from proposals import proposals
from evaluate import gaps


def collect(i):
    d,banks,tr,ref = [read(i,key) for key in ('input','bank','trial','ref')]
    data = proposals(i)
    t = samples(d)
    idx = t[:,None]*20-12+np.arange(20)
    R = ref.p[idx,:2]
    rows = pd.DataFrame(dict(record=i,name=d.name,source=d.source,unit=d.unit,t=t,
                             bg=norm(data['diag'][:,:3]),ba=norm(data['diag'][:,3:6]),
                             zero_loss=data['diag'][:,6],base_loss=data['diag'][:,7],
                             shared_loss=data['diag'][:,8],split_loss=data['diag'][:,9],
                             line_loss=data['diag'][:,10],packets=data['diag'][:,11],
                             fit=data['time'][:,0],total=data['time'][:,1],
                             tested=data['time'][:,2],edges=data['time'][:,3],ok=data['time'][:,4]))
    arr = dict(full=data['full'],delete=data['delete'],valid=ref.valid[idx])
    masks = []
    for arm in ARMS:
        b = getattr(banks,arm)
        prior = b[:,idx].transpose(1,2,0,3)
        w = prior[:,:,:,24].argmin(2)
        winner = prior[np.arange(len(t))[:,None],np.arange(20),w]
        yaw = np.arctan2(winner[:,:,3],winner[:,:,0])
        yes = np.cos(yaw-ref.yaw[idx])>=np.cos(np.deg2rad(15.))
        hull = np.ascontiguousarray(prior[:,:,:,12:14])
        h = norm(gaps(hull.reshape(-1,4,2),R.reshape(-1,2))).reshape(len(t),20)
        path = getattr(tr,arm+'_finite')
        c = idx[:,0]
        gate = (b[:,c,24]-b[:,c-10,24]).min(0)-path[:,10,24]
        orig = gaps(np.ascontiguousarray(hull[:,0]),np.ascontiguousarray(path[:,10,12:14]))
        # Keep per-epoch radial error of the winner and all four signed horizontal errors.
        arr[arm+'_rel'] = R[:,:,None,:]-hull
        arr[arm+'_w'] = w.astype('int8')
        arr[arm+'_yaw'] = yes
        arr[arm+'_h'] = h
        arr[arm+'_gate'] = gate
        arr[arm+'_orig'] = orig
    return rows,arr


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    rows,arrays = zip(*run(collect))
    pd.concat(rows).to_csv(OUT/'windows.csv',index=False,float_format='%.11g')
    np.savez_compressed(OUT/'errors.npz',**{k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]})
