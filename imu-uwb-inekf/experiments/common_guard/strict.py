"""Additional geometric test. Build endpoint sets using sensor streams only."""
from scene import np,pd,ARMS,read,samples,OUT,RHO,norm,run,gap
from motion import packet,fit
from conditional import offsets,deleted
from proposals import proposals,bridge
from disks import action

LABELS = ('shared','zero','split','motion','union')


def propose(i):
    d,bank = read(i),read(i,'bank')
    sep = proposals(i)['delete']
    cond = MOTION[INDEX==i]
    alerts = []
    for l,t in enumerate(samples(d)):
        k = 100*t-60
        need = norm(sep[l,:,:3])>RHO
        if not (need.any() or np.any(norm(cond[l])>RHO)):
            continue
        if need.any():
            data,edge = packet(d,k)
            estimates = []
            for drop in [-1,*np.unique(edge)]:
                out = fit(d,tuple(x[edge!=drop] for x in data))
                assert out is not None
                estimates.append(out[0][:3])
            cloud = np.ascontiguousarray(np.stack(estimates).transpose(1,0,2))
        for j,arm in enumerate(ARMS):
            old = getattr(bank,arm)[:,k//5]
            C = np.ascontiguousarray(old[:,12:14])
            groups = {}
            for model in np.flatnonzero(need[j]):
                groups[LABELS[model]] = cloud[model],sep[l,j,model]
            if norm(cond[l,j])>RHO:
                winner = old[old[:,24].argmin()]
                tracks = offsets(d.imu,d.lever,k,winner[None,:].copy())
                P = deleted(d,k,100,tracks[:,0],C)
                groups['motion'] = P,cond[l,j]
                if need[j,0]:
                    union = np.vstack([cloud[0],P])
                    v = bridge(C,union)
                    if norm(v)>RHO:
                        groups['union'] = union,v
            for mode,(P,v) in groups.items():
                assert norm(bridge(C,P)-v)<1.e-6
                radius,margin,commands = action(C,P,norm(v))
                alerts.append((l,arm,mode,P-C[0],norm(v),radius,margin,commands))
    return alerts


if __name__=='__main__':
    INDEX = pd.read_csv(OUT/'windows.csv').record.to_numpy()
    with np.load(OUT/'conditional.npz') as f:
        MOTION = f['v'][:,:,0,1,:].copy()
    trials = run(propose)
    rows = []
    # Only offline audit reads relative reference errors.
    with np.load(OUT/'errors.npz') as raw:
        errors = {arm:raw[arm+'_rel'][:,0,0] for arm in ARMS}
    for i,case in enumerate(trials):
        for l,arm,mode,P,D,r,b,acts in case:
            j = np.flatnonzero(INDEX==i)[l]
            truth = errors[arm][j]
            val = norm(gap(P,truth))
            rows.append(dict(row=j,record=i,t=l+5,arm=arm,variant=mode,width=D,radius=r,
                             budget=b,required=val,x=acts[0,0],y=acts[0,1],sx=acts[1,0],sy=acts[1,1]))
    pd.DataFrame(rows).to_csv(OUT/'disks.csv',index=False,float_format='%.14g')
