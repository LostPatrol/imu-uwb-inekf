"""Replay one translation at a time. Every experiment starts from the original prefix."""
from scene import OUT,np,pd,ARMS,read,norm,gap,run
from stream import track,arguments,initial,P0,Q


def experiment(i):
    tasks = ACTIONS[ACTIONS.record==i]
    if not len(tasks):
        return []
    d,banks,ref = read(i),read(i,'bank'),read(i,'ref')
    args = arguments(d,'R')
    rows = []
    for r in tasks.itertuples():
        k = r.t*100-60
        idx = k//5+np.arange(20)
        u = np.array([r.dx,r.dy])
        # Cross the same physical intervention between arms for the gated test.
        for arm in (ARMS if r.mode=='info_gate' else [r.arm]):
            old = getattr(banks,arm)
            end = k+100
            m = np.searchsorted(d.idx,end,side='right')
            a = (d.imu[:end],d.lever,d.idx[:m],args[3][:m],args[4][:m],d.diff,
                 d.y[:m],args[7][:m],*args[8:11],args[11][:m],args[12])
            x = np.empty((4,1+end//5,26))
            for j in range(4):
                track(*initial(d,j),P0,Q,int(arm=='GG'),*a,None,None,x[j],np.r_[k,u])
            c = k//5
            np.testing.assert_allclose(x[:,:c],old[:,:c],atol=1.e-9,rtol=1.e-10)
            y = old[:,c].copy()
            y[:,12:14] += u
            np.testing.assert_allclose(x[:,c],y,atol=1.e-9,rtol=1.e-10)
            winner = old[:,idx,24].argmin(0)
            z = x[winner,idx]
            p = old[winner,idx]
            h = np.array([norm(gap(np.ascontiguousarray(x[:,j,12:14]),ref.p[j,:2])) for j in idx])
            h0 = np.array([norm(gap(np.ascontiguousarray(old[:,j,12:14]),ref.p[j,:2])) for j in idx])
            valid = ref.valid[idx]
            e = norm(ref.p[idx,:2]-z[:,12:14])
            e0 = norm(ref.p[idx,:2]-p[:,12:14])
            along = (z[:,12:14]-p[:,12:14])@u/(u@u)
            angle = np.rad2deg(np.arccos(np.clip(.5*((p[:,:9]*z[:,:9]).sum(1)-1.),-1.,1.)))
            rows.append(dict(record=i,unit=d.unit,source=d.source,t=r.t,arm=arm,origin=r.arm,
                             mode=r.mode,length=norm(u),n=valid.sum(),before=((h0>.2)&valid).sum(),
                             after=((h>.2)&valid).sum(),fix=((e0>.2)&(e<=.2)&valid).sum(),
                             harm=((e0<=.2)&(e>.2)&valid).sum(),along25=along[5],
                             along50=along[10],along95=along[-1],angle=angle[-1],
                             speed=norm(z[-1,9:12]-p[-1,9:12]),err95=e[-1]))
    return rows


if __name__=='__main__':
    df = pd.read_csv(OUT/'alerts.csv')
    ACTIONS = df[df['mode'].isin(['shared','info_gate'])]
    work = run(experiment,workers=4)
    pd.DataFrame([row for block in work for row in block]).to_csv(
        OUT/'response.csv',index=False,float_format='%.12g')
