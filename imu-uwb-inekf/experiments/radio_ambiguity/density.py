"""Nested heading grids. All other initial priors and gains stay unchanged."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from audit import np,pd,estimate,load,files,OUT,truth,TIMES,ARMS


def compare(job):
    d = load(job)
    out = []
    for arm,k in zip(ARMS,(16,8)):
        paths,snaps = estimate(d,arm,k)
        ids = TIMES*100-60
        valid,p,att = truth(d,d.t[ids])
        psi = att.as_euler('ZYX')[:,0]
        for count in (4,8,16):
            if count>k:
                continue
            seq = paths[::k//count,ids]
            xy = np.linalg.norm(seq[:,:,:2]-p[None,:,:2],axis=2)
            yaw = abs(np.degrees(np.angle(np.exp(1j*(seq[:,:,3]-psi)))))
            good = (xy<=.20)&(yaw<=15)
            win = seq[:,:,4].argmin(axis=0)
            for j,t in enumerate(TIMES):
                out.append(dict(name=d.name,site=d.site,source=d.source,unit=d.unit,arm=arm,
                                t=t,valid=int(valid[j]),count=count,winner=360*win[j]/count,
                                miss=xy[:,j].min(),err=xy[win[j],j],any_ok=good[:,j].any(),
                                ok=good[win[j],j]))
    return out


def summarize(df):
    index = ['source','unit','name','arm','t']
    base = df[df['count']==4][index+['err','miss']].rename(columns={'err':'err4','miss':'miss4'})
    frame = df[df.valid==1].merge(base,on=index,validate='many_to_one')
    assert (frame.miss<=frame.miss4+1.e-10).all()
    frame['failure'] = frame.err>.2
    frame['absent'] = frame.miss>.2
    frame['remain'] = frame.absent&(frame.err4>.2)
    frame['rescued'] = (frame.err4>.2)&~frame.failure
    frame['lost'] = (frame.err4<=.2)&frame.failure
    frame['covered'] = (frame.miss4>.2)&~frame.absent
    fields = ['failure','absent','remain','rescued','lost','covered','ok','any_ok']
    g = ['source','arm','count']
    sums = frame.groupby(g)[fields].sum()
    weighted = frame.groupby(g+['unit'])[fields].mean().groupby(g).mean().add_suffix('_rate')
    final = sums.join(weighted)
    final.to_csv(OUT/'density_summary.csv',float_format='%.9g')
    print(final[['failure','absent','rescued','lost','covered','ok_rate']].round(3).to_string())


if __name__=='__main__':
    t0 = perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,batch in enumerate(pool.map(compare,files())):
            rows.extend(batch)
            if i%15==0 or i==131:
                print(i+1,batch[0]['name'],round(perf_counter()-t0,1),flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'density.csv',index=False,float_format='%.12g')
    summarize(df)
