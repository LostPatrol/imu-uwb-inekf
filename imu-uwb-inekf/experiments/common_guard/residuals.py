"""Offline radio and inertial discrepancy audit, separate from inference and calibration."""
from scene import read,np,pd,OUT,norm,run,samples,G,preintegrate
from motion import packet,fit,STD


def summarize(i):
    d,ref = read(i),read(i,'ref')
    rows = []
    tag = ref.p+ref.R@d.lever
    for t in samples(d):
        k = 100*t-60
        c = k//5
        if not ref.valid[c-40:c+3].all():
            rows.append(dict(record=i,t=t))
            continue
        data,links = packet(d,k)
        tau,z,J,a,b,y = data
        j = np.rint(tau*100).astype(int)+k
        m = j//5
        w = (j%5)*.2
        truth = tag[m]+w[:,None]*(tag[m+1]-tag[m])
        def measure(q):
            ra = norm(q-a)
            return norm(q-b)-ra if d.diff else ra
        err = y-measure(truth)
        # Velocity is a finite difference for diagnostics, so this is not sensor-only error.
        v = (ref.p[c+2]-ref.p[c-2])/.2
        base = ref.p[c]+tau[:,None]*v+.5*tau[:,None]**2*G
        qb = base+z@ref.R[c].T
        signal = measure(truth)-measure(qb)
        signed = np.array([np.median(err[links==e]) for e in np.unique(links)])
        diagnosis = fit(d,data)[1]
        imu = d.imu[k-200:k].copy()
        imu[:,:3] -= diagnosis[3:6]
        imu[:,3:] -= diagnosis[:3]
        corrected = preintegrate(imu,d.lever)[j-k+200]
        qc = base+corrected@ref.R[c].T
        rows.append(dict(record=i,t=t,radio=np.median(np.abs(err)),tail=np.quantile(np.abs(err),.95),
                         bad=np.mean(np.abs(err)>2.*d.sigma),link_peak=np.abs(signed).max(),
                         link_count=np.sum(np.abs(signed)>d.sigma),
                         inertial=np.median(norm(truth-qb)),inertial_fit=np.median(norm(truth-qc)),
                         range_effect=np.median(np.abs(signal)),sensor_scale=d.sigma))
    return pd.DataFrame(rows)


if __name__=='__main__':
    rs = pd.concat(run(summarize),ignore_index=True)
    rs.to_csv(OUT/'residuals.csv',index=False,float_format='%.10g')
