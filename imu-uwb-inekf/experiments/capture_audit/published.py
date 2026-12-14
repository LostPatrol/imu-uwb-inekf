"""Direct author-class check of all 180° primary cases and one log singularity."""
from concurrent.futures import ProcessPoolExecutor
from oracle import original
from inputs import verify,TMP,E,load,logs,yaw,np,pd,initial
from kernels import eskf

if __name__=='__main__':
    verify()
    with ProcessPoolExecutor(3) as p:
        list(p.map(original,[('M2','E',0),('M3','E',0),('M2','E',0,112.5)]))
    rows = []
    for key,method,angle in [(k,m,180) for k in ['M1','M2','M3'] for m in 'EI']+[('M2','E',112.5)]:
        d = load(key)
        prefix = 'oracle' if angle==180 else f'check{angle}'
        a = np.load(TMP/f'{prefix}_{key}_{method}_0.npz')
        x = a['out']
        R = x[:,3:].reshape(-1,3,3)
        err = logs(R)-d['ref_phi']
        y = np.angle(np.exp(1j*(yaw(R)-d['ref_yaw'])))
        rmse = lambda e: np.sqrt(np.sum(e**2)/len(e))
        result = dict(key=key,method=method,offset=angle,yaw_rad=rmse(y),log_z=rmse(err[:,2]),
                      log_all=rmse(err),reject=int(a['reject']),max_rv=np.max(np.linalg.norm(logs(R),axis=1)))
        if method=='E':
            X,P,A = initial(d,'E',angle,0)
            out,r = eskf(d['t'],d['ii'],d['rr'],d['imu'],d['radio'],A,X,P)
            result.update(max_abs_diff=np.max(abs(out-x)),reject_diff=r-int(a['reject']))
        rows.append(result)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(E/'published.csv',index=False,float_format='%.12g')
    verify()
