"""Repeat the 135 deg case that crossed the initial 1 km instrumentation stop."""
from oracle import original
from inputs import E, TMP, np, pd, load, initial, verify
from kernels import f,group
if __name__=='__main__':
    verify()
    original(('M2','I',0,135))
    d = load('M2')
    X,P,A = initial(d,'I',135,0)
    out,reject = group(d['t'],d['ii'],d['rr'],d['imu'],d['radio'],A,X,P,0,0,f.LEVER)
    ref = np.load(TMP/'check135_M2_I_0.npz')
    data = []
    for name,x,r in [('original',ref['out'],int(ref['reject'])),('fast',out,reject)]:
        pos = np.linalg.norm(x[:,:3]-d['ref_p'],axis=1)
        data.append(dict(source=name,first_10m=d['t'][np.flatnonzero(pos>10)[0]],
                         max_error_m=max(pos),rmse=np.sqrt(np.mean(pos**2)),reject=r,
                         delta=np.max(abs(x-ref['out']))))
    print(data)
    pd.DataFrame(data).to_csv(E/'loss.csv',index=False)
    verify()
