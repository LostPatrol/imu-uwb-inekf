"""Pre-specified score from policy.py applied to exploratory scales and disk alternatives."""
from policy import np,pd,OUT,ARMS,norm,critical,unit_direction,translate,train

def extras(meta,data,arm):
    j = ARMS.index(arm)
    h = data[arm+'_h'][:,0]
    rel = data[arm+'_rel'][:,0]
    valid = data['valid'][:,0]
    accept = data[arm+'_gate']>np.log(1200.)
    v = data['delete'][:,j,0]
    need = critical(v,h,rel)
    d,u = unit_direction(v)
    info = np.load(OUT/'sensitivity.npy')
    scales = {'count':info[:,10]}
    for l,key in enumerate(['info','loose']):
        W = info[:,4*l:4*l+4].reshape(-1,2,2)
        scales[key] = np.sqrt(np.maximum(1.e-20,np.einsum('ni,nij,nj->n',u,W,u)))
    for key,s in scales.items():
        factor,table = train(meta,valid,need/s)
        act = translate(v,s*factor)
        yield key,act,table
        if key=='info':
            yield 'info_gate',act*accept[:,None],None
    # Same actuation times. Changing only the action size must not be conflated with detection.
    yield 'predict_whole',v*((d>0.2)&accept)[:,None],None
    tests = pd.read_csv(OUT/'disks.csv')
    for label,t in tests[tests.arm==arm].groupby('variant'):
        xy = np.zeros_like(v)
        xy[t.row] = t[['sx','sy']].to_numpy()
        yield 'disk_'+label,xy,None
        if label=='shared':
            yield 'disk_gate',xy*accept[:,None],None
            small = np.zeros_like(v)
            small[t.row] = t[['x','y']].to_numpy()
            yield 'disk_near',small,None
