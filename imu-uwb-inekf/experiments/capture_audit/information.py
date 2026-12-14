"""Simple-versus-simple yaw distinguishability under the paper's Gaussian sensor model."""
from inputs import praser,DATA,np,pd,E,verify,matrices,rz
from scipy.special import ndtr
from scipy.spatial.transform import Rotation, Slerp
from kernels import f

def contrast(path):
    df = pd.read_csv(path,nrows=8500)
    pose = praser.extract_gt(df)
    radio = praser.extract_tdoa(df)
    acc = praser.extract_acc(df)
    origin = min(acc[0,0],radio[0,0],pose[0,0])
    gt = pose[:,0]-origin
    radio = np.concatenate(praser.extract_tdoa_meas(radio[:,0]-origin,radio[:,1:]))
    radio = radio[np.argsort(radio[:,0])]
    radio = radio[np.unique(radio[:,0],return_index=True)[1]]
    anchors = np.load(DATA/'survey-results'/('anchor_'+path.stem.split('-')[0]+'.npz'))['an_pos']
    times = np.unique(np.r_[acc[:,0]-origin,radio[:,0]])
    # k-1 measurement is released at k.
    ticks = times[np.searchsorted(times,radio[:,0],side='right').clip(max=len(times)-1)]
    usable = ticks<=5.
    radio,ticks = radio[usable],ticks[usable]
    t = radio[:,0]
    t0 = gt[gt>0][0]
    p0 = pose[gt>0][0,1:4]
    R = Rotation.from_quat(pose[:,4:])
    p = np.column_stack([np.interp(t,gt,x) for x in pose[:,1:4].T])
    assert np.all(np.diff(gt)>0)
    q = p+Slerp(gt,R)(t.clip(gt[0],gt[-1])).apply(f.LEVER)
    A,B = anchors[radio[:,1].astype(int)],anchors[radio[:,2].astype(int)]
    def h(x):
        return np.linalg.norm(x-B,axis=1)-np.linalg.norm(x-A,axis=1)
    H = h(q)
    obs = radio[:,3]
    out = []
    for pivot,c in [('IMU',p0),('tag',p0+R[0].apply(f.LEVER))]:
        q_alt = c+(q-c)@rz(180).T
        delta = H-h(q_alt)
        for end in [.1,.5,1.,2.,5.]:
            idx = ticks<=end
            D = np.linalg.norm(delta[idx])/np.sqrt(.13)
            llr = np.sum(delta[idx]*(obs[idx]-H[idx]+.5*delta[idx]))/.13
            out.append(dict(name=path.stem,pivot=pivot,time=end,n=sum(idx),gt_start=t0,
                            before_gt=sum(idx&(t<gt[0])),max_p=np.linalg.norm(p[idx]-p0,axis=1).max(),
                            max_xy_lever=np.linalg.norm((q-p)[idx,:2],axis=1).max(),
                            rms_res=np.sqrt(np.mean((obs[idx]-H[idx])**2)),
                            D=D,oracle_correct=ndtr(D/2),log_lr_true=llr))
    return out

if __name__=='__main__':
    verify()
    rows = [x for p in sorted((DATA/'csv-data').glob('const*/*tdoa2*.csv')) for x in contrast(p)]
    df = pd.DataFrame(rows)
    df.to_csv(E/'information.csv',index=False,float_format='%.12g')
    print(df[(df.time==.5)&df.name.str.startswith('const4-trial7')].round(5).to_string(index=False))
    print(df.groupby(['time','pivot']).oracle_correct.describe())
