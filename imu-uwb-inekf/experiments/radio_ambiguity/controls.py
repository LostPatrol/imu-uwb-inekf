"""Cross the state update with branch scoring, compare Huber/Cauchy, test an extra rig."""
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from records import Path,json,yaml,HERE,NS,Rotation,prepare,ROOT
from audit import np,pd,estimate,OUT,load,files,truth,ARMS

AAU = ROOT/'aau-meshed-uwb'
RIG = yaml.safe_load((AAU/'uwb_constellation.yaml').read_text(encoding='utf8'))
CAL = json.loads((HERE/'calibration/aau.json').read_text())
TAG = 100
IDS = np.array(sorted(RIG['abs_anchor_positions']))


def raw_bag(index):
    from rosbags.highlevel import AnyReader
    source = AAU/f'recordings/spiral_8m/real_ranges/seq{index}.bag'
    imu,radio,pose = [],[],[]
    itopic = '/d01/mavros/imu/data_raw'
    ptopic = RIG['pose_topic']
    topics = {itopic,ptopic,RIG['tag_topics'][TAG],*RIG['anchor_topics'].values()}
    with AnyReader([source]) as reader:
        conns = [c for c in reader.connections if c.topic in topics]
        for c,_,raw in reader.messages(connections=conns):
            m = reader.deserialize(raw,c.msgtype)
            t = m.header.stamp.sec+m.header.stamp.nanosec*1.e-9
            if c.topic==itopic:
                a,w = m.linear_acceleration,m.angular_velocity
                imu.append([t,a.x,a.y,a.z,w.x,w.y,w.z])
            elif c.topic==ptopic:
                p,q = m.pose.position,m.pose.orientation
                pose.append([t,p.x,p.y,p.z,q.x,q.y,q.z,q.w])
            elif TAG in (m.UWB_ID1,m.UWB_ID2):
                anchor = m.UWB_ID2 if m.UWB_ID1==TAG else m.UWB_ID1
                if anchor in IDS and 0.<m.range_raw<20.:
                    radio.append([t,np.searchsorted(IDS,anchor),m.range_raw,int(m.UWB_ID2==TAG)])
    def unique(a):
        x = np.array(a)
        return x[np.unique(x[:,0],return_index=True)[1]]
    imu,radio,pose = unique(imu),np.array(sorted(radio)),unique(pose)
    t = max(imu[0,0],radio[0,0])
    for x in (imu,radio,pose):
        x[:,0] -= t
    return imu,radio,pose


def aau(index,force=False):
    cache = HERE.parent/f'heading_gravity/results/aau_raw/seq{index}.npz'
    if cache.exists() and not force:
        with np.load(cache) as f:
            imu,z,pose = (f[key] for key in ('imu','radio','pose'))
    else:
        imu,z,pose = raw_bag(index)
    t = imu[:,0]-CAL['lag']
    mount = Rotation.from_rotvec(CAL['rotation'])
    acc = np.c_[t,mount.apply(imu[:,1:4])-CAL['ba']]
    gyro = np.c_[t,mount.apply(imu[:,4:])-CAL['bg']]
    bias = np.array(CAL['radio'])[z[:,3].astype(int),z[:,1].astype(int)]
    raw = NS(source='AAU',site='spiral8',acc=acc,gyro=gyro,q=pose,
             r=np.c_[z[:,0],z[:,1],z[:,1],z[:,2]-bias],
             anc=np.array([RIG['abs_anchor_positions'][int(i)] for i in IDS]),
             diff=False,lever=np.array(RIG['rel_tag_positions'][TAG]),sigma=.15)
    d = prepare(Path(f'AAU_{index}'),raw=raw,seconds=60)
    d.unit = d.name
    return d


def cases(job):
    extra = isinstance(job,int)
    d = aau(job) if extra else load(job)
    scores = []
    for arm in (ARMS if extra else ['GG']):
        for mode,label in enumerate(('base','decay','Huber','Cauchy')):
            alt = np.empty((4,len(d.t)))
            paths,_ = estimate(d,arm,decay=mode,alternate=alt)
            for method,score in [(label,paths[:,:,4])]+([('score' if mode==0 else 'gain',alt)] if mode<2 else []):
                winner = score.argmin(axis=0)
                scores.append((arm,method,paths[winner,np.arange(len(winner))]))
    valid,p,rot = truth(d,d.t)
    psi = rot.as_euler('ZYX')[:,0]
    data = []
    for arm,method,path in scores:
        for start,end in ([(5,30),(30,60)] if extra else [(5,30)]):
            idx = np.arange(100*start-60,100*end-60,5)
            idx = idx[valid[idx]]
            assert len(idx)>0
            error = np.linalg.norm(path[idx,:2]-p[idx,:2],axis=1)
            yaw = abs(np.rad2deg(np.angle(np.exp(1j*(path[idx,3]-psi[idx])))))
            data.append(dict(name=d.name,site=d.site,unit=d.unit,source=d.source,arm=arm,method=method,
                             start=start,n=len(idx),xy=np.sqrt(np.mean(error**2)),yaw=np.sqrt(np.mean(yaw**2)),
                             J=np.mean((error<=.2)&(yaw<=15)),tail=np.quantile(error,.95)))
    return data


def summarize(df):
    group = ['source','arm','start','method']
    u = df.groupby(group+['unit'])[['xy','yaw','J','tail']].mean()
    score = u.groupby(group).mean()
    score.to_csv(OUT/'controls_summary.csv',float_format='%.10g')
    for metric in ['xy','J']:
        print(score[metric].unstack('method').round(4).to_string())
    rng = np.random.default_rng(12152026)
    paired = []
    for metric in ['xy','J']:
        panel = u[metric].unstack('method')
        for key,d in panel.groupby(['source','arm','start']):
            draw = rng.integers(len(d),size=(10000,len(d)))
            for method in ['base','Huber','Cauchy','gain','score']:
                delta = (d.decay-d[method]).to_numpy()
                lo,hi = np.quantile(delta[draw].mean(1),[.025,.975])
                paired.append(dict(zip(['source','arm','start'],key),metric=metric,ref=method,
                                   delta=delta.mean(),wins=np.sum(delta<0 if metric=='xy' else delta>0),
                                   n=len(d),low=lo,high=hi))
    pd.DataFrame(paired).to_csv(OUT/'controls_paired.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    start = perf_counter()
    jobs = [*range(2,13),*files()]
    rows = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,part in enumerate(pool.map(cases,jobs)):
            rows.extend(part)
            if i==10 or i%15==0 or i+1==len(jobs):
                print(i+1,part[0]['name'],round(perf_counter()-start,1),flush=True)
            if i==10:
                pd.DataFrame(rows).to_csv(OUT/'transfer.csv',index=False,float_format='%.12g')
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'controls.csv',index=False,float_format='%.12g')
    summarize(df)
