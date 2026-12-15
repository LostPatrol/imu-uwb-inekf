"""Read natural starts using published recordings and frozen project calibrations."""
from pathlib import Path
import sys
from zipfile import ZipFile
import json
import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE/'evidence'
sys.path.insert(0,str(HERE.parent/'motion_transfer'))
from inputs import np, pd, Rotation, NS, truth, prepare, names, ROOT

LSY = json.loads((HERE/'calibration/lsy.json').read_text())
MY = pd.read_csv(HERE.parent/'drift_scope/evidence/myhal_calibration.csv').set_index('name')


def lsy(rig,index):
    date = '02022022' if rig=='manual' else '12122022'
    c = LSY[rig]
    assert index not in c['train']
    with ZipFile(ROOT/'lsy-vicon'/f'UTIAS_vicon_{date}.zip') as archive:
        cfg = yaml.safe_load(archive.read('configs/robot_config.yaml'))['uwb']
        imu,r,gt = [pd.read_csv(archive.open(f'trial{index}/{name}.csv'))
                    for name in ['imu_data','range_data','ground_truth']]
    stamp = 'field.header.stamp'
    def time(frame):
        return (frame[stamp].to_numpy()-r[stamp].iloc[0])*1.e-9
    u = np.c_[time(imu)-c['imu_minus_pose_s'],
              imu[[f'field.{k}.{i}' for k in ('linear_acceleration','angular_velocity') for i in 'xyz']]]
    u = u[np.unique(u[:,0],return_index=True)[1]]
    body = Rotation.from_matrix(c['body_from_imu'])
    acc = np.c_[u[:,0],body.apply(u[:,1:4])-c['accel_bias']]
    gyro = np.c_[u[:,0],body.apply(u[:,4:])-c['gyro_bias']]
    ids = r['field.anchors0'].map({k:i for i,k in enumerate(cfg['anchor_list'])}).to_numpy()
    obs = np.c_[time(r)+c['pose_minus_radio_s'],ids,ids,r['field.data0']-np.array(c['range_bias'])[ids]]
    anc = np.array([cfg[k]['pos'] for k in cfg['anchor_list']],float)
    q = np.c_[time(gt),gt[[f'field.pose.{k}.{i}' for k,s in [('position','xyz'),('orientation','xyzw')] for i in s]]]
    return NS(source='UTIAS',site=rig,r=obs,acc=acc,gyro=gyro,q=q,anc=anc,diff=False,
              lever=np.array(cfg['mobile_node']['pos'],float),sigma=.15)


def myhal(session,device):
    i,j = session.split('-')
    loc = ROOT/'myhal/uwb_csv_dataset'/f'myhal_data_{i}'
    d = loc/(('five_trackers_data' if i=='1' else 'trial')+j)
    anc = np.loadtxt(loc/f'myhal_survey_results_{i}.txt',delimiter=',',usecols=(1,2,3))
    u = pd.read_csv(d/f'{device}_raw_imu_data.csv').iloc[:,[0,15,16,17,11,12,13]].to_numpy(float)
    r = pd.read_csv(d/f'{device}_raw_tdoa_data.csv')
    ids = [r[x].str.extract(r'anchor_(\d+)',expand=False).astype(int) for x in ('anchor_i','anchor_j')]
    obs = np.c_[r.rosbag_timestamp,*ids,r.data.str.strip('(), ').astype(float)]
    q = pd.read_csv(d/f'vicon_{device}_tracker_{device}_tracker.csv').iloc[:,[0,7,8,9,10,11,12,13]].to_numpy(float)
    q = q[np.isfinite(q).all(1)&(np.linalg.norm(q[:,4:],axis=1)>.95)]
    u,obs,q = [x[np.unique(x[:,0],return_index=True)[1]] for x in (u,obs,q)]
    cal = MY.loc[device]
    def vector(prefix,n=3):
        return np.array([cal[f'{prefix}{k}'] for k in range(n)])
    q[:,0] -= cal.lag
    q[:,4:] = (Rotation.from_quat(q[:,4:])*Rotation.from_quat(vector('q',4))).as_quat()
    return NS(source='Myhal',site=session,r=obs,acc=np.c_[u[:,0],u[:,1:4]-vector('ba')],
              gyro=np.c_[u[:,0],u[:,4:]-vector('bg')],q=q,anc=anc,diff=True,
              lever=np.array([0.,.03,0.]),sigma=np.sqrt(.025))


def files():
    for rig,indices in (('manual',range(3,17)),('auto',range(2,5))):
        for i in indices:
            yield Path(f'UTIAS_{rig}_{i}'),(rig,i)
    for session in ('1-2','1-3','2-1','2-2','2-3'):
        for device in ('Antman','Batman','Catman','Dogman','Emuman'):
            if session[0]=='1' or device not in ('Antman','Catman'):
                yield Path(f'Myhal_{session}_{device}'),(session,device)
    for f in names():
        if not f.name.startswith('transition'):
            yield f,()


def load(job):
    f,args = job
    raw = (lsy(*args) if f.name.startswith('UTIAS_') else myhal(*args)) if args else None
    d = prepare(f,raw=raw)
    r = d.r[(d.r[:,0]>d.t[0])&(d.r[:,0]<=d.t[-1])]
    _,d.link = np.unique(r[:,1:3],axis=0,return_inverse=True)
    assert np.allclose(d.y,r[:,3])
    d.unit = d.site if d.source=='Myhal' else d.name
    return d


if __name__=='__main__':
    for f in list(files())[:36]:
        d = load(f)
        print(d.name,len(d.idx),d.link.max()+1,round(np.linalg.norm(d.tag),1),
              round(truth(d,d.t)[0].mean(),3),flush=True)
