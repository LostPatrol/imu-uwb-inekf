"""Independent navlie IMUState (left increments), unmodified predict/correct."""
from panel import *
import importlib.util
NAV='79c46466d09a69adfb4f879eb8f6ac531a059ec9'
ML='8e6dc5ea61327ddfc2c8c1d16f276ae829f22db8'
p = TOOLS/f'pymlg-{ML}/pymlg'
# Bind the library's published NumPy backend without compiling its C++ wrappers.
spec = importlib.util.spec_from_file_location('pymlg',p/'numpy/__init__.py',submodule_search_locations=[str(p/'numpy'),str(p)])
mlg = importlib.util.module_from_spec(spec)
sys.modules['pymlg'] = mlg
spec.loader.exec_module(mlg)
sys.path.insert(0,str(TOOLS/f'navlie-{NAV}'))
from navlie import Measurement,MeasurementModel,ExtendedKalmanFilter,StateWithCovariance
from navlie.lib.models import RangePoseToAnchor
from navlie.lib.imu import IMU,IMUState,IMUKinematics

class Difference(MeasurementModel):
    def __init__(self,a,b):
        self.a,self.b = a,b

    def evaluate(self,x):
        return np.array([self.b.evaluate(x)-self.a.evaluate(x)])

    def jacobian(self,x):
        return self.b.jacobian(x)-self.a.jacobian(x)

    def covariance(self,x):
        return np.array([[SD2]])

def evaluate(d,frame,mode):
    X,P,A = setup(d,frame,'physical')
    # Diagonal process standard deviations per input sample (SI).
    noise = np.diag(np.repeat([.1,2.,1.e-6,1.e-4],3)**2)
    filt = ExtendedKalmanFilter(IMUKinematics(noise,gravity=[0.,0.,-9.81]),reject_outliers=True)
    init = IMUState(X,np.zeros(3),np.zeros(3),stamp=0.,direction='left')
    obj = StateWithCovariance(init,P)
    models = [RangePoseToAnchor(a,ARM,SD2) for a in A]
    def sample(i):
        v = d['imu'][i]
        return IMU(np.radians(v[4:]),v[1:4]*9.81,v[0])
    prev = sample(0)
    reject = 0
    for t,i,j in zip(d['t'],d['ii'],d['rr']):
        if t>.5:
            break
        obj = filt.predict(obj,prev,dt=t-obj.state.stamp)
        if i>=0:
            prev = sample(i)
        if j>=0:
            _,a,b,y = d['radio'][j]
            obs = Measurement(np.array([y]),t,Difference(models[int(a)],models[int(b)]))
            obj,info = filt.correct(obj,obs,None,output_details=True)
            reject += int(info['is_outlier'])
            if j==1:
                pair,keep = yaw(obj.state.attitude),reject==0
    if obj.state.stamp<.5:
        obj = filt.predict(obj,prev,dt=.5-obj.state.stamp)
    return pair,keep,[yaw(obj.state.attitude)],[obj.state.position.ravel()],reject

def worker(rec):
    return [score(d,meta,'navlie',evaluate) for meta,d in windows(*rec) if d is not None]

if __name__=='__main__':
    if 'test' in sys.argv:
        meta,d = next(windows(*RECORDS[0]))
        start = time.monotonic()
        print(score(d,meta,'navlie',evaluate),time.monotonic()-start)
    else:
        execute(worker,'navlie',6)
