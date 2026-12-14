"""Independent navlie update and pymlg exponential; adapters for the common discrete model."""
from filters import *
sys.path.insert(0,str(HERE.parent/'drift_scope'))
import independent as nav
from navlie import ProcessModel
SO3=nav.mlg.SO3

def mapping(p,v):
    L=np.eye(15)
    L[3:6,:3]=SO3.wedge(v)
    L[6:9,:3]=SO3.wedge(p)
    return L

class Motion(ProcessModel):
    def evaluate(self,x,u,dt):
        z=x.copy()
        a=x.attitude@(u.accel.ravel()-x.bias_accel.ravel())-9.81*Z
        z.position=x.position.ravel()+x.velocity.ravel()*dt+.5*a*dt**2
        z.velocity=x.velocity.ravel()+a*dt
        z.attitude=x.attitude@SO3.Exp((u.gyro.ravel()-x.bias_gyro.ravel())*dt)
        return z

    def jacobian(self,x,u,dt):
        w=(u.gyro.ravel()-x.bias_gyro.ravel())*dt
        a=x.attitude@(u.accel.ravel()-x.bias_accel.ravel())
        M=np.eye(15)
        M[:3,9:12]=-x.attitude@SO3.left_jacobian(w)*dt
        M[3:6,:3]=-SO3.wedge(a)*dt
        M[6:9,:3]=-SO3.wedge(a)*(.5*dt**2)
        M[3:6,12:]=-x.attitude*dt
        M[6:9,12:]=-x.attitude*(.5*dt**2)
        M[6:9,3:6]=np.eye(3)*dt
        y=self.evaluate(x,u,dt)
        return mapping(y.position,y.velocity)@M@mapping(-x.position,-x.velocity)

    def covariance(self,x,u,dt):
        y=self.evaluate(x,u,dt)
        L=mapping(y.position,y.velocity)
        return L@Q@L.T

class Diff(nav.MeasurementModel):
    def __init__(self,a,b,r,lag):
        self.a,self.b,self.r,self.lag=a,b,r,lag
    def evaluate(self,x):
        y=x.copy()
        y.position=x.position+self.lag*x.velocity
        return np.array([self.b.evaluate(y)-self.a.evaluate(y)])
    def jacobian(self,x):
        y=x.copy()
        y.position=x.position+self.lag*x.velocity
        H=self.b.jacobian(y)-self.a.jacobian(y)
        H[:,3:6]=self.lag*H[:,6:9]
        return H
    def covariance(self,x):
        return np.array([[self.r]])

def check(name,arm):
    d=data(name)
    expected=replay(d,180,arm)[0]
    R,x,P=initial(d,180)
    L=mapping(x[3:6],x[:3])
    X=np.eye(5)
    X[:3,:3]=R
    X[:3,3:5]=x[:6].reshape(2,3).T
    obj=nav.StateWithCovariance(nav.IMUState(X,x[6:9],x[9:],stamp=0.,direction='left'),L@P@L.T)
    filt=nav.ExtendedKalmanFilter(Motion(),reject_outliers=False)
    radios=[nav.RangePoseToAnchor(a,d['l'],d['r']) for a in d['A']]
    out=expected.copy()
    for i,u in enumerate(d['U'],1):
        obj=filt.predict(obj,nav.IMU(u[:3],u[3:],(i-1)*DT),dt=DT)
        for y in d['Y'][d['idx'][i-1]:d['idx'][i]]:
            model=Diff(radios[int(y[1])],radios[int(y[2])],d['r'],y[0]-i*DT)
            m=nav.Measurement(np.array([y[3]]),i*DT,model)
            prior=obj
            obj,info=filt.correct(obj,m,None,output_details=True)
            if arm=='GG':
                # The native EKF omits reset. Use native manifold differential once for GG.
                gain=prior.covariance@model.jacobian(prior.state).T/info['S'].item()
                J=obj.state.plus_jacobian((gain@info['z']).ravel())
                obj.covariance=J@obj.covariance@J.T
        a=obj.state
        out[i]=np.r_[a.attitude.ravel(),a.velocity.ravel(),a.position.ravel(),
                    a.bias_gyro.ravel(),a.bias_accel.ravel()]
    return dict(name=name,arm=arm,max_component=abs(out-expected).max(),**assess(d,out))

if __name__=='__main__':
    rows=[]
    for name in ['C1','T22','M3','B']:
        for arm in ['GG','GN']:
            v=check(name,arm)
            rows.append(v)
            print(v,flush=True)
    save(rows,'navlie')
