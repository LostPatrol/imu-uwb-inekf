"""Sequential selection. All inputs are radio/IMU only. Model indices are frozen within a test."""
from stream import ARMS,CACHE,np,arguments,read,samples,follow,run
from trial import LIMIT, MODES


def block(b,z,t):
    a = (100*t-110)//5
    old = b[:,a+10,24]-b[:,a,24]
    valid = np.isfinite(z[10,24])
    score = z[10,24] if valid else np.inf
    return a,old.min(),score


def choose(b,start):
    path = b[:,start:start+20]
    return path[path[:,:,24].argmin(axis=0),np.arange(20)]


def policy(d,b,arm,trials):
    # Keep the old bank live. Cache a continuing candidate only after selection.
    args = arguments(d,'R')
    times = samples(d)
    path = np.empty((len(times),20,26))
    log = np.zeros((len(times),4))
    active = None
    origin = -1
    for j,t in enumerate(times):
        z = getattr(trials,arm+'_finite')[j]
        a,old,new = block(b,z,t)
        hold = np.inf
        if active is not None:
            i = a-origin
            hold = active[i+10,24]-active[i,24]
        switch = new+LIMIT<min(old,hold)
        back = not switch and active is not None and old+LIMIT<hold
        if switch:
            origin = a
            # Only the prefix through the current publication time may enter the next test.
            active = follow(d,args,arm,5*a,len(d.imu),z[0,:9].reshape(3,3),z[0,9:24])
            np.testing.assert_allclose(active[:31],z,atol=1.e-9,rtol=1.e-9)
        elif back:
            active = None
        first = a+10
        if active is None:
            path[j] = choose(b,first)
        else:
            path[j] = active[first-origin:first-origin+20]
        log[j] = switch,back,active is not None,hold-old
    assert np.isfinite(path).all()
    return path,log


def store(i):
    d,banks,tr = read(i),read(i,'bank'),read(i,'trial')
    vals = {}
    for arm in ARMS:
        vals[arm],vals[arm+'_log'] = policy(d,getattr(banks,arm),arm,tr)
    np.savez(CACHE/f'policy_{i}.npz',**vals)
    return d.name


if __name__=='__main__':
    run(store)
