"""Run the frozen continuous candidate, including unsuccessful and partial windows."""
from roster import *
PRIMARY = 'Moment'


def challenge_set(r,more):
    s,x,sd,gt = data(r)
    settings = [(10,1),(6,0)] if more else [(3,0),(6,1),(12,1),(12,2)]
    rows = []
    for length,n in settings:
        sensors = reduced(s,length,n)
        for method in ['GG','EE','GE',PRIMARY]:
            p,b = replay(r,sensors,x,sd,method)
            scores = score(r,p,b,gt,8.+length)
            rows.append(dict(**row(r),length=length,links=n,method=method,**scores))
    return rows


def natural(r):
    s,x,sd,gt = data(r)
    rows = []
    # Previous natural GG outputs already exist. Recompute GG with full covariance on
    # the disjoint transfer units and both INSANE trajectories for consistency checks.
    methods = [PRIMARY]
    if r.group in [HELD,INDOOR] or r.file in VALIDATION:
        methods += ['GG','EE']
    for method in methods:
        path,bank = replay(r,s,x,sd,method)
        result = score(r,path,bank,gt,5.,25.)
        if result['coverage']>0:
            np.testing.assert_allclose(result['joint'],observed(path,gt)['joint'],atol=1.e-10)
        rows.append(dict(**row(r),method=method,**result))
    return rows


if __name__=='__main__':
    lock()
    valid = blocks()
    VALIDATION = set(valid.file)
    assert VALIDATION==set(pd.read_csv(OUT/'new_units.csv').file)
    case = sys.argv[1]
    if case=='stress':
        df = collect(valid,lambda r:challenge_set(r,True),'stress')
    elif case=='repeat':
        df = collect(unseen_units(),lambda r:challenge_set(r,False),'repeat',workers=4)
    elif case=='natural':
        df = collect(pd.concat([legacy(),extra()],ignore_index=True),natural,'natural')
    else:
        raise ValueError(case)
    print(df.groupby(['group','method'])[['joint','xy','yaw','joint95']].mean().round(4))
