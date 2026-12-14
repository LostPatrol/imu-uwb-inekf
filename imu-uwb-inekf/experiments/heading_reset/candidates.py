"""Screen continuous interventions on the same exploratory recording panel only."""
from recovery_study import *

def test(r):
    s,x,sd,gt = data(r)
    single = matched(s)['Single']
    out = []
    for method in [*TRIAL,'Diag','NoP','Split','GE','Moment','Polar']:
        path,bank = replay(r,single,x,sd,method)
        result = score(r,path,bank,gt,20.)
        result['overall'] = observed(path,gt)['joint']
        out.append(dict(**row(r),method=method,**result))
    return out


if __name__=='__main__':
    lock()
    df = collect(primary_cases(),test,'candidates')
    print(df.groupby('method')[['joint','xy','yaw','xy95','yaw95','joint95','overall']].mean().round(4).to_string())
