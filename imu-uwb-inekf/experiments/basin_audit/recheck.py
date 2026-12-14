"""Cross-check retained records and a fresh bilateral replay after all diagnostics."""
from filters import *
from smoother import seed,solve,spin
from tables import tab

my.verify()
a=pd.concat([tab('online_dev'),tab('online_hold')],ignore_index=True)
assert len(a)==18*2*15*5 and not a.duplicated(['name','angle','arm','guard']).any()
for name in ['T22','T12','C1','B']:
    d=data(name)
    for arm in ARMS:
        if arm in ['GP','GX']:
            continue
        for guard in [0,1]:
            m=a[(a.name==name)&(a.arm==arm)&(a.guard==guard)&(a.angle=='180')].iloc[0]
            state,g,P=replay(d,180,arm,bool(guard))
            for key,value in assess(d,state).items():
                np.testing.assert_allclose(m[key],value,rtol=1.e-8,atol=1.e-8)
            assert m.rejected==g[:,4].sum() and m.radio==g[:,2].sum()
    R,X=seed(d,20.)
    _,_,info=solve(d,spin(R,0.),X)
    key='profile_extra' if name.startswith('T') else 'profile'
    f=tab(key)
    v=f[(f.name==name)&(f.sec==20.)&(f.tag=='circle')&(f.seed==0.)].iloc[0]
    np.testing.assert_allclose(info['cost'],v.cost1,atol=1.e-6,rtol=0)
    print(name,'OK',flush=True)
assert len(tab('matched_profile'))==18 and len(tab('shift_predictions'))==96
assert tab('shift_score').hit.sum()==22
assert len(tab('nuisance'))==18
print('Replays, profile objective, keys and totals agree.')
