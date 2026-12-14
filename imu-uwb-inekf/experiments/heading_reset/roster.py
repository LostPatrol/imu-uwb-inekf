"""Allocate unchanged, non-overlapping recording units for the extra stress check."""
from recovery_study import *

def blocks():
    d = legacy()
    old = pd.read_csv(PREVIOUS/'challenge.csv')
    repeat = pd.read_csv(PREVIOUS/'replication.csv')
    used = set(old.unit)|set(repeat.unit)
    keep = d[~d.unit.isin(used)&d.group.isin(['UTIL','TWR','Myhal'])]
    final = keep.sort_values(['start','file']).groupby('unit').tail(1)
    assert len(final)==93 and not set(final.unit).intersection(used)
    return final


def reduced(s,length,links):
    t,u,z,a,l = s
    index = z[:,1]
    if z.shape[1]==4:
        index = np.minimum(z[:,1],z[:,2])*len(a)+np.maximum(z[:,1],z[:,2])
    past = index[(z[:,0]>=1.2)&(z[:,0]<8.)]
    order = np.argsort(-np.bincount(past.astype(int)),kind='stable')
    end = 8+length
    region = (z[:,0]>=8.)&(z[:,0]<end)
    keep = (~region|np.isin(index,order[:links]))&(z[:,0]<end+10)
    selected = t<end+10.
    return t[selected],u[selected],z[keep].copy(),a,l


if __name__=='__main__':
    df = blocks()
    df[['file','dataset','unit','restart','group','start']].sort_values('file').to_csv(OUT/'new_units.csv',index=False)
    print(df.groupby('dataset').size())
