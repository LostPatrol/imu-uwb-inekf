"""Retrospective evaluation only. Use the two matched first-order implementations unchanged."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'group_moments'))
from trial import OLD, EXTRA, data, one, pd, time, ThreadPoolExecutor
OUT=HERE/'evidence'
def record(n):
    d=data(n)
    rows=[one(n,d,a,arm) for a in list(range(-165,180,30))+[-170,170,180,None] for arm in ['EE','L']]
    print(n,round(time.monotonic()-tick,1),flush=True)
    return rows

if __name__=='__main__':
    tick=time.monotonic()
    with ThreadPoolExecutor(5) as pool:
        df=pd.DataFrame(sum(pool.map(record,OLD+EXTRA),[]))
    df.drop(columns='seconds').to_csv(OUT/'grid_extra.csv',index=False,float_format='%.12g')
