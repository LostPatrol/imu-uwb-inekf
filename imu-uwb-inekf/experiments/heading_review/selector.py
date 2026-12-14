"""Post hoc cross-check using the existing external-kernel selection rule on GG."""
from recheck import s, E, np, pd
from paired import episodes
from multistart import select
from prune import commits, POLICIES


def main():
    s.lock()
    rows = []
    for key,sensors,_,gt in episodes('main'):
        index = ('main',*key)
        file = s.CACHE/'traces'/('_'.join(map(str,index))+'.npz')
        with np.load(file) as f:
            paths = f['tracks']
        mix = s.combine(paths,'soft')
        online,_ = select(paths,sensors,gt[:,0])
        def score(path):
            return s.metrics(s.align(path,gt)[0],gt)
        def add(code,values,**extra):
            rows.append(dict(zip(s.ID,index),method=code,**values,**extra))
        add('GG0',score(mix))
        add('RangePick',s.metrics(online,gt))
        add('GGbest',max(map(score,paths),key=lambda r:r['joint']))
        for label,params in POLICIES.items():
            pruned,info = commits(paths,mix,label,*params)
            info.pop('method')
            add(label,score(pruned),**info)
    table = pd.DataFrame(rows).merge(s.roster()[s.ID+['dataset']],on=s.ID,validate='many_to_one')
    check = table.merge(pd.read_csv(E/'windows.csv'),on=s.ID+['method'],validate='one_to_one')
    assert len(check)==286
    for k in ['joint','xy','yaw','confirm']:
        np.testing.assert_allclose(check[k+'_x'],check[k+'_y'],atol=1e-7)
    table.to_csv(E/'selector.csv',index=False,float_format='%.11g')


if __name__=='__main__':
    main()
