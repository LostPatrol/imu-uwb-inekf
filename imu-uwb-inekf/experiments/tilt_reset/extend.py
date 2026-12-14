"""All remaining consecutive windows, separate from the original clocks."""
from evaluate import *
from align import position_alignment

def times(name):
    v = tab('inventory').query('name==@name and offset==0').iloc[0]
    return [round(20.6*i,1) for i in range(3,int((v.timeLeft-20.)/20.6)+1)]

def new_inputs(name):
    arr = raw(name)
    result,details = [],[]
    for t in times(name):
        d = frame(name,arr,t)
        end = d['start']
        assert min(a[-1,0] for a in arr[:3])>=end+20
        for method,length in [('Fresh',.6),('History',None)]:
            base = d['base'].copy()
            base[:2] = vec2angles(vqf_direction(*cropped(arr,end,length)[:2],end))
            result.append(pack(name,t,end,method,base))
        w,stat = position_alignment(cropped(arr,end,3.),end,d['base'])
        details.append(dict(**meta(name),offset=t,**stat))
        result.append(pack(name,t,end,'Full3',w))
    return result,details

def wide_case(job):
    name,t,row = job
    d = frame(name,raw(name),t)
    ref = reference(d)
    rows = []
    for k in range(N):
        R,x,P = initial(row,k)
        P[:3,:3] += (.32**2-.08**2)*np.diag([1.,1.,0.])
        out = dict(**meta(name),offset=t,method='Wide',k=k)
        for g,suffix in enumerate(['EE','GG']):
            state,diag,_ = f.run(R,x,P,d['U'],d['Y'],d['idx'],d['A'],d['l'],d['r'],
                                 g,g,False,True,25,0,0)
            out.update({k+suffix:v for k,v in score(ref,state,diag).items()})
        rows.append(out)
    return rows

def process(target,jobs):
    stamp = time.monotonic()
    rows = target(jobs[0])
    with ThreadPoolExecutor(5) as pool:
        for i,r in enumerate(pool.map(target,jobs[1:]),1):
            rows.extend(r)
            if i%12==0 or i==len(jobs)-1:
                print(i+1,len(jobs),round(time.monotonic()-stamp,1))
    return rows

if __name__=='__main__':
    mode = sys.argv[1]
    sys.path.insert(0,str(ROOT/'agent/codex/tilt_reset/vendor'))
    if mode=='starts':
        a,b = zip(*prev.each(new_inputs,RECS))
        save([r for q in a for r in q],'more_inputs')
        save([r for q in b for r in q],'more_fits')
        (E/'more.sha256').write_text(digest('more_inputs')+'  more_inputs.csv\n',encoding='utf8')
    elif mode in ['main','wide']:
        assert (E/'more.sha256').read_text().split()[0]==digest('more_inputs')
        z = tab('more_inputs')
        if mode=='main':
            items = [(n,t,v.to_dict('records')) for (n,t),v in z.groupby(['name','offset'])]
            def trial(item):
                a = case((*item,'audit'))[0]
                out = case((*item,'main'))[1]
                return [(a,out)]
            r = process(trial,items)
            save([q for a,_ in r for q in a],'more_audit')
            save([q for _,out in r for q in out],'more')
        else:
            w = pd.concat([inputs(),z]).query('domain=="Myhal" and offset>0 and method=="Fresh"')
            save(process(wide_case,[(r['name'],r['offset'],r) for r in w.to_dict('records')]),'wide')
    else:
        raise ValueError(mode)
