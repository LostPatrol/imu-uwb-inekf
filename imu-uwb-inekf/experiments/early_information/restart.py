"""Post hoc restarts. Run 'predict' before 'eval'. No changes to the main tables."""
from cases import *
import predict as model
from hashlib import sha256

TEST = [name for name in RECS if meta(name)['domain']!='Dev']

def stream(name,offset=41.2):
    raw = raw_sensors(name)
    t = max(q[0,0] for q in raw[:3])+offset
    return tuple(q[q[:,0]>=t] for q in raw[:3])+raw[3:]

def forecast(name,offset=41.2):
    raw = stream(name,offset)
    d = data(name,25,raw)
    b = model.bank(d)
    p,gyro = model.profile(d)
    return model.summary(b,p,gyro),b,p

def evaluate(name,offset=41.2):
    import score
    d = data(name,1000,stream(name,offset))
    ref,gap = score.truth(d)
    targets = dict(**meta(name),gap=gap,init=ref['yaw'][0],yaw05=ref['yaw'][25],start=d['start'],
                   move05=np.linalg.norm(ref['pos'][25,:2]-ref['pos'][0,:2]))
    rows = []
    for k in range(N):
        row = dict(**meta(name),k=k)
        for g,suffix in enumerate('EG'):
            out = score.outcomes(d,k,g,ref,N)
            row.update({key+suffix:val for key,val in out.items()})
        rows.append(row)
    return targets,rows

def manifest():
    return '\n'.join(sha256((E/('restart_'+k+'.csv')).read_bytes().replace(b'\r\n',b'\n')).hexdigest()+'  restart_'+k+'.csv'
                     for k in ['predictions','branches','profile'])+'\n'

if __name__=='__main__':
    if sys.argv[1]=='predict':
        a,b,p = zip(*each(forecast,TEST))
        save(a,'restart_predictions')
        save(pd.concat(b),'restart_branches')
        save(pd.concat(p),'restart_profile')
        (E/'restart.sha256').write_text(manifest(),encoding='utf8')
    elif sys.argv[1]=='eval':
        assert (E/'restart.sha256').read_text()==manifest()
        r,o = zip(*each(evaluate,TEST))
        br = pd.read_csv(E/'restart_branches.csv')
        z = pd.DataFrame([x for q in o for x in q])
        for k in 'EG':
            assert np.max(abs(c.wrap(br['yaw'+k]-z['a05'+k])))<1e-8
        save(z,'restart_outcomes')
        save(r,'restart_references')
    else:
        raise ValueError(sys.argv[1])
