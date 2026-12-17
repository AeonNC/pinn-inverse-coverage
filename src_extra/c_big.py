import sys,json,numpy as np
sys.path.insert(0,'/tmp/work/repo/src')
from multiprocessing import Pool
import problem_c as pc
R=1000
def job(a):
    m,rep=a
    rng=np.random.default_rng(np.random.SeedSequence([777001,m,rep]))
    x,t,y=pc.make_data(m,0.05,rng)
    f=pc.classical_fit(x,t,y)
    return dict(m=m,rep=rep,D=f['k_hat'],se=f['se'],sig=f['sigma_hat'],w=f['wald'],p=f['profile'])
if __name__=='__main__':
    with Pool(2) as p, open('/tmp/work/c_big.jsonl','w') as fh:
        for r in p.imap_unordered(job,[(m,i) for m in (3,6) for i in range(R)],chunksize=10):
            fh.write(json.dumps(r)+'\n'); fh.flush()
