import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent
import sys,json,time,numpy as np,warnings
sys.path.insert(0,str(HERE.parent/'src')); warnings.filterwarnings("ignore")
from multiprocessing import Pool
import net, problem_b as pb
SEED=20261115
def job(a):
    rng_name,rep=a
    rngr={'orig':[(0.1,1.5),(0.1,1.5)],'wide':[(0.1,3.0),(0.1,3.0)]}[rng_name]
    pb.InverseProblem.phys_ranges=rngr
    ss=np.random.SeedSequence([SEED,21,rep])
    data_rng,init,init2,init3,boot=[np.random.default_rng(s) for s in ss.spawn(5)]
    t,y=pb.make_data(8,0.02,data_rng)
    ab=[]
    for _ in range(8):
        p=net.train(pb.InverseProblem(t,y),rng=init2,adam_steps=1000,lbfgs_iter=1000)[0]
        ab.append((p[-2],p[-1]))
    return dict(range=rng_name,rep=rep,raw=np.array(ab).tolist())
if __name__=='__main__':
    jobs=[(r,i) for i in range(50) for r in ('orig','wide')]
    with Pool(2) as p, open(HERE/'b_range.jsonl','w') as fh:
        for o in p.imap_unordered(job,jobs):
            fh.write(json.dumps(o)+'\n'); fh.flush()
