import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent
import json,numpy as np
exec(open(HERE/'an_ext.py').read().split("TAU=1e-8")[0])
def run(n_use):
    out={}
    for c in ('B8','B32'):
        rs=jl(f'bc_{c}.jsonl')[:n_use] if n_use else jl(f'bc_{c}.jsonl'); d={}
        cw=np.array([r['cl_profile'] for r in rs]); d['Classical profile, a + b']=cov(cw[:,0],cw[:,1],1.5)
        cwa=np.array([r['cl_wald'] for r in rs]); d['Classical Wald, a + b']=cov(cwa[:,0],cwa[:,1],1.5)
        ca=np.array([r['cl_a'] for r in rs]); d['Classical profile, a']=cov(ca[:,0],ca[:,1],0.5)
        for m,nm in (('deep8','Deep ensemble'),('pairs8','Pairs bootstrap')):
            for par,t,lab in (('s',1.5,'a + b'),('a',0.5,'a')):
                e=np.array([r[m][par] for r in rs]); d[f'{nm}, {lab}']=cov(e[:,1],e[:,2],t)
        out[c]=d
    return out
json.dump(dict(first50=run(50),full=run(None)),open(HERE/'ext2.json','w'),indent=1)
