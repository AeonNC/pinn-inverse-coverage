import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent
import json, sys, numpy as np
from scipy import stats
RES=str(HERE.parent/'results')+'/'
def jl(n): return [json.loads(l) for l in open(RES+n)]
def wilson(c,n,z=1.96):
    p=c/n; d=1+z*z/n; m=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return max(0,m-h),min(1,m+h)
def cov(lo,hi,t):
    lo,hi=np.asarray(lo),np.asarray(hi); h=((lo<=t)&(t<=hi)); n=len(lo); a,b=wilson(h.sum(),n); return dict(R=n,cov=h.mean(),lo=a,hi=b,w=float(np.median(hi-lo)))
tq=lambda n: stats.t.ppf(0.975,n-1)
TAU=1e-8; DT=0.05; out={}
for c in ('B8','B32'):
    rs=jl(f'bc_{c}.jsonl'); d={}
    cw=np.array([r['cl_profile'] for r in rs]); d['cl_sum']=cov(cw[:,0],cw[:,1],1.5)
    ca=np.array([r['cl_a'] for r in rs]); d['cl_a']=cov(ca[:,0],ca[:,1],0.5)
    for m in ('deep8','pairs8'):
        for par,t in (('s',1.5),('a',0.5)):
            e=np.array([r[m][par] for r in rs]); d[f'{m}_{par}']=cov(e[:,1],e[:,2],t)
    out[c]=d
for c,m in (('C3',3),('C6',6)):
    rs=jl(f'bc_{c}.jsonl'); q=tq(m*m); d={}
    w=np.array([r['cl_wald'] for r in rs]); d['cl_wald']=cov(w[:,0],w[:,1],DT)
    p=np.array([r['cl_profile'] for r in rs]); d['cl_profile']=cov(p[:,0],p[:,1],DT)
    for k in ('deep8','pairs8'):
        e=np.array([r[k] for r in rs]); d[k]=cov(e[:,1],e[:,2],DT)
    kc=np.array([r['cont']['k'] for r in rs])
    for key,sk in (('cont_cond','se_cond'),('cont_marg',f'se_marg_{TAU:g}')):
        se=np.array([r['cont'][sk] for r in rs]); d[key]=cov(kc-q*se,kc+q*se,DT)
    out[c]=d
json.dump(out,open(HERE/'ext_summary.json','w'),indent=1)
for c,d in out.items():
    print(c)
    for k,v in d.items(): print(f"  {k:12s} R={v['R']} cov={v['cov']:.3f} [{v['lo']:.3f},{v['hi']:.3f}] w={v['w']:.4g}")
