import sys, json, time, warnings, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'common')]   # problem module + shared net/ad/laplace
 warnings.filterwarnings("ignore")
import net, laplace as lp, problem_mn as pdm
t,y,n,sd=pdm.load(); Y0=float(y[0]); yn=y/Y0
rng=np.random.default_rng(np.random.SeedSequence([20261219,1]))
Z=1.96; out={}
mk=lambda **kw: pdm.InverseProblem(t,yn,**kw)
def ens(v): v=np.asarray(v); m,s=v.mean(),v.std(ddof=1); return [float(m),float(m-Z*s),float(m+Z*s)]
T=time.time()
prob=mk(); p_hat,_=net.train(prob,rng=np.random.default_rng(rng.integers(1<<31)),adam_steps=2000,lbfgs_iter=2000)
out['point']=dict(lam=float(p_hat[-1]),c=float(p_hat[-2]),sec=time.time()-T); print('point',out['point'],flush=True)
r,e=prob.parts(p_hat); out['point']['data_rms_rel']=float(np.sqrt(np.mean(e**2))); out['point']['phys_rms']=float(np.sqrt(np.mean(r**2)))
T=time.time(); ks=[]
for i in range(8):
    p,_=net.train(prob,rng=np.random.default_rng(rng.integers(1<<31)),adam_steps=2000,lbfgs_iter=2000); ks.append(float(p[-1]))
out['deep8']=dict(interval=ens(ks),members=ks,sec=time.time()-T); print('deep8',out['deep8']['interval'],flush=True)
T=time.time(); ks=[]
bs=np.random.default_rng(np.random.SeedSequence([20261219,2]))
for i in range(8):
    w=np.bincount(bs.integers(0,len(t),len(t)),minlength=len(t))
    p,_=net.train(mk(obs_weights=w),rng=np.random.default_rng(rng.integers(1<<31)),adam_steps=2000,lbfgs_iter=2000); ks.append(float(p[-1]))
out['pairs8']=dict(interval=ens(ks),members=ks,sec=time.time()-T); print('pairs8',out['pairs8']['interval'],flush=True)
# Laplace at w_p=1 and after continuation to w_p=100
def laplace_at(wp,p0):
    pr=mk(w_p=wp); f=net.loss_grad_fn(pr)
    p100=net.lbfgs(f,p0,2000)[0] if wp!=1.0 else p0
    r,e=pr.parts(p100); Hs=lp.hessian(lambda q:f(q)[1],p100)
    d=lp.laplace_se(Hs,-1,len(t),float(np.sum(e**2)),pr.w_d)
    return dict(lam=float(p100[-1]),data_rms_rel=float(np.sqrt(np.mean(e**2))),phys_rms=float(np.sqrt(np.mean(r**2))),**{k:(float(v) if not isinstance(v,int) else v) for k,v in d.items()})
T=time.time(); out['lap_wp1']=laplace_at(1.0,p_hat); out['lap_wp1']['sec']=time.time()-T; print('lap1',out['lap_wp1'],flush=True)
T=time.time(); out['lap_cont']=laplace_at(100.0,p_hat); out['lap_cont']['sec']=time.time()-T; print('lapC',out['lap_cont'],flush=True)
json.dump(out,open(HERE/'mn_pinn.json','w'),indent=1)
print('done',flush=True)
