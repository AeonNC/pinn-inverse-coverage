import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent
"""Independent PyTorch re-implementation of the Problem A deep-ensemble and pairs-bootstrap checks.
Same data (results/H_point_fits.jsonl: sigma=0.05, 8 sensors), same architecture family (2x20 tanh), hard BCs,
w_p=1, 100 collocation points, Adam(2000)+L-BFGS(2000), k0~U[0.1,1.5]. Different code, different RNG, library autodiff/optimiser."""
import json, sys, time, math, numpy as np, torch
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
BETA,L,KT=0.01,0.7,0.7
u_true=lambda x: np.sin(6*x)**3
def uxx(x): s,c=np.sin(6*x),np.cos(6*x); return 108*s*(2*c**2-s**2)
forcing=lambda x: BETA*uxx(x)+KT*np.tanh(u_true(x))
UL,UR=u_true(-L),u_true(L)
xc=np.linspace(-L,L,102)[1:-1]; fc=forcing(xc)
class Net(torch.nn.Module):
    def __init__(s,rng):
        super().__init__(); H=20
        s.l1=torch.nn.Linear(1,H); s.l2=torch.nn.Linear(H,H); s.l3=torch.nn.Linear(H,1)
        for l in (s.l1,s.l2,s.l3): torch.nn.init.xavier_normal_(l.weight,generator=rng); torch.nn.init.zeros_(l.bias)
        s.k=torch.nn.Parameter(torch.tensor(float(rng.initial_seed()%1000)/1000*0+0.0))
    def u(s,x):
        N=s.l3(torch.tanh(s.l2(torch.tanh(s.l1(x[:,None]))))).squeeze(-1)
        g=UL+(UR-UL)*(x+L)/(2*L)
        return g+(L**2-x**2)*N
def fit(xo,yo,w,seed):
    rng=torch.Generator().manual_seed(seed)
    net=Net(rng); 
    with torch.no_grad(): net.k.fill_(0.1+1.4*torch.rand(1,generator=rng).item())
    xo_t,yo_t,w_t=map(torch.tensor,(xo,yo,w)); xc_t=torch.tensor(xc,requires_grad=True); fc_t=torch.tensor(fc)
    def loss():
        u=net.u(xc_t); ux=torch.autograd.grad(u.sum(),xc_t,create_graph=True)[0]
        uxx_=torch.autograd.grad(ux.sum(),xc_t,create_graph=True)[0]
        r=BETA*uxx_+net.k*torch.tanh(u)-fc_t
        e=net.u(xo_t)-yo_t
        return (r**2).mean()+(w_t*e**2).sum()/w_t.sum()*1.0 if False else (r**2).mean()+(w_t*e**2).mean()
    opt=torch.optim.Adam(net.parameters(),lr=5e-3); sched=torch.optim.lr_scheduler.ExponentialLR(opt,(5e-4/5e-3)**(1/2000))
    for _ in range(2000):
        opt.zero_grad(); l=loss(); l.backward(); opt.step(); sched.step()
    lb=torch.optim.LBFGS(net.parameters(),lr=1,max_iter=2000,tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
    def clo():
        lb.zero_grad(); l=loss(); l.backward(); return l
    lb.step(clo)
    return net.k.item(), loss().item()
def ens(v):
    v=np.array(v); m,s=v.mean(),v.std(ddof=1); return m-1.96*s,m+1.96*s
if __name__=="__main__":
    R0,R1=int(sys.argv[1]),int(sys.argv[2]); out=open(HERE/f'pt_A_{R0}_{R1}.jsonl','a')
    recs=[json.loads(l) for l in open(HERE.parent/'results'/'H_point_fits.jsonl')]
    for rec in recs[R0:R1]:
        xo,yo=np.array(rec['xo']),np.array(rec['yo']); t=time.time()
        brng=np.random.default_rng(1000+rec['rep'])
        deep=[fit(xo,yo,np.ones(8),50000+rec['rep']*100+j)[0] for j in range(8)]
        pairs=[]
        for j in range(8 if rec['rep']<15 else 0):
            w=np.bincount(brng.integers(0,8,8),minlength=8).astype(float)
            pairs.append(fit(xo,yo,w,70000+rec['rep']*100+j)[0])
        out.write(json.dumps(dict(rep=rec['rep'],deep=deep,pairs=pairs,sec=time.time()-t))+"\n"); out.flush()
