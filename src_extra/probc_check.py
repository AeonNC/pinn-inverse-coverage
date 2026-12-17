import numpy as np
from scipy.optimize import minimize_scalar
from scipy import stats
rng=np.random.default_rng(12345)
D0=0.05; sig=0.05
def model_cn(D,xs,ts,N=120,T=1.0,M=50):
    h=1.0/M; dt=T/N
    out=np.empty(len(xs))
    for i,(x,t) in enumerate(zip(xs,ts)):
        n=int(round(t/dt))
        v=0.0
        for m,a in ((1,1.0),(3,0.5)):
            lam=(2/h**2)*(1-np.cos(m*np.pi*h))
            g=(1-D*lam*dt/2)/(1+D*lam*dt/2)
            v+=a*np.sin(m*np.pi*x)*g**n
        out[i]=v
    return out
def exact(D,xs,ts):
    return np.sin(np.pi*xs)*np.exp(-np.pi**2*D*ts)+0.5*np.sin(3*np.pi*xs)*np.exp(-9*np.pi**2*D*ts)
def layout(nx,nt,kind):
    if kind=='A': xs=np.arange(1,nx+1)/(nx+1); tt=np.arange(1,nt+1)/(nt+1)
    elif kind=='B': xs=np.arange(1,nx+1)/(nx+1); tt=np.arange(1,nt+1)/nt
    X,Tm=np.meshgrid(xs,tt); return X.ravel(),np.round(Tm.ravel()*120)/120
def run(nx,nt,kind,R=4000,levels=(0.90,0.95)):
    xs,ts=layout(nx,nt,kind); n=len(xs)
    f=lambda D: model_cn(D,xs,ts)
    y0=exact(D0,xs,ts)
    disc=np.max(np.abs(f(D0)-y0))
    cov={l:0 for l in levels}; sh=[]
    for r in range(R):
        y=y0+rng.normal(0,sig,n)
        res=minimize_scalar(lambda D:np.sum((y-f(D))**2),bounds=(0.005,0.5),method='bounded',options={'xatol':1e-10})
        Dh=res.x; S=res.fun; s2=S/(n-1)
        e=1e-6; J=(f(Dh+e)-f(Dh-e))/(2*e)
        se=np.sqrt(s2/np.sum(J**2))
        for l in levels:
            q=stats.t.ppf(0.5+l/2,n-1)
            cov[l]+= (abs(Dh-D0)<=q*se)
        sh.append(s2)
    return n,disc,{l:cov[l]/R for l in levels},np.mean(sh)/sig**2,1/np.sqrt(np.sum(( (f(D0+1e-6)-f(D0-1e-6))/2e-6)**2))*sig
for kind in 'AB':
  for nx,nt in ((3,3),(6,6)):
    print(kind,nx,nt,run(nx,nt,kind),flush=True)
