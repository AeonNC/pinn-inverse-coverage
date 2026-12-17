import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'common')]   # problem module + shared net/ad/laplace

from scipy import stats
import problem_d as pd_
t,y,n,sdp=pd_.load()
print("days",len(t),"span yr",t.min().round(4),t.max().round(4))
print("lam_ref %.5f +- %.5f /yr (T1/2 = 3.783 +- 0.012 y)"%(pd_.LAM_REF,pd_.LAM_REF_SD))
f=pd_.classical_fit(t,y)
res=y-f['A']*np.exp(-f['lam']*t)
print("OLS: lam=%.5f A=%.1f se=%.5f  wald=(%.5f,%.5f) profile=(%.5f,%.5f)"%(f['lam'],f['A'],f['se'],*f['wald'],*f['profile']))
print("half-life from fit %.3f y"%(np.log(2)/f['lam']))
print("  sigma_hat(res) = %.1f counts vs mean Poisson sd of daily mean = %.1f  (ratio %.1f)"%(np.sqrt(f['s2']),np.mean(sdp),np.sqrt(f['s2'])/np.mean(sdp)))
r1=np.corrcoef(res[:-1],res[1:])[0,1]; dw=np.sum(np.diff(res)**2)/np.sum(res**2)
print("  residual lag-1 autocorr %.3f  Durbin-Watson %.3f"%(r1,dw))
z=(f['lam']-pd_.LAM_REF)/f['se']; print("  (lam_hat - lam_ref)/se_wald = %.2f ; ref inside Wald: %s, profile: %s"%(z,f['wald'][0]<=pd_.LAM_REF<=f['wald'][1],f['profile'][0]<=pd_.LAM_REF<=f['profile'][1]))
# Poisson-weighted fit (known variance)
fw=pd_.classical_fit(t,y,w=1/sdp**2)
chi2=np.sum((y-fw['A']*np.exp(-fw['lam']*t))**2/sdp**2)/(len(t)-2)
print("Poisson-weighted: lam=%.5f se(from sigma-hat scale)=%.5f ; reduced chi2 vs Poisson = %.1f"%(fw['lam'],fw['se'],chi2))
se_pois=np.sqrt(np.linalg.inv(np.column_stack([np.exp(-fw['lam']*t),-fw['A']*t*np.exp(-fw['lam']*t)]).T@((1/sdp**2)[:,None]*np.column_stack([np.exp(-fw['lam']*t),-fw['A']*t*np.exp(-fw['lam']*t)])))[1,1])
print("  strictly Poisson se(lam) = %.6f -> 95%% = %.5f +- %.5f ; ref inside: %s ; z=%.1f"%(se_pois,fw['lam'],1.96*se_pois,abs(fw['lam']-pd_.LAM_REF)<=1.96*se_pois,(fw['lam']-pd_.LAM_REF)/se_pois))
# moving-block bootstrap of residuals
rng=np.random.default_rng(20261217)
out={}
for L in (1,7,14,30):
    B=1500; ls=[]
    nb=int(np.ceil(len(t)/L)); yh=f['A']*np.exp(-f['lam']*t)
    for b in range(B):
        starts=rng.integers(0,len(t)-L+1,nb); rr=np.concatenate([res[s:s+L] for s in starts])[:len(t)]
        ls.append(pd_.classical_fit(t,yh+rr)['lam'])
    ls=np.array(ls); lo,hi=np.percentile(ls,[2.5,97.5])
    out[L]=(lo,hi); print("block bootstrap L=%2d days: sd=%.5f  95%% pct (%.5f, %.5f) ref inside: %s"%(L,ls.std(ddof=1),lo,hi,lo<=pd_.LAM_REF<=hi))
# background sensitivity: y = A exp(-lam t) + B  (profile over B grid) 
from scipy.optimize import least_squares
def fitB(Bfix):
    return pd_.classical_fit(t,y-Bfix)['lam']
for B in (0,5000,10000,20000):
    print("fixed background B=%6d counts/20min -> lam=%.5f"%(B,fitB(B)))
# time-of-first-half vs second-half
for name,sel in (("first half",t<t.mean()),("second half",t>=t.mean())):
    ff=pd_.classical_fit(t[sel],y[sel]); print(name,"lam=%.4f se=%.4f"%(ff['lam'],ff['se']))
json.dump(dict(lam=f['lam'],se=f['se'],wald=f['wald'],profile=f['profile'],A=f['A'],sigma_hat=float(np.sqrt(f['s2'])),mean_sd_poisson=float(np.mean(sdp)),lag1=float(r1),dw=float(dw),z=float(z),se_pois=float(se_pois),chi2red=float(chi2),block={str(k):v for k,v in out.items()}),open(HERE/'classical_real.json','w'),default=float)
