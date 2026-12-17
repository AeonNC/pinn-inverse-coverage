import sys,json,numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
HERE=Path(__file__).resolve().parent; RD=HERE.parent
sys.path[:0]=[str(RD/'common'),str(RD/'sr90')]; import problem_sr as ps
ts,ys,_,_=ps.load()
import importlib.util
spec=importlib.util.spec_from_file_location('problem_mn',str(RD/'mn54'/'problem_mn.py')); pm=importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
tm,ym,_,_=pm.load()
Cs=json.load(open(RD/'sr90'/'classical_sr.json')); Cm=json.load(open(RD/'mn54'/'classical_mn.json'))
Ts=json.load(open(RD/'sr90'/'sr_table.json')); Tm=json.load(open(RD/'mn54'/'mn_table.json'))
plt.rcParams.update({"font.size":8,"axes.linewidth":0.6})
fig,ax=plt.subplots(2,2,figsize=(7.2,5.4),gridspec_kw=dict(width_ratios=[1,1.15]))
def data(a,t,y,C,lr,lab,unit,sc):
    a.plot(t,y/sc,'.',ms=2.5,color='#1f77b4',label=lab)
    a.plot(t,C['A']*np.exp(-C['lam']*t)/sc,'-',color='#d62728',lw=1,label='exponential fit')
    a.plot(t,C['A']*np.exp(-lr*t)/sc,'--',color='k',lw=1,label='reference (same amplitude)')
    a.set_xlabel("time (years)"); a.set_ylabel(unit); a.legend(frameon=False,fontsize=6.5,loc='upper right' if lab.startswith('daily net') else 'lower left')
def ints(a,T,xl):
    lr,ls=T['lam_ref'],T['lam_ref_sd']; rows=T['rows']
    nm=[r[0].replace(" (sigma from residuals)","").replace("Classical Wald, strict Poisson variance","Wald, Poisson variance") for r in rows]
    ys_=np.arange(len(rows))[::-1]
    for yy,r in zip(ys_,rows):
        lo,hi=r[2],r[3]
        if hi-lo<(xl[1]-xl[0])*0.004: lo-=(xl[1]-xl[0])*0.002; hi+=(xl[1]-xl[0])*0.002
        a.plot([lo,hi],[yy,yy],'-',color='#1f77b4',lw=2.2,solid_capstyle='butt'); a.plot(r[1],yy,'o',ms=3,color='#1f77b4')
    a.axvspan(lr-1.96*ls,lr+1.96*ls,color='#d62728',alpha=0.3,lw=0); a.axvline(lr,color='#d62728',lw=0.8)
    a.set_yticks(ys_); a.set_yticklabels(nm,fontsize=6.2); a.set_xlim(*xl); a.set_xlabel("decay constant $\\lambda$ (per year)")
data(ax[0,0],ts,ys,Cs,ps.LAM_REF,'daily mean (282 days)','counts per 20 min (thousands)',1e3)
ints(ax[0,1],Ts,(-0.012,0.03)); ax[0,1].set_xticks([-0.01,0,0.01,0.02,0.03])
data(ax[1,0],tm,ym,Cm,pm.LAM_REF,'daily net rate (517 days)','net 835-keV rate (counts/s)',1.0)
ints(ax[1,1],Tm,(0.8085,0.8270)); ax[1,1].set_xticks([0.810,0.815,0.820,0.825])
for a,l in zip(ax.flat,'abcd'): a.text(-0.02,1.03,f"({l})",transform=a.transAxes,fontweight='bold',ha='left',va='bottom')
fig.tight_layout(); fig.savefig(HERE/'fig_real2.png',dpi=300); print('ok')
