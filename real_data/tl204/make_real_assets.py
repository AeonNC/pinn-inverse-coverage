import sys, json, numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'common')]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import problem_d as pdm
t,y,n,sdp=pdm.load()
C=json.load(open(HERE/'classical_real.json')); P=json.load(open(HERE/'real_pinn.json'))
lr,ls=pdm.LAM_REF,pdm.LAM_REF_SD
Z=1.96
rows=[]
def add(name,lam,lo,hi): rows.append((name,lam,lo,hi,hi-lo,bool(lo<=lr<=hi)))
add("Classical Wald (sigma from residuals)",C['lam'],*C['wald'])
add("Classical profile",C['lam'],*C['profile'])
add("Classical Wald, strict Poisson variance",C['lam'],C['lam']-Z*C['se_pois'],C['lam']+Z*C['se_pois'])
add("Moving-block bootstrap, 14-day blocks",C['lam'],*C['block']['14'])
pt=P['point']['lam']
add("Deep ensemble (M = 8)",P['deep8']['interval'][0],*P['deep8']['interval'][1:])
add("Pairs bootstrap (M = 8)",P['pairs8']['interval'][0],*P['pairs8']['interval'][1:])
l1=P['lap_wp1']; add("Laplace marginal, w_p = 1",l1['lam'],l1['lam']-Z*l1['se_marg_1e-08'],l1['lam']+Z*l1['se_marg_1e-08'])
add("Laplace conditional, w_p = 1",l1['lam'],l1['lam']-Z*l1['se_cond'],l1['lam']+Z*l1['se_cond'])
lc=P['lap_cont']; add("Cont. + Laplace cond.",lc['lam'],lc['lam']-Z*lc['se_cond'],lc['lam']+Z*lc['se_cond'])
add("Cont. + Laplace marg.",lc['lam'],lc['lam']-Z*lc['se_marg_1e-08'],lc['lam']+Z*lc['se_marg_1e-08'])
json.dump(dict(rows=rows,lam_ref=lr,lam_ref_sd=ls,point=pt),open(HERE/'real_table.json','w'),indent=1)
for r in rows: print("%-42s lam=%.5f  (%.5f, %.5f) width=%.2e  ref inside=%s  dev=%.1f%%"%(r[0],r[1],r[2],r[3],r[4],r[5],100*(r[1]-lr)/lr))
print("PINN point",pt,"c",P['point']['c'],"data rms rel",P['point']['data_rms_rel'])
plt.rcParams.update({"font.size":8,"axes.linewidth":0.6})
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0),gridspec_kw=dict(width_ratios=[1,1.15]))
f=C
ax[0].plot(t,y/1e3,'.',ms=2.5,color='#1f77b4',label='daily mean (440 days)')
ax[0].plot(t,f['A']*np.exp(-f['lam']*t)/1e3,'-',color='#d62728',lw=1,label='exponential fit')
ax[0].plot(t,f['A']*np.exp(-lr*t)/1e3,'--',color='k',lw=1,label='reference $\\lambda_{ref}$ (same A)')
ax[0].set_xlabel("time since 29 Mar 2015 (years)"); ax[0].set_ylabel("counts per 20 min (thousands)"); ax[0].legend(frameon=False,fontsize=7); ax[0].text(0.02,0.04,"(a)",transform=ax[0].transAxes,fontweight='bold')
names=[r[0].replace(" (sigma from residuals)","").replace("Classical Wald, strict Poisson variance","Wald, Poisson variance") for r in rows]
ys=np.arange(len(rows))[::-1]
for yy,r in zip(ys,rows):
    lo,hi=max(r[2],0),r[3]; w=hi-lo
    ax[1].plot([lo,hi],[yy,yy],'-',color='#1f77b4',lw=2.2,solid_capstyle='butt'); ax[1].plot(r[1],yy,'o',ms=3,color='#1f77b4')
ax[1].axvspan(lr-1.96*ls,lr+1.96*ls,color='#d62728',alpha=0.25,lw=0,label='reference ± 1.96 s.d.')
ax[1].axvline(lr,color='#d62728',lw=0.8)
ax[1].set_yticks(ys); ax[1].set_yticklabels(names,fontsize=6.5); ax[1].set_xlabel("decay constant $\\lambda$ (per year)"); ax[1].set_xlim(0.1705,0.1845); ax[1].set_xticks([0.171,0.174,0.177,0.180,0.183])
ax[1].legend(frameon=False,fontsize=7,loc='center left',bbox_to_anchor=(0.12,0.5)); ax[1].text(0.97,0.04,"(b)",transform=ax[1].transAxes,fontweight='bold',ha='right')
fig.tight_layout(); fig.savefig(HERE/'fig_real.png',dpi=300); print("fig saved")
import pandas as pd
S=pd.read_csv(HERE.parents[1]/'tables'/'synthesis.csv'); m=S.setting.str.startswith(('A, $\\sigma{=}0.05$, $n{=}8','A, $\\sigma{=}0.10$, $n{=}8','C'))
print(S.setting.unique())
