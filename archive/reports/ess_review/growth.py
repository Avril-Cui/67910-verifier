import json,numpy as np
import os; R=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '')
F=0.5
def step(V,k,a,s=1.0): return (1-F*k*a)**2*V+(k*a)**2*s
sch=lambda g:F/(1+g*F*F)
ms=[]
for f in ['tinystory_warmmatch_summary.json','tinystory_warmmatch2_summary.json','tinystory_warmmatch3_summary.json']:
    d=json.load(open(R+f))
    k=[k for k in d['methods'] if '[wm_grow]' in k][0]
    ms.append(np.array(d['methods'][k]['measured_meff_over_N']))
m=np.mean(ms,0); print('mean m', np.round(m,3))
inc=np.diff(m); print('increments', np.round(inc,3))
n=np.arange(len(m))
for lo in [5,10]:
    sl=np.polyfit(np.log(n[lo:]),np.log(m[lo:]),1)[0]; print(f'log-log slope m vs n, n>={lo}: {sl:.3f}')
    # slope of increments
    print(f' linear fit of increments n>={lo}: slope {np.polyfit(n[lo:],inc[lo-1:],1)[0]:.4f}/gen')
# m - m0? fit m = A + B n^p
from itertools import product
best=None
for p in np.linspace(0.3,1.2,91):
    X=np.c_[np.ones(len(n)-3),n[3:]**p]; c,res,*_=np.linalg.lstsq(X,m[3:],rcond=None); r=((X@c-m[3:])**2).sum()
    if best is None or r<best[0]: best=(r,p,c)
print('best fit m=A+B n^p (n>=3): p=%.2f A=%.2f B=%.3f rss=%.2e'%(best[1],best[2][0],best[2][1],best[0]))
# kappa-model rollout from measured g8 with const kappa
for kap in [0.30,0.33,0.40,0.50]:
    V=1/m[8]
    for g in range(9,21): V=step(V,kap,sch(g))
    print(f'rollout from g8 with kappa={kap}: g20 pred {1/V:.3f} vs measured {m[20]:.3f}')
# implied kappa per step from lineage increments (one-param model inverted on lineage itself)
def invk(V0,V1,a,s=1.0):
    A=a*a*(F*F*V0+s); B=-2*F*a*V0; C=V0-V1
    disc=B*B-4*A*C
    return (-B-np.sqrt(disc))/(2*A) if disc>=0 else np.nan
print('lineage-implied kappa g1..20', np.round([invk(1/m[g-1],1/m[g],sch(g)) for g in range(1,21)],3))
