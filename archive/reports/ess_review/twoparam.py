import json,numpy as np
import os; R=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '')
F=0.5; sch=lambda g:F/(1+g*F*F)
ms=[]
for f in ['tinystory_warmmatch_summary.json','tinystory_warmmatch2_summary.json','tinystory_warmmatch3_summary.json']:
    d=json.load(open(R+f)); k=[k for k in d['methods'] if '[wm_grow]' in k][0]; ms.append(np.array(d['methods'][k]['measured_meff_over_N']))
m=np.mean(ms,0)
def st(V,ks,nu,a,s=1.0): return (1-F*ks*a)**2*V+nu*(ks*a)**2*s
lin={int(k):v for k,v in json.load(open(R+'ess_wave1/tinystories/lineage.json')).items()}
for ks,nu in [(0.33,1),(0.5,2.0),(0.46,1.9),(0.52,2.0),(0.58,1.7)]:
    V=1/m[8]
    for g in range(9,21): V=st(V,ks,nu,sch(g))
    V6=1/lin[6]; a=sch(7)
    pm={M:1/st(V6,ks,nu,a,s=F+(1-F)/M) for M in [1,2,6,1e9]}
    # asymptotic: n large
    V=1/m[20]; 
    for g in range(21,2001): V=st(V,ks,nu,sch(g))
    print(f'ks={ks} nu={nu}: g20 pred from g8 {1/V if False else 0:.0f}', end=' ')
    V=1/m[8]
    for g in range(9,21): V=st(V,ks,nu,sch(g))
    print(f'g20={1/V:.3f} (meas {m[20]:.3f}); g7 one-step M=1 {pm[1]:.3f} (meas 2.188), M=inf-M=1 {pm[1e9]-pm[1]:+.3f} (meas ~+0.034); M6-M1 {pm[6]-pm[1]:+.3f} (meas +0.028)')
