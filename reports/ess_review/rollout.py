import json,numpy as np
import os; R=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '')
d=json.load(open(R+'position_tests.json')); F=0.5
def step(V,k,a,s=1.0): return (1-F*k*a)**2*V+(k*a)**2*s
sch=lambda g:F/(1+g*F*F)
for ds,gmax in [('tinystories',8),('wikitext',10)]:
    lin={int(k):v for k,v in json.load(open(R+f'ess_wave1/{ds}/lineage.json')).items()}
    ks={r['generation']:r['k'] for r in d[ds]['T1']['rows']}
    for start in [0,1]:
        V=1/lin[start] if start else 1.0
        out={}
        for g in range(start+1,gmax+1):
            V=step(V,ks[g],sch(g)); out[g]=1/V
        for g in [8,9,10]:
            if g in out and g in lin:
                th=1+g*F*F; gap=th-lin[g]; pg=th-out[g]
                print(ds,'start',start,'g',g,'pred',round(out[g],3),'meas',round(lin[g],3),'err',round(out[g]-lin[g],3),'gap',round(gap,3),'pred gap',round(pg,3),'over-attr %.0f%%'%(100*(pg-gap)/gap))
    # increment errors & deficit explained
    rel=[];expl=[];ratio=[]
    for g in sorted(ks):
        if g not in lin or g-1 not in lin: continue
        V0=1/lin[g-1]; p=1/step(V0,ks[g],sch(g)); e1=1/step(V0,1,sch(g))
        inc=lin[g]-lin[g-1]; rel.append((p-lin[g])/inc); expl.append((e1-p)/(e1-lin[g]))
        j=json.load(open(R+f'ess_wave1/{ds}/g{g:02d}_upd_fresh.json')); ui=(j['m_after']-j['m_before'])/1e4
        ratio.append(((p-lin[g-1])/ui, inc/ui))
    print(ds,'increment rel err',np.round(rel,2)); print(ds,'fraction of kappa=1 deficit attributed by kappa-model',np.round(expl,2))
    print(ds,'(recursion-implied ratio, actual ratio) lineage/upd increment',[tuple(np.round(r,2)) for r in ratio])
