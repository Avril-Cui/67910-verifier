import json, math, numpy as np
import os; R=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '')
d=json.load(open(R+'position_tests.json'))
F=0.5
def step(V,k,a,s=1.0): return (1-F*k*a)**2*V+(k*a)**2*s
def sched(g): return F/(1+g*F*F)
for ds in ['tinystories','wikitext']:
    lin={int(k):v for k,v in json.load(open(R+f'ess_wave1/{ds}/lineage.json')).items()}
    rows=[r for r in d[ds]['T1']['rows'] if r['measured'] is not None]
    print('==',ds)
    ks={r['generation']:r['k'] for r in rows}
    # fresh-only m_after
    upd={}
    for r in rows:
        g=r['generation']; j=json.load(open(R+f'ess_wave1/{ds}/g{g:02d}_upd_fresh.json'))
        upd[g]=j
    meank=np.mean(list(ks.values()))
    res={}
    def add(name,g,p): res.setdefault(name,[]).append(p-lin[g])
    for r in rows:
        g=r['generation']; m0=lin[g-1]; V0=1/m0; a=sched(g)
        add('kappa_g (paper)',g,1/step(V0,ks[g],a))
        add('kappa=1 exact',g,1/step(V0,1,a))
        add('kappa=mean (const)',g,1/step(V0,meank,a))
        add('kappa=0.33 const',g,1/step(V0,0.33,a))
        if g-1 in ks: add('kappa_{g-1} (last)',g,1/step(V0,ks[g-1],a))
        if g-2 in lin and g>=2: add('last increment',g,m0+(lin[g-1]-lin[g-2]))
        add('kappa=0',g,1/step(V0,0,a))
        # sensitivity
        p=1/step(V0,ks[g],a); p2=1/step(V0,ks[g]*1.1,a)
        res.setdefault('dm per +10% kappa',[]).append(p2-p)
        # ratio lineage incr / fresh-only incr
        inc_upd=(upd[g]['m_after']-upd[g]['m_before'])/1e4
        res.setdefault('ratio lin_inc/upd_inc',[]).append((lin[g]-m0)/inc_upd)
        res.setdefault('lineage increment',[]).append(lin[g]-m0)
        res.setdefault('upd m_after - lineage m_g',[]).append(upd[g]['m_after']/1e4-lin[g])
        res.setdefault('k_g',[]).append(ks[g])
    for k,v in res.items():
        v=np.array(v); print(f'{k:28s}', ' '.join(f'{x:+.3f}' for x in v), f'| max|.|={np.abs(v).max():.3f} mean={v.mean():+.3f}')
    # constant-ratio baseline leave-one-out
    rat=np.array(res['ratio lin_inc/upd_inc']); errs=[]
    for i,r in enumerate(rows):
        g=r['generation']; rr=np.delete(rat,i).mean()
        inc_upd=(upd[g]['m_after']-upd[g]['m_before'])/1e4
        errs.append(lin[g-1]+rr*inc_upd-lin[g])
    print('LOO const-ratio baseline   ',' '.join(f'{x:+.3f}' for x in errs), f'max {np.abs(errs).max():.3f}')
