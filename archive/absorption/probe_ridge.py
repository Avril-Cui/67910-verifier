"""Regularizer sweep of the one-step update-only control (lineage vs scratch) for GD+ridge learners: python -m absorption.probe_ridge STEPS RIDGE_MULT"""
import sys, json
import numpy as np
from dataclasses import replace
from .core import *
from .run import tuned_ridge, screen
steps, mult = int(sys.argv[1]), float(sys.argv[2])
p=Problem(dim=400); N,f,G,R=100,0.5,20,16
r0=mult*tuned_ridge(p,N,20,91001); L=Learner(solver='gd',steps=steps,ridge=r0)
res=screen(f'gd_T{steps}_ridge{mult}',p,L,N,f,G,R,G//2,91000,reps_yard=24)
print(res['name'],'mixed',round(res['mixed']['meff'][G],2),'fresh',round(res['fresh']['meff'][G],2),'x4',round(res['mixed_x4']['meff'][G],2),
      'anneal',round(res['mixed_anneal']['meff'][G],2),'relative',round(res['mixed_relative']['meff'][G],2),
      'level',round(res['level']['lineage']['gain_per_row'],2),round(res['level']['scratch']['gain_per_row'],2),
      [k for k,v in res['signatures'].items() if v['passed']], flush=True)
sizes=np.array(res['yardstick']['sizes']); yard=Yardstick(sizes,np.array(res['yardstick']['risks']))
states=[lineage(p,L,Arm('mixed'),N,f,G//2,np.random.default_rng(91000+1000*r))[G//2] for r in range(R)]
m=yard.meff(np.mean([p.risk(s) for s in states]))
scr=[]
for r in range(R):
    rng=np.random.default_rng(5+r); Xs=p.inputs(rng,int(m)); ys=Xs@p.theta_star()+p.sigma*rng.standard_normal(len(Xs)); scr.append(plain_fit(p,L,Xs,ys))
for scale in [0.0,0.5,1.0,2.0]:
    LL=replace(L,ridge=r0*scale); out=[]
    for lab,sts in (('lineage',states),('scratch',scr)):
        after=[p.risk(one_fresh_step(p,LL,sts[k%R],m,np.random.default_rng(100+k),50,2,N)) for k in range(R*6)]
        out.append(f'{lab} {(yard.meff(np.mean(after))-m)/50:.2f}')
    print(f'  probe ridge x{scale}: '+', '.join(out), flush=True)
json.dump(res, open(f'absorption/results/screen_gd_T{steps}_ridge{mult}.json','w'), default=float)
