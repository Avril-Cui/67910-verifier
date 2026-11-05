"""TinyStories figure of the full report: writes writeup/full/tinystories_results.pdf.

  python3 figures/full_tinystories.py
"""
import json, numpy as np, matplotlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=json.loads((HERE/'data'/'summ.json').read_text()); O,P=S['overnight'],S['predict']; f=.5
sizes=np.array([2500,3750,5000,7500,10000,15000,20000,30000,40000.]); sweep=np.array([3.0012,2.7300,2.5472,2.3426,2.2107,2.0546,1.9524,1.8327,1.7549])
ce=lambda m: np.interp(np.log(m),np.log(sizes),sweep)
def theory(lam,n):
    r=1-f/(1+lam); fl=1/(f*(2*(1+lam)-f)); return 1/(r**(2*n)+(1-r**(2*n))*fl)
def lossy(lam,taus):
    a=1/(1+lam);V=1;out=[1.]
    for t in taus: V=(1-f*a)**2*(V+t)+a*a; out.append(1/V)
    return np.array(out)
copy=lambda m: np.diff(np.array(m)[0]/np.array(m))
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,3,figsize=(9.6,3.4),gridspec_kw=dict(width_ratios=[1.25,1,1]))
# (a) test NLL
a=ax[0]; x=np.arange(7)
a.plot(x,ce(1e4*(1+f*x)),color='#407BA7',ls='--',marker='s',ms=3,lw=1.4,label='Cumulative real, $M_n$ stories')
lines=[(O['Mixed unregularized'],'Unregularized','#D66545','-'),
       (O['Fresh-only reset'],'Fresh-only reset','#168A80','--'),
       (O['kl5'],r'KL $\lambda{=}5$, no fixes','#B9A6E0','-'),
       (P['kl2ctx2ep2'],r'KL $\lambda{=}2$, both fixes','#C08A1E','-'),
       (P['kl5ctx2ep2'],r'KL $\lambda{=}5$, both fixes','#4B3A8F','-'),
       (O['distill'],'Copy-only control, no fixes','#555555',':'),
       (P['distillctx2ep2'],'Copy-only control, both fixes','#999999',':')]
for d,name,c,ls in lines:
    y=np.array(d['test_nll']); xx=np.arange(len(y))
    a.plot(xx,y,color=c,ls=ls,marker='o',ms=2.5,lw=1.6,label=name)
    if d.get('se'): se=np.array(d['se']); a.fill_between(xx,y-se,y+se,color=c,alpha=.15,lw=0)
a.axhline(O['Mixed unregularized']['test_nll'][0],color='#7D8793',ls=':',lw=1)
a.set(xlabel='Generation $n$',ylabel='Test cross-entropy (nats/token)',title='(a) Test loss',xticks=x)
a.set_ylim(1.72,2.62)
# (b) copy loss
b=ax[1]
ctl=[(O['distill'],'Original','#555555','o'),(O['distillctx2'],'+2N contexts','#8C564B','s'),
     (P['distillep2'],r'2$\times$ epochs','#2E8B57','^'),(P['distillctx2ep2'],'Both fixes','#999999','D')]
for d,name,c,m in ctl:
    t=copy(d['meff']); b.plot(np.arange(1,len(t)+1),t,color=c,marker=m,ms=4,lw=1.4,label=name)
b.axhline(0,color='#7D8793',lw=.8)
b.set(xlabel='Generation $n$',ylabel=r'Copy loss $\tau_n^2$ (rise of $N/m_{\mathrm{eff}}$)',title='(b) Copy-only controls',xticks=range(1,7))
b.legend(fontsize=7,frameon=False)
# (c) predicted vs measured
c=ax[2]
pairs=[('kl5',5,O['distill'],'o','none'),('kl5ctx2',5,O['distillctx2'],'s','none'),('kl5ep2',5,P['distillep2'],'^','none'),('kl5ctx2ep2',5,P['distillctx2ep2'],'D','none'),
       ('kl2',2,O['distill'],'o','none'),('kl2ep2',2,P['distillep2'],'^','none'),('kl2ctx2ep2',2,P['distillctx2ep2'],'D','none')]
for k,lam,ctl_d,m,_ in pairs:
    d=O.get(k) or P.get(k); meas=np.array(d['meff']); taus=copy(ctl_d['meff'])[:len(meas)-1]; pred=lossy(lam,taus); meas=meas[:len(pred)]
    col='#4B3A8F' if lam==5 else '#C08A1E'
    c.scatter(pred[1:],meas[1:],marker=m,s=22,facecolors=col,edgecolors=col,alpha=.85,lw=.8)
    th=np.array([theory(lam,n) for n in range(1,len(meas))])
    c.scatter(th,meas[1:],marker='x',s=14,color='#BBBBBB',lw=.8)
lim=[.8,2.4]; c.plot(lim,lim,color='k',lw=.8,ls='--')
c.set(xlim=lim,ylim=[.8,1.6],xlabel=r'Predicted $m_{\mathrm{eff}}/N$',ylabel=r'Measured $m_{\mathrm{eff}}/N$',title='(c) Prediction vs. measurement')
from matplotlib.lines import Line2D
h=[Line2D([],[],marker='o',ls='',color='#4B3A8F',label=r'$\lambda{=}5$: theory + copy loss'),
   Line2D([],[],marker='o',ls='',color='#C08A1E',label=r'$\lambda{=}2$: theory + copy loss'),
   Line2D([],[],marker='x',ls='',color='#BBBBBB',label=r'Prop. 4.1 (exact anchor)'),
   Line2D([],[],marker='o',ls='',mfc='none',mec='k',label='original'),Line2D([],[],marker='s',ls='',mfc='none',mec='k',label='+2N contexts'),
   Line2D([],[],marker='^',ls='',mfc='none',mec='k',label=r'2$\times$ epochs'),Line2D([],[],marker='D',ls='',mfc='none',mec='k',label='both fixes')]

for axx in ax: axx.grid(alpha=.18)
h0,l0=a.get_legend_handles_labels()
fig.legend(h0,l0,loc='lower center',ncol=3,frameon=False,fontsize=6.6,bbox_to_anchor=(0.33,0))
fig.legend(handles=h,loc='lower center',ncol=2,frameon=False,fontsize=6.6,bbox_to_anchor=(0.84,0))
fig.tight_layout(rect=(0,.17,1,1))
fig.savefig(HERE.parent/'writeup'/'full'/'tinystories_results.pdf')
