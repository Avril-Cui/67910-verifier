"""Comparable Method 1 curves and shared-threshold feasibility diagnostics."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from linear.linreg_recursion import MODES
from util.plotting import style_axis


def plot_method1(path, rows, variant, args):
    metrics=('error','sigma2','accepted_count','mixture_kl','bound_violation')
    titles=('test error','residual variance','accepted count','mixture KL','fraction above δ')
    fig,axes=plt.subplots(3,5,figsize=(20,10),squeeze=False)
    for j,mode in enumerate(MODES):
        delta=args.delta[mode] if isinstance(args.delta,dict) else args.delta
        per_generation=np.ndim(delta)>0 and not np.all(np.asarray(delta)[1:]==np.asarray(delta)[1])
        if np.ndim(delta)>0 and not per_generation:
            delta=float(np.asarray(delta)[1])  # constant threshold stored as an array
        for col,(metric,title) in enumerate(zip(metrics,titles)):
            ax=axes[j,col]
            log=variant=='B' and metric in ('error','sigma2','mixture_kl')
            for name in ('unfiltered','KL selection'):
                subset=[r for r in rows if r['regime']==mode and r['method']==name and r['metric']==metric]
                if not subset:
                    if name=='KL selection':
                        ax.text(.5,.5,'Selected threshold failed\nheld-out constraint',transform=ax.transAxes,ha='center',color='#b33')
                    continue
                n=np.array([int(r['n']) for r in subset])
                mean=np.array([float(r['mean']) for r in subset])
                se=np.array([float(r['se']) for r in subset])
                ax.plot(n,mean,label=name)
                if metric not in ('bound_violation','accepted_count'):
                    lower=mean-se
                    if log: lower=np.where(lower>0,lower,np.nan)
                    ax.fill_between(n,lower,mean+se,alpha=.15)
            style_axis(ax,xlabel='Generation',log=log)
            label=('δ_n per generation' if per_generation else f'δ={delta:g}')
            ax.set_title(f'{mode}: {title}'+(f' ({label})' if col==0 else ''))
            if metric=='mixture_kl':
                if per_generation:
                    gens=np.arange(2,len(delta)+1)
                    ax.plot(gens,np.asarray(delta)[1:],color='k',ls=':',label='δ_n')
                elif np.isfinite(delta):
                    ax.axhline(delta,color='k',ls=':')
            if metric=='bound_violation': ax.set_ylim(-.02,1.02)
        axes[j,0].legend()
    if getattr(args,'delta_quantile',None) is not None:
        threshold_label=f'per-generation δ_n = {args.delta_quantile:g} quantile of each regime\'s real-data noise floor'
    elif isinstance(args.delta,dict) and np.ndim(next(iter(args.delta.values())))==0:
        threshold_label='per-regime validation selection'
    elif isinstance(args.delta,dict):
        threshold_label=f'δ={float(np.asarray(next(iter(args.delta.values())))[1]):g}'
    else:
        threshold_label=f'δ={args.delta:g}'
    fig.suptitle(f'Method 1, Variant {variant}: {threshold_label}; failure policy={args.on_infeasible}\n'
                 f'T={args.T}, d={args.d}, {args.seeds} trajectories; means ± SE; both methods evaluated against the same δ')
    fig.tight_layout()
    fig.savefig(path,dpi=150)
    plt.close(fig)
