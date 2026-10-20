"""Plot only saved origin-blind experiments; never tune from test trajectories."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from method1_new.core import MODES, METHODS
from util.plotting import style_axis

COLORS = {'method1_new':'#1baf7a','unfiltered':'#2a78d6','random':'#eb6834',
          'frozen_initial':'#8557b0','oracle_real':'#555555'}
LABELS = {'method1_new':'Method 1 new','unfiltered':'unfiltered',
          'random':'matched random discard','frozen_initial':'frozen initial',
          'oracle_real':'pooled-real oracle (origin known)'}
STYLES = {'A':'-','B':'--'}


def load(out,variants):
    curves, info = {}, {}
    for v in variants:
        with (out/f'curves_{v}.csv').open() as f:
            curves[v] = [{k:(value if k in ('variant','regime','method','metric') else float(value))
                          for k,value in row.items()} for row in csv.DictReader(f)]
        info[v] = json.loads((out/f'run_{v}.json').read_text())
    return curves,info


def series(rows,mode,method,metric):
    return sorted([r for r in rows if r['regime']==mode and r['method']==method
                   and r['metric']==metric],key=lambda r:r['n'])


def line(ax,rows,color,style='-',band=True,median=False):
    if not rows:
        return np.array([])
    n = np.array([r['n'] for r in rows])
    scale = np.array([r['plot_scale'] for r in rows])
    y = np.array([r['median' if median else 'mean'] for r in rows])/scale
    ax.plot(n,y,color=color,ls=style,lw=1.8)
    if band:
        lo = np.array([r['q25'] for r in rows])/scale if median else y-np.array([r['se'] for r in rows])/scale
        hi = np.array([r['q75'] for r in rows])/scale if median else y+np.array([r['se'] for r in rows])/scale
        ax.fill_between(n,np.maximum(lo,0),hi,color=color,alpha=.13,lw=0)
    return y


def log_if_wide(ax,values):
    all_values = np.concatenate(values)
    positive = all_values[np.isfinite(all_values)&(all_values>0)]
    if len(positive) and positive.max()/positive.min()>10:
        ax.set_yscale('log')


def legend(fig,variant_styles=False):
    names = ('unfiltered','method1_new','random','frozen_initial','oracle_real')
    handles = [Line2D([],[],color=COLORS[n],ls='--' if n=='frozen_initial' else ':' if n=='oracle_real' else '-',lw=2)
               for n in names]
    labels = [LABELS[n] for n in names]
    if variant_styles:
        handles += [Line2D([],[],color='k',ls=STYLES[v]) for v in variant_styles]
        labels += [f'Variant {v}' for v in variant_styles]
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,fontsize=9)


def error_panel(ax,rows,mode,style='-'):
    values = []
    for method in ('unfiltered','random','method1_new','frozen_initial','oracle_real'):
        ls = '--' if method=='frozen_initial' else ':' if method=='oracle_real' else style
        values.append(line(ax,series(rows,mode,method,'error'),COLORS[method],ls,
                           band=method not in ('frozen_initial','oracle_real')))
    log_if_wide(ax,values)


def plot_overview(out,curves,info):
    fig,axes = plt.subplots(len(curves),3,figsize=(16,4.5*len(curves)),squeeze=False)
    for i,(v,rows) in enumerate(curves.items()):
        for j,mode in enumerate(MODES):
            ax = axes[i,j]
            error_panel(ax,rows,mode)
            choice = info[v]['chosen'][mode]
            title = 'Replenish: 20% real arrivals' if mode=='replenish' else mode.capitalize()
            if mode=='replenish':
                title = f"Replenish: {info[v]['config']['real_fraction']:.0%} real arrivals"
            ax.set_title(f"{title} | q={choice['q']:g}")
            failure = np.mean([r['mean'] for r in series(rows,mode,'method1_new','failed') if r['n']>1])
            text = f'Failed rounds: {failure:.1%}'
            if choice['exploratory']:
                text += '\nExploratory: validation fidelity failed'
            ax.text(.03,.03,text,transform=ax.transAxes,fontsize=8,
                    color='#bf3333' if choice['exploratory'] else '#666666',
                    bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
            style_axis(ax,ylabel=f"Variant {v} (T={info[v]['config']['T']})\nexcess prediction error / c" if j==0 else None)
    first = next(iter(info.values()))['config']
    fig.suptitle(f"Method 1 new: hidden provenance, whole-pool filtering | {first['generations']} generations; "
                 f"{first['trajectories']} test trajectories; bands = ±1 SE\n"
                 'Trusted initial reference is frozen; oracle and frozen curves coincide without fresh real data',fontsize=12)
    legend(fig)
    fig.tight_layout(rect=(0,.09,1,.93))
    fig.savefig(out/'overview.png',dpi=150)
    plt.close(fig)


def plot_regime(out,mode,curves,info):
    fig = plt.figure(figsize=(17,8.5))
    grid = fig.add_gridspec(2,4)
    main = fig.add_subplot(grid[:,:2])
    kept,failed = fig.add_subplot(grid[0,2]),fig.add_subplot(grid[0,3])
    origins,variance = fig.add_subplot(grid[1,2]),fig.add_subplot(grid[1,3])
    for v,rows in curves.items():
        error_panel(main,rows,mode,STYLES[v])
        line(kept,series(rows,mode,'method1_new','kept_fraction'),COLORS['method1_new'],STYLES[v])
        line(failed,series(rows,mode,'method1_new','failed'),COLORS['method1_new'],STYLES[v])
        line(failed,series(rows,mode,'method1_new','base_failed'),'#999999',STYLES[v],band=False)
        real_metric = 'fresh_real_retention' if mode=='replenish' else 'real_retention'
        line(origins,series(rows,mode,'method1_new',real_metric),'#8557b0',STYLES[v])
        line(origins,series(rows,mode,'method1_new','synthetic_retention'),'#eb6834',STYLES[v])
        if v=='B':
            for method in METHODS:
                line(variance,series(rows,mode,method,'rho_ref'),COLORS[method],median=True)
    if 'B' in curves:
        eps = info['B']['config']['variance_tolerance']
        variance.axhspan(np.exp(-eps),np.exp(eps),color='gray',alpha=.12)
        variance.axhline(1,color='gray',ls=':',lw=1)
        variance.set_yscale('log')
    main.set_title('Excess prediction error: A solid, B dashed')
    kept.set_title('Fraction retained (random matched)')
    failed.set_title('Constraint failures: used / base (gray)')
    origins.set_title('Origin retention (evaluation only)')
    origins.legend([Line2D([],[],color='#8557b0'),Line2D([],[],color='#eb6834')],
                   ['fresh real' if mode=='replenish' else 'trusted initial', 'synthetic'],
                   loc='lower left',fontsize=8,frameon=False)
    variance.set_title('B variance / initial estimate: median, IQR')
    style_axis(main,ylabel='excess prediction error / c')
    for ax in (kept,failed,origins):
        ax.set_ylim(-.03,1.03)
        style_axis(ax,ylabel='fraction')
    style_axis(variance,ylabel='fitted-pool variance / initial variance')
    fig.suptitle(f'Method 1 new — {mode}: origin-blind selection from the full available raw pool\n'
                 'Origin retention is evaluation-only; failure fallback trains on the best visited subset',fontsize=12)
    legend(fig,variant_styles=list(curves))
    fig.tight_layout(rect=(0,.09,1,.93))
    fig.savefig(out/f'method1_new_{mode}.png',dpi=150)
    plt.close(fig)


def plot_variance(out,curves,info):
    if 'B' not in curves:
        return
    fig,axes = plt.subplots(2,3,figsize=(16,8))
    for j,mode in enumerate(MODES):
        for method in METHODS:
            line(axes[0,j],series(curves['B'],mode,method,'sigma2'),COLORS[method],median=True)
            line(axes[1,j],series(curves['B'],mode,method,'rho_ref'),COLORS[method],median=True)
        axes[0,j].axhline(1,color='gray',ls=':',lw=1)
        eps = info['B']['config']['variance_tolerance']
        axes[1,j].axhspan(np.exp(-eps),np.exp(eps),color='gray',alpha=.12)
        for i in range(2):
            axes[i,j].set_yscale('log')
            axes[i,j].set_title(mode.capitalize())
            style_axis(axes[i,j],ylabel=('variance / true σ²' if i==0 else 'variance / initial estimate') if j==0 else None)
    fig.suptitle('Variant B: fitted-pool variance feedback | medians and IQR\n'
                 'The constraint band uses the noisy initial estimate; it does not guarantee preservation of true variance',fontsize=12)
    handles = [Line2D([],[],color=COLORS[m],lw=2) for m in METHODS]
    fig.legend(handles,[LABELS[m] for m in METHODS],loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.06,1,.93))
    fig.savefig(out/'variance_B.png',dpi=150)
    plt.close(fig)


def plot_sweeps(out, info):
    for v, manifest in info.items():
        with (out/f'sweep_{v}.csv').open() as f:
            rows = list(csv.DictReader(f))
        config = manifest['config']
        scale = config['d']/(config['T']-config['d']-1)
        fig,axes = plt.subplots(1,3,figsize=(16,4.2))
        for ax,mode in zip(axes,MODES):
            sub = sorted([r for r in rows if r['regime']==mode],key=lambda r:float(r['q']))
            q = np.array([float(r['q']) for r in sub])
            error = np.array([float(r['error']) for r in sub])/scale
            se = np.array([float(r['error_se']) for r in sub])/scale
            ax.errorbar(q,error,yerr=se,color=COLORS['method1_new'],marker='o',capsize=3)
            ax.axvline(manifest['chosen'][mode]['q'],color='#8557b0',ls=':',lw=1.3)
            ax.set_xscale('log')
            if v=='B':
                right = ax.twinx()
                right.plot(q,[float(r['failed_rounds']) for r in sub],color='#eb6834',ls='--',marker='x')
                right.axhline(.05,color='#eb6834',ls=':',lw=1)
                right.set_ylim(-.02,1.02)
                right.set_ylabel('failed rounds (orange)')
                for x,y,r in zip(q,error,sub):
                    if r['fidelity_eligible']=='False':
                        ax.plot(x,y,'x',color='#bf3333',ms=10,mew=2)
            ax.set_title(mode.capitalize())
            ax.set_xlabel('initial-reference threshold quantile q')
            ax.set_ylabel('validation final error / c')
            ax.grid(alpha=.2)
            log_if_wide(ax,[error])
        fig.suptitle(f'Variant {v}: independent validation sweep | purple line = chosen q; error bars = ±1 SE'
                     + ('\nRed crosses fail variance fidelity eligibility' if v=='B' else ''))
        fig.tight_layout(rect=(0,0,1,.88 if v=='B' else .91))
        fig.savefig(out/f'sweep_{v}.png',dpi=150)
        plt.close(fig)


def write_summary(out,curves,info):
    summary = []
    for v,rows in curves.items():
        for mode in MODES:
            choice = info[v]['chosen'][mode]
            row = dict(variant=v,regime=mode,q=choice['q'],delta=choice['delta'],
                       validation_exploratory=choice['exploratory'])
            for method in (*METHODS,'oracle_real','frozen_initial'):
                final = series(rows,mode,method,'error')[-1]
                row[f'{method}_error_c'] = final['mean']/final['plot_scale']
                row[f'{method}_se_c'] = final['se']/final['plot_scale']
            for metric in ('failed','relaxed'):
                row[metric] = float(np.mean([r['mean'] for r in series(rows,mode,'method1_new',metric) if r['n']>1]))
            for metric in ('kept_fraction','rho_ref','real_retention','synthetic_retention','fresh_real_retention'):
                points = series(rows,mode,'method1_new',metric)
                row[f'final_{metric}'] = points[-1]['mean'] if points else ''
            summary.append(row)
    with (out/'summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print('Final test errors / c:',flush=True)
    for r in summary:
        print(f"{r['variant']} {r['regime']}: filter={r['method1_new_error_c']:.3f}, "
              f"unfiltered={r['unfiltered_error_c']:.3f}, random={r['random_error_c']:.3f}, "
              f"oracle={r['oracle_real_error_c']:.3f}, frozen={r['frozen_initial_error_c']:.3f}, "
              f"failed={r['failed']:.1%}",flush=True)


def plot_all(out,variants=('A','B')):
    out = Path(out)
    curves,info = load(out,variants)
    plot_overview(out,curves,info)
    for mode in MODES:
        plot_regime(out,mode,curves,info)
    plot_variance(out,curves,info)
    plot_sweeps(out,info)
    write_summary(out,curves,info)
    print(f'Saved figures and summaries in {out}',flush=True)
