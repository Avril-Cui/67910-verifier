"""Learning curve from the sweep, theory predictions, and the two figures."""
from pathlib import Path

import numpy as np

from .common import copy_loss as measure_copy_loss
from .common import VARIANT_KEYS, fresh_count, growing_meff, lossy_meff, read, theory_meff, variant, write

COLORS = {'unregularized': '#D66545', 'kl': '#6654A3', 'fresh_reset': '#168A80',
          'cumulative': '#407BA7', 'initial': '#7D8793'}


def sweep_curve(sweep_root):
    """Mean test/validation NLL per sweep size over the seeds that finished it."""
    sweep_root = Path(sweep_root)
    c, plan = read(sweep_root / 'config.json'), read(sweep_root / 'tasks.json')
    sizes, test, validation, epochs, seeds = [], [], [], [], []
    for m in c['sweep_sizes']:
        found = [read(sweep_root / t['id'] / 'fit/metrics.json') for t in plan['tasks']
                 if t['size'] == m and (sweep_root / t['id'] / 'fit/metrics.json').exists()]
        if found:
            sizes.append(m)
            test.append(np.mean([r['test_nll'] for r in found]))
            validation.append(np.mean([r['validation_nll'] for r in found]))
            epochs.append([r['best_epoch'] for r in found])
            seeds.append(len(found))
    return dict(sizes=sizes, test_nll=test, validation_nll=validation, best_epochs=epochs, seeds=seeds,
                hit_max_epochs=[m for m in c['sweep_sizes'] for t in plan['tasks'] if t['size'] == m
                                and (sweep_root / t['id'] / 'fit/metrics.json').exists()
                                and read(sweep_root / t['id'] / 'fit/metrics.json')['hit_max_epochs']])


class Curve:
    """CE as a function of real sample size, linear in log m; monotone (more data never hurts)."""

    def __init__(self, sizes, nll):
        self.log_m = np.log(np.asarray(sizes, dtype=float))
        self.nll = np.minimum.accumulate(np.asarray(nll, dtype=float))

    def ce(self, m):
        m = np.asarray(m, dtype=float)
        value = np.interp(np.log(m), self.log_m, self.nll)
        return np.where((np.log(m) < self.log_m[0] - 1e-9) | (np.log(m) > self.log_m[-1] + 1e-9), np.nan, value)

    def size(self, nll):
        nll = np.asarray(nll, dtype=float)
        x, y = self.nll[::-1], self.log_m[::-1]
        x, keep = np.unique(x, return_index=True)  # strictly increasing for interpolation
        value = np.exp(np.interp(nll, x, y[keep]))
        return np.where((nll < x[0] - 1e-9) | (nll > x[-1] + 1e-9), np.nan, value)


def report_sweep(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    curve = sweep_curve(root)
    if not curve['sizes']:
        raise SystemExit('No sweep fit has finished yet.')
    sizes, test = np.asarray(curve['sizes']), np.asarray(curve['test_nll'])
    gaps, suggestion = {}, None
    for m in sizes:
        if 2 * m in sizes:
            gaps[int(m)] = float(test[sizes == m][0] - test[sizes == 2 * m][0])
    usable = [m for m, gap in gaps.items() if gap >= .1 and .75 * m >= sizes[0] - 1e-9 and 3 * m <= sizes[-1]]
    suggestion = max(usable) if usable else None
    write(Path(root) / 'curve.json', dict(curve, gaps_to_double=gaps, suggested_stories=suggestion))
    with plt.rc_context({'font.family': 'serif', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False}):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(sizes, test, marker='o', color=COLORS['cumulative'], label='test')
        ax.plot(sizes, curve['validation_nll'], marker='s', linestyle='--', color='#999999', label='validation')
        for m, value, e in zip(sizes, test, curve['best_epochs']):
            ax.annotate(f'E={",".join(map(str, e))}', (m, value), textcoords='offset points', xytext=(4, 4), fontsize=7)
        ax.set_xscale('log')
        ax.set_xlabel('Real stories m (fit from scratch, early-stopped)')
        ax.set_ylabel('Cross-entropy (nats/token)')
        ax.set_title('TinyStories learning curve (cumulative-real reference)', fontsize=10)
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(Path(root) / 'learning_curve.png', dpi=250, facecolor='white')
        plt.close(fig)
    print(f'{"m":>8} {"test NLL":>9} {"best epoch":>11}')
    for m, value, e in zip(sizes, test, curve['best_epochs']):
        print(f'{m:>8} {value:>9.4f} {",".join(map(str, e)):>11}')
    print('CE(m) - CE(2m): ' + ', '.join(f'm={m}: {g:.3f}' for m, g in gaps.items()))
    if curve['hit_max_epochs']:
        print(f'WARNING: sizes {curve["hit_max_epochs"]} reached max_epochs; raise max_epochs and rerun those.')
    print(f'Suggested N (largest m with CE(m)-CE(2m) >= 0.1, 0.75m and 3m inside the sweep): {suggestion}')
    print(f'Figure: {Path(root) / "learning_curve.png"}')


def recursion_records(root, plan):
    """{task id: [metrics per finished generation]}, generation 0 shared from the initial fit."""
    records = {}
    for task in plan['tasks']:
        rows = sorted((Path(root) / task['id']).glob('g[0-9][0-9]/metrics.json'))
        records[task['id']] = [read(p) for p in rows]
    return records


def describe(c, task):
    """Legend label, colour key and the lambda the theory should use (None: no theory line)."""
    if task['method'] == 'unregularized':
        return 'Mixed unregularized', 0.0
    if task['method'] == 'fresh_reset':
        return 'Fresh-only reset', None
    v = variant(c, task['variant'])
    extras = ['warm start'] if v.get('init', 'scratch') == 'warm' else []
    if v['anchor_factor']:
        extras.append(f'+{v["anchor_factor"]:g}N KL contexts')
    if v['epoch_factor'] != 1:
        extras.append(f'{v["epoch_factor"]:g}x epochs')
    if 'learning_rate' in v or v.get('lr_decay', 'constant') != 'constant':
        extras.append(f'lr {v.get("learning_rate", c["learning_rate"]):g} {v.get("lr_decay", "constant")}')
    if v.get('matched_masks'):
        extras.append('matched dropout masks')
    if 'anchor_temperature' in v:
        extras.append(f'anchor temperature {v["anchor_temperature"]:g}')
    if 'weight_decay' in v:
        extras.append(f'wd {v["weight_decay"]:g}')
    if v.get('carry_optimizer'):
        extras.append('AdamW state carried')
    if 'null_step_tolerance' in v:
        extras.append('null steps skipped')
    if v.get('batch') == 'cumulative':   # theory key 'archive': m_eff/N = 1 + n f, every real story kept
        extras.append('early stopping' if v.get('early_stop') else 'fixed epochs')
        return f'All real data so far, no anchor ({", ".join(extras)})', 'archive'
    if v.get('strength_factor', 1) != 1:
        extras.append(f'anchor strength x{v["strength_factor"]:g}')
    if v.get('anchor_space', 'kl') != 'kl':
        extras.append({'ewc': 'EWC weight-space anchor (diagonal Fisher)', 'l2': 'L2 weight-space anchor (mean Fisher)'}[v['anchor_space']])
    if 'shrink_perturb' in v:
        extras.append(f'shrink {v["shrink_perturb"][0]:g}, perturb {v["shrink_perturb"][1]:g}')
    if v.get('batch') == 'fresh':
        extras.append('fresh rows only')
    if 'fresh_count' in v:     # a batch of its own size: the m_eff/N = 1 + ... lines do not apply
        extras.append(f'{v["fresh_count"]:,} fresh stories per generation')
        return rf'KL $\lambda={v["lambda"]:g}$ ({", ".join(extras)})', None
    if v.get('anchor_previous_real'):
        extras.append('previous real stories as KL contexts')
    if v.get('schedule') == 'growing_fresh':
        return r'KL growing $\lambda_n=(1+nf)/f-1$' + (f' ({", ".join(extras)})' if extras else ''), 'archive'
    if v.get('schedule') == 'growing':
        return r'KL growing $\lambda_n=(1+nf^2)/f-1$' + (f' ({", ".join(extras)})' if extras else ''), 'growing'
    if not v['fresh'] or not v['ce']:
        name = 'Distill only (no fresh data, KL only)' if not v['fresh'] and not v['ce'] else f'KL variant {v["name"]}'
        return name + (f' ({", ".join(extras)})' if extras else ''), None
    return rf'KL $\lambda={v["lambda"]:g}$' + (f' ({", ".join(extras)})' if extras else ''), v['lambda']


def stack_seeds(runs):
    """Per-seed test-NLL curves of unequal length (a seed still running has fewer generations) as one array padded
    with NaN, so each generation is averaged over the seeds that reached it rather than cut to the shortest seed."""
    scores = np.full((len(runs), max(len(r) for r in runs)), np.nan)
    for i, r in enumerate(runs):
        scores[i, :len(r)] = r
    return scores


def report_recursion(root, c, plan, dest=None):
    """Figures and summary of a recursion run, written to `dest` (default: the run directory)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(root)
    dest = Path(dest) if dest is not None else root
    dest.mkdir(parents=True, exist_ok=True)
    records = recursion_records(root, plan)
    f, n_max, N = c['fresh_fraction'], c['generations'], c['stories']
    curve_data = sweep_curve(plan['sweep'])
    curve = Curve(curve_data['sizes'], curve_data['test_nll'])
    groups = {}  # name -> (theory lambda, [per-seed curves])
    for task in plan['tasks']:
        if task['method'] == 'initial':
            continue
        if task['method'] == 'kl' and set(variant(c, task['variant'])) - VARIANT_KEYS:
            # A learner planned with options this code no longer has (removed in the cleanup): not drawn.
            print(f'Note: {task["id"]} uses options this code no longer supports '
                  f'({sorted(set(variant(c, task["variant"])) - VARIANT_KEYS)}); left out of the report.')
            continue
        initial = records[f'initial_s{task["seed"]}']
        if not initial:
            continue
        name, lam = describe(c, task)
        values = [initial[0]['test_nll']] + [r['test_nll'] for r in records[task['id']]]
        key = task.get('variant', task['method'])
        groups.setdefault(key, (lam, task, [], name if task['method'] != 'kl' else f'{name} [{key}]'))[2].append(values)
    if not groups:
        raise SystemExit('Generation 0 has not finished yet.')
    x = np.arange(n_max + 1)
    # Copying loss tau2_n from each distillation control: per-generation rise of N / m_eff (own gen 0 = 1).
    copy_loss = {}
    for lam, task, runs, name in groups.values():
        if task['method'] == 'kl' and not variant(c, task['variant'])['fresh']:
            meff = curve.size(np.nanmean(stack_seeds(runs), 0))
            finite = np.flatnonzero(np.isnan(meff))
            meff = meff[:finite[0] if len(finite) else len(meff)]  # stop where the control leaves the sweep range
            if len(meff) > 1:
                copy_loss[task['variant']] = measure_copy_loss(meff)['per_generation']
            else:
                print(f'Note: control {task["variant"]} is outside the sweep range; no copy-loss prediction.')
    gen0 = float(np.mean([records[f'initial_s{s}'][0]['test_nll'] for s in c['seeds'] if records[f'initial_s{s}']]))
    summary = dict(config=c, sweep=plan['sweep'], generation0_test_nll=gen0, sweep_ce_at_N=float(curve.ce(N)),
                   methods={})
    palette = ['#6654A3', '#B0479A', '#2E8B57', '#C08A1E', '#555555', '#8C564B', '#17BECF', '#7F7F7F']
    style = {'font.family': 'serif', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        cumulative = N * (1 + f * x)
        axes[0].plot(x, curve.ce(cumulative), color=COLORS['cumulative'], linestyle='--', marker='s', markersize=3,
                     label='Cumulative real at $M_n$ (sweep)')
        axes[1].plot(x, cumulative / N, color=COLORS['cumulative'], linestyle='--', marker='s', markersize=3)
        theory_drawn, index = set(), 0
        for lam, task, runs, name in groups.values():
            scores = stack_seeds(runs)
            length, count = scores.shape[1], (~np.isnan(scores)).sum(0)
            mean = np.nanmean(scores, 0)
            if task['method'] != 'kl':
                color = COLORS[task['method']]
            else:
                color, index = palette[index % len(palette)], index + 1
            line = '--' if task['method'] == 'fresh_reset' or lam is None else '-'
            axes[0].plot(x[:length], mean, color=color, linestyle=line, marker='o', markersize=3, linewidth=1.8,
                         label=f'{name} [{len(scores)} seed{"s" if len(scores) > 1 else ""}]')
            se = None
            if len(scores) > 1:
                spread = np.array([np.std(col[~np.isnan(col)], ddof=1) if k > 1 else np.nan
                                   for col, k in zip(scores.T, count)])
                se = spread / np.sqrt(count)
                axes[0].fill_between(x[:length], mean - se, mean + se, color=color, alpha=.13)
            measured = curve.size(mean) / N
            axes[1].plot(x[:length], measured, color=color, linestyle=line, marker='o', markersize=3, linewidth=1.8)
            entry = dict(seeds=len(scores), seeds_per_generation=count.tolist(), test_nll=mean.tolist(),
                         standard_error=None if se is None else [None if np.isnan(v) else float(v) for v in se],
                         measured_meff_over_N=[None if np.isnan(v) else float(v) for v in measured])
            if lam is not None:
                theory = np.array([growing_meff(f, n) if lam == 'growing' else 1 + n * f if lam == 'archive'
                                   else theory_meff(f, lam, n) for n in x])
                predicted = curve.ce(theory * N)
                if lam not in theory_drawn:
                    theory_drawn.add(lam)
                    tcolor = COLORS['unregularized'] if lam == 0 else '#444444'
                    tname = dict(growing='growing', archive='all real data').get(lam) or rf'$\lambda={lam:g}$'
                    axes[0].plot(x, predicted, color=tcolor, linestyle=':', linewidth=1.3)
                    axes[1].plot(x, theory, color=tcolor, linestyle=':', linewidth=1.3)
                    axes[1].annotate(f'theory {tname}', (x[-1], theory[-1]), fontsize=7,
                                     textcoords='offset points', xytext=(3, 0), color=tcolor)
                entry.update(theory_meff_over_N=theory.tolist(),
                             predicted_test_nll=[None if np.isnan(v) else float(v) for v in predicted])
                control = variant(c, task['variant']).get('control') if task['method'] == 'kl' else None
                if control in copy_loss:
                    count = len(copy_loss[control])
                    schedule = [(1 + n * f * f) / f - 1 for n in range(1, count + 1)] if lam == 'growing' else lam
                    lossy = np.asarray(lossy_meff(f, schedule, copy_loss[control]))
                    steps = np.arange(len(lossy))
                    axes[0].plot(steps, curve.ce(lossy * N), color=color, linestyle='-.', linewidth=1.2)
                    axes[1].plot(steps, lossy, color=color, linestyle='-.', linewidth=1.2)
                    entry.update(control=control, copy_loss=copy_loss[control], lossy_meff_over_N=lossy.tolist(),
                                 lossy_predicted_test_nll=[None if np.isnan(v) else float(v)
                                                           for v in curve.ce(lossy * N)])
            summary['methods'][name] = entry
        axes[0].axhline(gen0, color=COLORS['initial'], linestyle=':', label='Generation 0')
        axes[1].axhline(1, color=COLORS['initial'], linestyle=':')
        axes[0].set_ylabel('Test cross-entropy (nats/token)')
        axes[1].set_ylabel('Effective sample size / N')
        axes[0].plot([], [], color='#444444', linestyle=':', label='Theory, exact copy, each fit at its optimum')
        if copy_loss:
            axes[0].plot([], [], color='#444444', linestyle='-.', label='Theory + measured copy loss')
        for ax in axes:
            ax.set_xlabel('Generation $n$')
            ax.set_xticks(x)
            ax.grid(alpha=.18)
        handles, labels = axes[0].get_legend_handles_labels()
        columns = 2 if max(len(label) for label in labels) > 70 else 3
        fig.legend(handles, labels, loc='lower center', ncol=columns, frameon=False, fontsize=8)
        count = len(c['seeds'])
        warm = any(v.get('init', 'scratch') == 'warm' for v in c['variants'])
        start = 'warm-start variants marked, others reset' if warm else 'reset each generation'
        fig.suptitle(f'TinyStories recursion | ~9M GPT, {start}, base fit {c["epochs"]} epochs\n'
                     f'N = {N:,}, {100 * f:g}% fresh ({fresh_count(c):,}) | up to {count} seeds, bands = ±1 SE',
                     fontsize=10.5)
        rows_needed = int(np.ceil((len(groups) + 3) / columns))
        fig.tight_layout(rect=(0, .045 * rows_needed + .04, 1, .92))
        fig.savefig(dest / 'comparison.png', dpi=250, facecolor='white')
        plt.close(fig)

        # Per-epoch validation curves for the first seed: were fits trained long enough?
        shown = [t for t in plan['tasks'] if t['seed'] == c['seeds'][0]]
        columns = min(4, len(shown))
        lines = int(np.ceil(len(shown) / columns))
        fig, grid = plt.subplots(lines, columns, figsize=(3.4 * columns, 2.8 * lines), sharey=True, squeeze=False)
        for ax in grid.flat[len(shown):]:
            ax.axis('off')
        for ax, task in zip(grid.flat, shown):
            for row in records[task['id']]:
                ax.plot([h['epoch'] for h in row['history']], [h['validation_nll'] for h in row['history']],
                        marker='.', markersize=3, label=f'g{row["generation"]}')
            ax.set_title(task['id'], fontsize=9)
            ax.set_xlabel('Epoch')
            ax.grid(alpha=.2)
            ax.legend(fontsize=6, frameon=False)
        for ax in grid[:, 0]:
            ax.set_ylabel('Validation NLL')
        fig.tight_layout()
        fig.savefig(dest / 'training_curves.png', dpi=200, facecolor='white')
        plt.close(fig)
    write(dest / 'summary.json', summary)
    print(f'Generation 0 test NLL {gen0:.4f} (mean over seeds); sweep CE(N) {float(curve.ce(N)):.4f}.')
    fmt = lambda v, w, p: f'{v:>{w}.{p}f}' if v is not None else f'{"-":>{w}}'
    for name, entry in summary['methods'].items():
        print(f'\n{name} ({entry["seeds"]} seed(s))')
        if 'control' in entry:
            print(f'copy loss from {entry["control"]}: ' + ', '.join(f'{t:.3f}' for t in entry['copy_loss']))
        print(f'{"n":>3} {"seeds":>5} {"test NLL":>9} {"+-SE":>6} {"pred NLL":>9} {"m_eff/N":>8} {"theory":>7} {"+copy":>7}')
        pick = lambda key, n: (entry.get(key) or [])[n] if n < len(entry.get(key) or []) else None
        for n, value in enumerate(entry['test_nll']):
            se = entry['standard_error'][n] if entry['standard_error'] else None
            print(f'{n:>3} {entry["seeds_per_generation"][n]:>5} {value:>9.4f} {fmt(se, 6, 3)} {fmt(pick("predicted_test_nll", n), 9, 4)} '
                  f'{fmt(entry["measured_meff_over_N"][n], 8, 2)} {fmt(pick("theory_meff_over_N", n), 7, 2)} '
                  f'{fmt(pick("lossy_meff_over_N", n), 7, 2)}')
    for task in plan['tasks']:
        if task['seed'] != c['seeds'][0]:
            continue
        for row in records[task['id']]:
            d = row.get('diagnostics') or {}
            parts = [f'{task["id"]} g{row["generation"]}:']
            if 'train_nll_reference_rows' in d and 'train_nll_recursive_rows' in d:
                parts.append(f'train NLL reference/recursive {d["train_nll_reference_rows"]:.3f}/'
                             f'{d["train_nll_recursive_rows"]:.3f};')
            elif 'train_nll_reference_rows' in d:
                parts.append(f'train NLL reference {d["train_nll_reference_rows"]:.3f};')
            if 'synthetic_stories' in d:
                s = d['synthetic_stories']
                parts.append(f'synthetic tokens {s["mean_tokens"]:.0f}, distinct 4-grams {s["distinct_4gram_ratio"]:.3f};')
            if 'best_epoch' in d:
                parts.append(f'best epoch {d["best_epoch"]};')
            last = row['history'][-1] if row.get('history') else {}
            if 'validation_kl_to_previous' in last:
                parts.append(f'final validation KL to previous {last["validation_kl_to_previous"]:.4f}')
            if len(parts) > 1:
                print(' '.join(parts))
    print(f'\nFigures: {dest / "comparison.png"}, {dest / "training_curves.png"}')


def main():
    """Redraw a finished or running recursion run with this (current) code into OUT/current_report/.

    `experiment plot` must run from the frozen copy in OUT/code, so plotting fixes made after a run was planned never
    reach it. This entry point skips that check and writes to a separate folder, so the frozen copy's own figures,
    the run's tasks and any jobs still running are untouched:
        python -m language_model.tinystory_v2.analysis --out OUT
    """
    import argparse
    from .common import config
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    root = parser.parse_args().out.expanduser().resolve()
    plan = read(root / 'tasks.json')
    if plan['stage'] != 'recursion' or plan.get('sweep') is None:
        raise SystemExit('Only recursion runs planned with a sweep can be redrawn here.')
    report_recursion(root, config(root / 'config.json'), plan, dest=root / 'current_report')


if __name__ == '__main__':
    main()

