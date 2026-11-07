"""Copy-loss scaling pilot: tau^2 across KL contexts K, epochs E and model size P, plus the plateau gate.

    python -m language_model.tinystory_v2.scaling --runs RUN_DIR ... \
        --summaries reports/tinystory_overnight_summary.json reports/tinystory_predict_summary.json \
        --chains reports/tinystory_long_summary.json reports/tinystory_growing_summary.json \
        --holdout cpK2E4 --out OUT

Copy-only controls (fresh=false, ce=false) come from finished recursion directories (`--runs`) or from saved
`summary.json` files (`--summaries`, so older controls count without their run directories). A cell is
(P, K, E): K = 1 + anchor_factor total KL contexts in units of N, E = epoch_factor in units of the sweep's E*.
tau^2 is in units of N / m_eff relative to generation 0, as in `common.lossy_meff`.

Gate: each anchored chain in `--chains` is predicted with no fitted parameters from (i) every control with the
same (P, K, E), its per-generation tau^2 extended with its steady value, and (ii) teacher-state probes
(variants with `teacher`) that copied that chain's own checkpoints.
"""
import argparse
import re
from pathlib import Path

import numpy as np

from .analysis import Curve, describe, recursion_records, sweep_curve
from .common import copy_loss, lossy_meff, plateau_meff, read, variant, write


def finite(value):
    """JSON-safe number: None for NaN (a value outside the sweep's range)."""
    return None if value is None or not np.isfinite(value) else float(value)


def parameters(c):
    """Parameter count of model.GPT (tied embeddings), without building it."""
    d, layers = c['width'], c['layers']
    return c['vocab_size'] * d + c['length'] * d + layers * (12 * d * d + 13 * d) + 2 * d


def cell(c, v):
    return dict(P=parameters(c), K=1 + v['anchor_factor'], E=v['epoch_factor'],
                epochs=max(1, round(c['epochs'] * v['epoch_factor'])))


def is_control(v):
    return not v['fresh'] and not v['ce'] and not v.get('teacher')


def label_key(label):
    found = re.search(r'\[([A-Za-z0-9_]+)\]$', label)
    return found.group(1) if found else None


def from_summary(path):
    """Controls and anchored chains saved by analysis.report_recursion."""
    summary = read(path)
    c = summary['config']
    controls, chains = [], []
    # Older summaries label KL variants without the trailing [name]; match those by their describe() text.
    plain = {describe(c, dict(method='kl', variant=v['name']))[0]: v['name'] for v in c['variants']}
    for label, entry in summary['methods'].items():
        key = label_key(label) or plain.get(label)
        if key is None or not any(v['name'] == key for v in c['variants']):
            continue
        v = variant(c, key)
        meff = entry['measured_meff_over_N']
        record = dict(name=key, source=str(path), seeds=entry['seeds'], meff=meff, **cell(c, v))
        if is_control(v):
            controls.append(record)
        elif v['fresh'] and not v.get('teacher'):
            chains.append(dict(record, f=c['fresh_fraction'], schedule=v.get('schedule', 'constant'),
                               lam=v.get('lambda'), standard_error=entry.get('standard_error')))
    return controls, chains


def from_run(root):
    """Controls (mean over seeds of test NLL, converted with the run's sweep curve) and teacher probes."""
    root = Path(root)
    c, plan = read(root / 'config.json'), read(root / 'tasks.json')
    data = sweep_curve(plan['sweep'])
    curve = Curve(data['sizes'], data['test_nll'])
    records = recursion_records(root, plan)
    controls, probes, runs = [], [], {}
    for task in plan['tasks']:
        if task['method'] != 'kl' or not records[task['id']] or not records[f'initial_s{task["seed"]}']:
            continue
        v = variant(c, task['variant'])
        if v['fresh'] or v['ce']:
            continue
        initial = records[f'initial_s{task["seed"]}'][0]['test_nll']
        runs.setdefault(v['name'], []).append(([initial] + [r['test_nll'] for r in records[task['id']]],
                                               records[task['id']]))
    for name, found in runs.items():
        v = variant(c, name)
        info = dict(name=name, source=str(root), seeds=len(found), **cell(c, v))
        tokens = [r.get('student_tokens') for _, rows in found for r in rows]
        if all(t is not None for t in tokens):
            info['student_tokens_per_generation'] = float(np.mean(tokens))
            info['flops_per_generation'] = float(8 * info['P'] * np.mean(tokens))  # student 6P + teacher 2P
        if v.get('teacher'):
            m0 = curve.size(np.mean([nll[0] for nll, _ in found]))
            teacher = curve.size(np.mean([rows[0]['diagnostics']['teacher_test_nll'] for _, rows in found]))
            student = curve.size(np.mean([nll[1] for nll, _ in found]))
            path = Path(v['teacher'])
            chain, generation = path.parent.parent.name, int(path.parent.name.lstrip('g'))
            probes.append(dict(info, chain=chain.rsplit('_s', 1)[0], teacher_generation=generation,
                               teacher_meff=finite(teacher / c['stories']), student_meff=finite(student / c['stories']),
                               tau2=finite(m0 / student - m0 / teacher)))
        else:
            length = min(len(nll) for nll, _ in found)
            meff = curve.size(np.mean([nll[:length] for nll, _ in found], 0)) / c['stories']
            controls.append(dict(info, meff=[finite(m) for m in meff]))
    return controls, probes


def measure(control):
    meff = np.asarray([np.nan if m is None else m for m in control['meff']], dtype=float)
    stop = np.flatnonzero(np.isnan(meff))
    meff = meff[:stop[0] if len(stop) else len(meff)]  # stop where the control leaves the sweep range
    return dict(control, **copy_loss(meff), generations=len(meff) - 1)


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    total = np.sum((y - y.mean()) ** 2)
    return beta, fitted, (1 - np.sum((y - fitted) ** 2) / total) if total > 0 else np.nan


def design(cells, use_size, compute_only=False):
    columns = [np.ones(len(cells))]
    if compute_only:
        columns.append(np.log([x['K'] * x['E'] for x in cells]))
    else:
        columns += [np.log([x['K'] for x in cells]), np.log([x['E'] for x in cells])]
    if use_size:
        columns.append(np.log([x['P'] for x in cells]))
    return np.column_stack(columns)


def fit_law(cells, holdout):
    """log tau2_ss = c - alpha log K - beta log E (- gamma log P), on cells with a positive steady value."""
    usable = [x for x in cells if x['steady'] is not None and x['steady'] > 0]
    train = [x for x in usable if x['name'] not in holdout]
    test = [x for x in usable if x['name'] in holdout]
    use_size = len({x['P'] for x in train}) > 1
    result = dict(train=[x['name'] for x in train], holdout=[x['name'] for x in test], use_size=use_size)
    if len(train) < design(train[:1], use_size).shape[1] + 1:
        result['note'] = 'Too few cells for a fit.'
        return result
    y = np.log([x['steady'] for x in train])
    beta, fitted, r2 = ols(design(train, use_size), y)
    names = ['log_A', 'minus_alpha_K', 'minus_beta_E'] + (['minus_gamma_P'] if use_size else [])
    result.update(coefficients=dict(zip(names, beta.tolist())), r2=float(r2),
                  alpha_K=float(-beta[1]), beta_E=float(-beta[2]), gamma_P=float(-beta[3]) if use_size else None)
    # Residuals against the per-cell measurement noise (delta method: SE of log tau2 = SE / tau2).
    result['residuals'] = {x['name']: dict(log_residual=float(r), noise=None if not x['steady_se'] else
                                           float(x['steady_se'] / x['steady']))
                           for x, r in zip(train, y - fitted)}
    _, _, r2_compute = ols(design(train, use_size, compute_only=True), y)
    result['r2_compute_only'] = float(r2_compute)
    result['predictions'] = {x['name']: dict(measured=x['steady'], predicted=float(np.exp(design([x], use_size) @ beta)[0]),
                                             relative_error=float(np.exp(design([x], use_size) @ beta)[0] / x['steady'] - 1))
                             for x in test}
    return result


def floor_check(cells):
    """For each (P, E) with >= 3 context levels: does tau2 = floor + A K^-alpha beat a pure power law?"""
    out = []
    for P, E in sorted({(x['P'], x['E']) for x in cells}):
        group = sorted([x for x in cells if (x['P'], x['E']) == (P, E) and x['steady'] and x['steady'] > 0],
                       key=lambda x: x['K'])
        if len({x['K'] for x in group}) < 3:
            continue
        K, tau = np.log([x['K'] for x in group]), np.array([x['steady'] for x in group])
        best = None
        for floor in np.linspace(0, .95 * tau.min(), 96):
            beta, fitted, _ = ols(np.column_stack([np.ones(len(K)), K]), np.log(tau - floor))
            sse = float(np.sum((np.exp(fitted) + floor - tau) ** 2))
            if best is None or sse < best['sse']:
                best = dict(floor=float(floor), alpha=float(-beta[1]), sse=sse)
            if floor == 0:
                pure = sse
        out.append(dict(P=P, E=E, K=[x['K'] for x in group], tau2=tau.tolist(), pure_power_sse=pure, **best))
    return out


def schedule(chain, generations):
    if chain['schedule'] == 'growing':
        f = chain['f']
        return [(1 + n * f * f) / f - 1 for n in range(1, generations + 1)]
    return chain['lam']


def gate(chains, controls, probes, plateau_from):
    out = []
    for chain in chains:
        n = len(chain['meff']) - 1
        measured = np.asarray([np.nan if m is None else m for m in chain['meff']], dtype=float)
        sources = []
        for control in controls:
            if (control['P'], control['K'], control['E']) != (chain['P'], chain['K'], chain['E']):
                continue
            per = list(control['per_generation'])
            fill = control['steady'] if control['steady'] is not None else per[-1]
            sources.append((f'control {control["name"]} ({control["generations"]} gens)', per[:n] + [fill] * (n - len(per))))
        mine = sorted([p for p in probes if p['chain'] == chain['name'] and p['tau2'] is not None],
                      key=lambda p: p['teacher_generation'])
        base = [x for x in controls if (x['P'], x['K'], x['E']) == (chain['P'], chain['K'], chain['E'])]
        if mine and base:
            # tau2 for the step out of generation g, interpolated in g; generation 1 copies the real-data fit,
            # so it keeps the matched control's first value.
            g = [p['teacher_generation'] for p in mine]
            tau = [p['tau2'] for p in mine]
            per = [base[0]['first']] + [float(np.interp(k - 1, g, tau)) for k in range(2, n + 1)]
            sources.append((f'probes at chain teachers g{",".join(map(str, g))}', per))
        predictions = []
        for name, per in sources:
            predicted = np.asarray(lossy_meff(chain['f'], schedule(chain, n), per)) * measured[0]
            window = slice(plateau_from, n + 1)
            entry = dict(source=name, copy_loss=per, predicted_meff=[finite(m) for m in predicted],
                         max_abs_error=finite(np.nanmax(np.abs(predicted - measured))))
            if n >= plateau_from:
                entry.update(plateau_measured=finite(np.nanmean(measured[window])),
                             plateau_predicted=float(np.mean(predicted[window])))
                entry['plateau_error'] = finite(entry['plateau_predicted'] - (entry['plateau_measured'] or np.nan))
            if chain['schedule'] == 'constant' and per:
                entry['fixed_point_meff'] = float(plateau_meff(chain['f'], chain['lam'], per[-1]) * measured[0])
            predictions.append(entry)
        out.append(dict(chain=chain['name'], source=chain['source'], measured_meff=[finite(m) for m in measured],
                        predictions=predictions))
    return out


def figures(cells, result, gates, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    good = [x for x in cells if x['steady'] is not None and x['steady'] > 0]
    sizes = sorted({x['P'] for x in good})
    markers = dict(zip(sizes, 'osD^v'))
    style = {'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, along, other in ((axes[0], 'K', 'E'), (axes[1], 'E', 'K')):
            for (P, level) in sorted({(x['P'], x[other]) for x in good}):
                group = sorted([x for x in good if (x['P'], x[other]) == (P, level)], key=lambda x: x[along])
                ax.errorbar([x[along] for x in group], [x['steady'] for x in group],
                            yerr=[x['steady_se'] or 0 for x in group], marker=markers[P], capsize=2,
                            label=f'{other}={level:g}, P={P / 1e6:.0f}M')
                for x in group:
                    if x['name'] in result.get('holdout', []):
                        ax.scatter(x[along], x['steady'], s=90, facecolors='none', edgecolors='k', zorder=5)
            ax.set_xscale('log', base=2)
            ax.set_yscale('log')
            ax.set_xlabel({'K': 'KL contexts K / N', 'E': 'Epochs / E*'}[along])
            ax.legend(frameon=False, fontsize=7)
        axes[0].set_ylabel(r'Steady copy loss $\tau^2$ (N/$m_\mathrm{eff}$ per generation)')
        for x in good:
            axes[2].scatter(x['K'] * x['epochs'] * x['P'], x['steady'], marker=markers[x['P']], color='#6654A3')
            axes[2].annotate(x['name'], (x['K'] * x['epochs'] * x['P'], x['steady']), fontsize=6,
                             textcoords='offset points', xytext=(3, 2))
        axes[2].set_xscale('log')
        axes[2].set_yscale('log')
        axes[2].set_xlabel('Compute index K x epochs x P')
        if 'r2' in result:
            text = (rf'fit: $\alpha_K$={result["alpha_K"]:.2f}, $\beta_E$={result["beta_E"]:.2f}'
                    + (rf', $\gamma_P$={result["gamma_P"]:.2f}' if result['gamma_P'] is not None else '')
                    + f'\nR2={result["r2"]:.3f} (compute-only {result["r2_compute_only"]:.3f})')
            axes[2].set_title(text, fontsize=8)
        for ax in axes:
            ax.grid(alpha=.2, which='both')
        fig.tight_layout()
        fig.savefig(out / 'scaling.png', dpi=220, facecolor='white')
        plt.close(fig)
        if gates:
            fig, axes = plt.subplots(1, len(gates), figsize=(5.5 * len(gates), 4), squeeze=False)
            for ax, g in zip(axes[0], gates):
                nan = lambda values: np.array([np.nan if v is None else v for v in values], dtype=float)
                x = np.arange(len(g['measured_meff']))
                ax.plot(x, nan(g['measured_meff']), 'k-o', markersize=3, label='measured')
                for p in g['predictions']:
                    ax.plot(x, nan(p['predicted_meff']), '-.', label=p['source'])
                ax.set_title(g['chain'], fontsize=9)
                ax.set_xlabel('Generation n')
                ax.set_ylabel(r'$m_\mathrm{eff}/N$')
                ax.grid(alpha=.2)
                ax.legend(frameon=False, fontsize=7)
            fig.tight_layout()
            fig.savefig(out / 'gate.png', dpi=220, facecolor='white')
            plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', nargs='*', default=[], type=Path)
    parser.add_argument('--summaries', nargs='*', default=[], type=Path)
    parser.add_argument('--chains', nargs='*', default=[], type=Path, help='summary.json files with anchored chains')
    parser.add_argument('--holdout', nargs='*', default=[], help='control names excluded from the fit')
    parser.add_argument('--plateau-from', type=int, default=8, help='first generation of the plateau window')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    raw, probes, chains = [], [], []
    for path in args.summaries:
        raw += from_summary(path)[0]
    for path in args.chains:
        chains += from_summary(path)[1]
    for root in args.runs:
        found, more = from_run(root)
        raw, probes = raw + found, probes + more
    cells = [measure(x) for x in raw]
    result = fit_law(cells, set(args.holdout))
    floors = floor_check(cells)
    gates = gate(chains, cells, probes, args.plateau_from)
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'scaling.json', dict(cells=cells, probes=probes, fit=result, floor=floors, gate=gates))
    figures(cells, result, gates, out)

    fmt = lambda v, p=3: '-' if v is None else f'{v:.{p}f}'
    print(f'{"cell":<16} {"P":>6} {"K":>3} {"E":>4} {"gens":>4} {"tau2_1":>7} {"tau2_ss":>8} {"+-SE":>6}  tau2_n')
    for x in sorted(cells, key=lambda x: (x['P'], x['E'], x['K'])):
        print(f'{x["name"]:<16} {x["P"] / 1e6:>5.1f}M {x["K"]:>3g} {x["E"]:>4g} {x["generations"]:>4} '
              f'{fmt(x["first"]):>7} {fmt(x["steady"]):>8} {fmt(x["steady_se"]):>6}  '
              + ' '.join(f'{t:.3f}' for t in x['per_generation']))
    for p in probes:
        print(f'probe {p["name"]}: teacher {p["chain"]} g{p["teacher_generation"]} (m_eff {fmt(p["teacher_meff"])}N) '
              f'-> student {fmt(p["student_meff"])}N, tau2 {fmt(p["tau2"])}')
    if 'r2' in result:
        print(f'\nLaw on {len(result["train"])} cells: tau2 = A K^-{result["alpha_K"]:.3f} E^-{result["beta_E"]:.3f}'
              + (f' P^-{result["gamma_P"]:.3f}' if result['gamma_P'] is not None else '')
              + f'; R2 {result["r2"]:.3f}; compute-only R2 {result["r2_compute_only"]:.3f}')
        for name, r in result['residuals'].items():
            print(f'  {name:<16} log residual {r["log_residual"]:+.3f}  noise {fmt(r["noise"])}')
        for name, p in result['predictions'].items():
            print(f'  held out {name}: predicted {p["predicted"]:.3f}, measured {p["measured"]:.3f} '
                  f'({100 * p["relative_error"]:+.0f}%)')
    else:
        print(f'\n{result.get("note", "No fit.")}')
    for f in floors:
        print(f'Floor check P={f["P"] / 1e6:.1f}M E={f["E"]:g}: best floor {f["floor"]:.3f} (alpha {f["alpha"]:.2f}), '
              f'SSE {f["sse"]:.2e} vs pure power {f["pure_power_sse"]:.2e}')
    for g in gates:
        print(f'\nGate {g["chain"]} ({g["source"]}): measured ' + ' '.join(fmt(m, 2) for m in g['measured_meff']))
        for p in g['predictions']:
            line = f'  {p["source"]}: max |error| {fmt(p["max_abs_error"])}N'
            if 'plateau_error' in p:
                error = '-' if p['plateau_error'] is None else f'{p["plateau_error"]:+.3f}'
                line += (f'; plateau (n >= {args.plateau_from}) predicted {fmt(p["plateau_predicted"])} vs '
                         f'measured {fmt(p["plateau_measured"])} ({error}N)')
            print(line)
    print(f'\nWrote {out / "scaling.json"}, {out / "scaling.png"}' + (f', {out / "gate.png"}' if gates else ''))


if __name__ == '__main__':
    main()
