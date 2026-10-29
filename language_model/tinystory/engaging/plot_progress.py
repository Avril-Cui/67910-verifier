import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description='Plot finished TinyStories procedures without waiting for others.')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    root = args.out.expanduser().resolve()
    frozen = root / 'code'
    if not (frozen / 'language_model/tinystory/common.py').is_file():
        raise SystemExit(f'Missing frozen training code: {frozen}')
    sys.path.insert(0, str(frozen))
    from language_model.tinystory.common import completed, config, digest, read, source_hash, tasks, write

    # Use the run's own code/config, not the current development version.
    c, plan = config(root / 'config.json'), read(root / 'tasks.json')
    manifest = read(Path(plan['data']) / 'manifest.json')
    if (plan['config_hash'] != digest(c) or plan['source_hash'] != source_hash()
            or plan['data_signature'] != digest(manifest) or plan['tasks'] != tasks(c)):
        raise ValueError('Saved task plan, data or frozen source do not match.')
    initial = []
    for seed in c['seeds']:
        candidates = [t for t in plan['tasks'] if t['method'] == 'initial' and t['seed'] == seed]
        if len(candidates) != 1:
            raise ValueError(f'Missing or duplicate initial task for seed {seed}.')
        initial.append(completed(c, manifest, root, candidates[0])[0]['test_nll'])
    initial = np.asarray(initial)[:, None]
    methods = list(dict.fromkeys(t['method'] for t in plan['tasks'] if t['method'] != 'initial'))
    curves, records, skipped = {}, {}, []
    for method in methods:
        jobs = [next(t for t in plan['tasks'] if t['method'] == method and t['seed'] == seed)
                for seed in c['seeds']]
        if not all((root / job['id'] / 'done.json').exists() for job in jobs):
            skipped.append(method)
            continue
        curves[method] = []
        for job in jobs:
            history = completed(c, manifest, root, job)
            records[job['id']] = history
            curves[method].append([row['test_nll'] for row in history])
        curves[method] = np.asarray(curves[method])
        np.testing.assert_allclose(curves[method][:, :1], initial, rtol=0, atol=1e-7)
    if not curves:
        raise SystemExit('No procedure has finished on every configured seed yet.')

    # Fixed seed sets and full histories keep the comparisons paired.
    styles = {
        'unregularized': ('Mixed unregularized', '#D66545', '-'),
        'kl': (rf'KL anchoring ($\lambda={c["lambda"]:g}$)', '#6654A3', '-'),
        'fresh_reset': ('Fresh-only reset', '#168A80', '--'),
        'real_continual': ('Real-only continual (oracle)', '#B68936', '-.'),
        'cumulative_real': ('Cumulative real', '#407BA7', '--'),
    }
    output = root / 'progress'
    output.mkdir(exist_ok=True)
    summary = dict(interim=bool(skipped), included_methods=list(curves), skipped_methods=skipped,
                   seeds=c['seeds'], config=c, source_hash=source_hash(),
                   data_signature=digest(manifest), records=records, results={})
    style = {'font.family': 'serif', 'font.size': 10,
             'axes.spines.top': False, 'axes.spines.right': False,
             'axes.labelcolor': '#303744', 'xtick.color': '#505866', 'ytick.color': '#505866'}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        x = np.arange(c['generations'] + 1)
        for method, scores in curves.items():
            name, color, line = styles[method]
            for ax, array in zip(axes, (scores, scores - initial)):
                mean = array.mean(0)
                ax.plot(x, mean, color=color, linestyle=line, label=name,
                        marker='o', markersize=3, linewidth=2)
                if len(array) > 1:
                    se = array.std(0, ddof=1) / np.sqrt(len(array))
                    ax.fill_between(x, mean - se, mean + se, color=color, alpha=.14)
            summary['results'][method] = dict(mean_test_nll=scores.mean(0).tolist(),
                mean_test_perplexity=np.exp(scores).mean(0).tolist(),
                paired_change_from_initial=(scores - initial).mean(0).tolist())
        for ax, value in zip(axes, (float(initial.mean()), 0.0)):
            ax.axhline(value, color='#7D8793', linestyle=':', label='Generation 0 (frozen)')
            ax.set_xlabel('Generation $n$')
            ax.set_xticks(x)
            ax.grid(alpha=.18)
        axes[0].set_ylabel('Test cross-entropy (nats/token)')
        axes[1].set_ylabel('Change from generation 0 (lower is better)')
        count = len(c['seeds'])
        uncertainty = 'one paired seed; no uncertainty estimate' if count == 1 else f'{count} paired seeds; bands = ±1 SE'
        status = 'Interim results' if skipped else 'Completed results'
        fig.suptitle(f'TinyStories | ~9M GPT | {status}: {len(curves)}/{len(methods)} procedures complete\n'
                     f'N = {c["stories"]:,}; {100 * c["fresh_fraction"]:g}% fresh | {uncertainty}', fontsize=11)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc='lower center', ncol=3 if len(handles) > 4 else 2,
                   frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, .16, 1, .9))
        temporary = output / 'comparison.tmp.png'
        fig.savefig(temporary, dpi=300, bbox_inches='tight', facecolor='white')
        temporary.replace(output / 'comparison.png')
        plt.close(fig)
    write(output / 'summary.json', summary)
    print(f'Included: {", ".join(curves)}')
    print(f'Not finished: {", ".join(skipped) if skipped else "none"}')
    for method, scores in curves.items():
        print(f'{method}: final test NLL={scores[:, -1].mean():.5f}; '
              f'change from generation 0={(scores[:, -1] - initial[:, 0]).mean():+.5f}')
    print(f'PNG: {output / "comparison.png"}')


if __name__ == '__main__':
    main()
