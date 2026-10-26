"""Figure helpers shared by the two parametric experiment packages."""
import json
from pathlib import Path
import numpy as np
from .io import unpack
from .stats import mean_se, csv_write

STYLES = {'fresh_only': ('N fresh real observations each round', '#777777', '--'),
          'mixed_unregularized': ('Mixed batch: unregularized', '#2779bd', '-'),
          'method2': ('Mixed batch: Method 2, constant KL', '#00845a', '-')}


class Figures:
    def __init__(self, root, cases, single=False):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        self.plt = plt
        self.root = Path(root)
        self.data, self.meta = {}, {}
        for case in cases:
            folder = self.root if single else self.root/case
            with np.load(folder/'trajectories.npz') as z: self.data[case] = unpack(z)
            self.meta[case] = json.loads((folder/'run.json').read_text())
        first = self.meta[cases[0]]['signature']
        self.config = first['config']; self.reps = first['trajectories']
        self.n = np.arange(self.config['rounds']+1)
        plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})

    def draw(self, ax, case, metric, log=False):
        for method, (label, color, line) in STYLES.items():
            if method == 'method2': label += f' (λ={self.meta[case]["strength"]:g})'
            mean, se = mean_se(self.data[case][method][metric])
            ax.plot(self.n, mean, color=color, ls=line, label=label, lw=2)
            ax.fill_between(self.n, np.maximum(1e-12 if log else 0, mean-se),
                            mean+se, color=color, alpha=.12)
        ax.set_xlabel('generation n (0 = shared real-data initialization)')
        ax.grid(alpha=.2)
        if log: ax.set_yscale('log')

    def finish(self, fig, title, name):
        c = self.config
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=9)
        fig.suptitle(title + f'\nN={c["batch"]}, fresh z={c["fresh"]}, synthetic y={c["batch"]-c["fresh"]}; '
                     f'{self.reps} independent test trajectories; bands = ±1 SE', fontsize=12)
        fig.tight_layout(rect=(0, .09, 1, .94))
        fig.savefig(self.root/name, dpi=170)
        self.plt.close(fig)

    def tables(self, risk):
        curves, summary, paired = [], [], []
        for case, methods in self.data.items():
            for method, result in methods.items():
                for metric, array in result.items():
                    if array.ndim != 2: continue
                    mean, se = mean_se(array)
                    for generation in self.n:
                        row = dict(case=case, method=method, metric=metric, generation=int(generation),
                                   mean=float(mean[generation]), se=float(se[generation]))
                        curves.append(row)
                        if generation == self.n[-1]: summary.append(row)
            for baseline in ('fresh_only', 'mixed_unregularized'):
                diff = methods['method2'][risk][:, -1]-methods[baseline][risk][:, -1]
                mean, se = mean_se(diff)
                paired.append(dict(case=case, comparator=baseline, difference=float(mean), se=float(se),
                                   lower_95=float(mean-1.96*se), upper_95=float(mean+1.96*se)))
        csv_write(self.root/'curves.csv', curves)
        csv_write(self.root/'summary.csv', summary)
        csv_write(self.root/'paired.csv', paired)
