"""CSV output helpers for experiment summaries."""

import csv

from util.stats import summarize

def write_csv(path, n, columns):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", *columns.keys()])
        for i in range(len(n)):
            writer.writerow([int(n[i]), *(f"{v[i]:.6g}" for v in columns.values())])


def write_long_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def summary_rows(variant, label_mode, label_method, n, x, metric):
    st = summarize(x)
    return [dict(variant=variant, regime=label_mode, method=label_method, metric=metric, n=int(n[i]),
                 **{k: float(st[k][i]) for k in ("mean", "se", "median", "q25", "q75")})
            for i in range(len(n))]

