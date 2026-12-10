"""Second toy: patterns that have to be discovered. A robustness check on curve_fitting/average_only.py.

    python curve_fitting/discovered_patterns.py     # about a minute; writes results/discovered_patterns.json

World: d patterns of strength theta_k = A k^(-beta/2), in no known order. One "story" = theta + unit Gaussian noise
on every pattern. Reference learner on m stories: average, keep pattern k only if |average_k| > t/sqrt(m) (t tuned
for test loss), else store 0. Its error is noise in the kept patterns plus the patterns it did not detect.

Learners without an archive (kept patterns always get the weighted average of teacher and batch, weight w):
  scalar : a pattern the teacher stores as 0 is added when the batch alone detects it (threshold tuned every
           generation) and enters at w * batch mean, as a KL anchor of one strength would have it. With a low
           threshold this stores weak evidence in shrunken form.
  ideal  : a newly detected pattern enters at the batch mean with its own precision (an anchor that is zero where
           the teacher knows nothing).
  frozen : no new patterns.
dense   : keeps every pattern, so its error is pure noise (the Gaussian case).
archive : the reference learner on all stories seen.

What is robust across settings: dense and archive match the theory; ideal and frozen level off. The scalar learner
depends on the spectrum (beta): it starts below the theory and may catch up later. Unlike the language model, the
first update is already inefficient here, so this toy supports the direction of the argument, not its numbers.
"""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--beta', type=float, default=1.6, help='decay of pattern strength (1.6 or 1.9 were used)')
parser.add_argument('--seeds', type=int, default=32)
parser.add_argument('--out', type=Path, default=Path(__file__).parent / 'results/discovered_patterns.json')
args = parser.parse_args()
rng = np.random.default_rng(0)
d, beta, A, N = 50_000, args.beta, 6.0, 10_000
theta = A*np.arange(1, d+1)**(-beta/2)
S = args.seeds                               # independent seeds (own data each)
TGRID = np.concatenate([np.linspace(1.0, 6.0, 41), [np.inf]])

def loss(est):                               # per seed
    return ((est-theta)**2).sum(-1)

def draw(m, seeds=S):
    return theta + rng.standard_normal((seeds, d))/np.sqrt(m)

def best_threshold(candidates, base, scale):
    """candidates: (S,d) values if included; base: (S,d) values if not; pick common t minimising mean loss."""
    best = None
    for t in TGRID:
        est = np.where(np.abs(scale) > t, candidates, base)
        l = loss(est).mean()
        if best is None or l < best[0]:
            best = (l, t, est)
    return best

def reference(m):
    y = draw(m)
    l, t, est = best_threshold(y, np.zeros_like(y), y*np.sqrt(m))
    return est, t

# ---- learning curve and m_eff
sizes = np.array([0.25, 0.375, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48])
curve = []
for m in sizes:
    vals = [loss(reference(m*N)[0]).mean() for _ in range(3)]
    curve.append(np.mean(vals))
curve = np.array(curve)
def meff(l):
    return float(np.exp(np.interp(-l, -curve, np.log(sizes))))
def L(m):
    return float(np.interp(np.log(m), np.log(sizes), curve))
i1, i4 = list(sizes).index(1), list(sizes).index(4)
alpha = -np.log(curve[i4]/curve[i1])/np.log(4)
print('learning curve: loss at N, 2N, 4N =', np.round(curve[[4, 6, 8]], 4), ' exponent N..4N: %.3f' % alpha)

def noise(est):                              # seed-to-seed part and the common part
    mean = est.mean(0)
    v = ((est-mean)**2).sum(-1).mean()*S/(S-1)
    return v, loss(est).mean()-v

def chain(root_est, root_m, b, gens, kind, lam_factor=1.0, weights='theory', record=None):
    """kind: 'scalar' (new patterns enter at w*batch), 'ideal' (per-pattern precision), 'frozen' (no new patterns)."""
    est = root_est.copy()
    kept = est != 0
    prec = np.where(kept, root_m*N, 0.0)     # per-pattern stories of information (used by 'ideal')
    out = [loss(est).mean()]
    m_w = root_m
    for n in range(1, gens+1):
        y = draw(b*N)
        mw = m_w if weights == 'theory' else meff(out[-1])
        w = b/(mw*lam_factor + b)
        if kind == 'ideal':
            avg = np.where(kept, (prec*est + b*N*y)/(prec + b*N), 0.0)
            cand = y
        else:
            avg = np.where(kept, (1-w)*est + w*y, 0.0)
            cand = w*y
        if kind == 'frozen':
            est = avg
        else:
            scale = np.where(kept, 0.0, y*np.sqrt(b*N))       # only patterns the teacher lacks are candidates
            _, t, est = best_threshold(cand, avg, scale)
            new = (~kept) & (np.abs(scale) > t)
            prec = np.where(kept, prec + b*N, np.where(new, b*N, 0.0))
            kept = kept | new
        if kind == 'frozen':
            prec = np.where(kept, prec + b*N, 0.0)
        out.append(loss(est).mean())
        if record is not None:
            record.append(est.copy())
        m_w += b
    return np.array(out), est

results = dict(sizes=sizes.tolist(), curve=curve.tolist(), alpha=float(alpha))
root, t_root = reference(N)
v0, c0 = noise(root)
print('root (N): threshold t=%.2f, kept %.0f patterns, loss %.4f, noise share %.2f' % (t_root, (root != 0).sum(1).mean(), loss(root).mean(), v0/(v0+c0)))

# ---- 1. recursion: theory vs learners
for b, label in ((0.5, 'fresh-only (b=0.5N)'), (0.25, 'mixed-equivalent (b=0.25N)')):
    gens = 20
    theory = 1 + b*np.arange(gens+1)
    row = dict(theory=theory.tolist())
    for kind in ('scalar', 'ideal', 'frozen'):
        rec = []
        ls, _ = chain(root, 1, b, gens, kind, record=rec)
        row[kind] = [meff(x) for x in ls]
        if kind == 'scalar':
            row['scalar_loss'] = ls.tolist()
            row['scalar_noise'] = [float(v0)] + [float(noise(e)[0]) for e in rec]
    # archive: pooled reference at the same total data
    row['archive'] = [meff(loss(reference((1+b*n)*N)[0]).mean()) for n in range(gens+1)]
    # dense learner: keeps everything; its own yardstick is d/m
    dense = draw(N); dl = [loss(dense).mean()]
    for n in range(1, gens+1):
        w = b/(1+(n-1)*b+b); dense = (1-w)*dense + w*draw(b*N); dl.append(loss(dense).mean())
    row['dense'] = [float(d/N/x) for x in dl]
    results[label] = row
    sel = [1, 2, 3, 6, 12, 20]
    print('\n'+label)
    for k in ('theory', 'dense', 'archive', 'ideal', 'scalar', 'frozen'):
        print('  %-8s' % k, ' '.join('%5.2f' % row[k][i] for i in sel))
    m2 = np.array(row['scalar'])**2
    print('  scalar: m^2 increments', np.round(np.diff(m2)[[0, 1, 2, 5, 11, 19]], 3))

# ---- 2. noise accounting on the scalar chain (mixed-equivalent)
row = results['mixed-equivalent (b=0.25N)']
ls, vs = np.array(row['scalar_loss']), np.array(row['scalar_noise'])
n = np.arange(1, 21); w = 0.25/(1+0.25*n)
print('\ngain per generation vs w*noise (scalar chain, b=0.25N)')
for i in (1, 2, 3, 6, 12, 20):
    print('  g%2d: gain %.5f  w*noise %.5f  ratio %.2f   noise share %.2f' % (i, ls[i-1]-ls[i], w[i-1]*vs[i-1], (ls[i-1]-ls[i])/(w[i-1]*vs[i-1]), vs[i]/ls[i]))
results['noise'] = dict(gain=(-np.diff(ls)).tolist(), w=w.tolist(), noise=vs.tolist())

# ---- 3. noise share of real-data models vs chain models at the same loss
print('\nnoise share of models trained on real data:')
ref_share = {}
for m in (1, 2, 3, 4):
    e, _ = reference(m*N); v, c = noise(e); ref_share[m] = (float(v), float(v+c))
    print('  %dN: loss %.4f noise %.4f share %.2f' % (m, v+c, v, v/(v+c)))
results['ref_share'] = ref_share
rec = []
ls6, est6 = chain(root, 1, 0.25, 6, 'scalar', record=rec)
v6, c6 = noise(est6)
print('  chain g6: loss %.4f (m_eff %.2f) noise %.4f share %.2f' % (v6+c6, meff(v6+c6), v6, v6/(v6+c6)))
results['chain6'] = dict(loss=float(v6+c6), noise=float(v6), meff=meff(v6+c6))

# ---- 4. level test: one update from a real-data model and from a chain model of similar loss
print('\nlevel test: gain per fresh story after one update (weight from the measured level)')
ref2, _ = reference(2*N)
lev = {}
for name, start, m0 in (('real-data 2N', ref2, 2.0), ('chain g6', est6, meff(loss(est6).mean())), ('root N', root, 1.0)):
    row = []
    for b in (0.125, 0.25, 0.5, 1.0, 2.0):
        ls1, _ = chain(start, m0, b, 1, 'scalar')
        row.append((meff(ls1[1])-meff(ls1[0]))/b)
    lev[name] = row
    print('  %-13s (start %.2fN):' % (name, m0), ' '.join('%.2f' % x for x in row))
results['level'] = lev

# ---- 5. anchor strength at generation 7 from the chain model
print('\nanchor strength, one update from chain g6 (b=0.25N): loss change vs standard')
m6 = 1 + 6*0.25
base = None; lamrow = {}
state = rng.bit_generator.state
for f in (0.25, 0.5, 1.0, 2.0, 4.0):
    rng.bit_generator.state = state          # the same fresh batches for every strength
    vals = []
    for rep in range(8):
        ls1, _ = chain(est6, m6, 0.25, 1, 'scalar', lam_factor=f)
        vals.append(ls1[1])
    lamrow[f] = float(np.mean(vals))
for f, v in lamrow.items():
    print('  lambda x%-4s loss %.5f  (%+.5f vs standard; one-update gain at standard %.5f)' % (f, v, v-lamrow[1.0], ls6[-1]-lamrow[1.0]))
results['lambda'] = lamrow
results.update(beta=beta, seeds=S, patterns=d, stories=N)
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(results, indent=1))
print(f'\nsaved {args.out}')
