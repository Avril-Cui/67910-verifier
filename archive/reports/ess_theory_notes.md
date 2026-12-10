# ESS account: theory notes for the taxonomy (G5)

> **Corrections, 2026-11-29.**
> - §1 uses a single κ for both signal and noise. In the LM the two differ (signal share about 0.5, noise about 2×),
>   so the corollary's threshold applies to the signal share and the LM sits at it: vanishing efficiency is undecided.
>   With noise inflation ν the general form is η∞ = [c_eff(2f − c_eff)/f²] · [f/(νs)], with c_eff = c/κ_s.
> - §4's "Reading" names dropout as the LM's re-applied regularizer. The LM tests ruled that out (lower dropout
>   makes absorption worse; annealing dropout gains nothing). The toy mechanism is sufficient in theory only. At
>   f = 0.2 the toy's λ-insensitivity signature fails (λ×4 changes the result by 55%).
> - The "LM tests queued" list at the end has run; see `reports/ESS_short_paper.md` §7 and §9.


Units: V = N/m_eff, σ² = 1 (generation 0 has V = 1), f the fresh fraction, s = f + (1 − f)/M the batch noise.
Recursion with every term: V_n = (1 − f κ_n a_n)² (V_{n−1} + τ_n²) + κ_n² a_n² s (+ bias terms).

## 1. Absorption loss (κ < 1) is a trust error the learner commits on its own
The learner takes the step κa instead of a. Under the growing schedule a_n = f/(1 + n f²) ≈ 1/(f n), the
effective step is κ/(f n). That is the linear anchor λ_n ≈ c n with c = f/κ. App. A of the paper gives
η_n → c(2f − c)/f for 0 < c < 2f, so

    η∞ = f (2κ − 1) / κ²     for κ > 1/2,       and η_n → 0 for κ ≤ 1/2.

- Absorbing half the theory step or less produces vanishing efficiency, even with an exact copy and no sampling bias.
- κ = 1 gives η∞ = f.
- A κ_n that drifts down makes m_eff sublinear. With κ_n ∝ n^{−1/2}, the effective c_n grows like √n, so c_n
  passes 2f. The asymptotics become those of c ≥ 2f (Gaussian trust sweep: η_300 = 0.158 at c = 2f and 0.105 at
  c = 3f, both falling).

The trust sweep (`gaussian/results_trust/summary.json`, 200 trajectories) confirms the c-map. Measured m_eff/N at
n = 300 against the recursion:

| Schedule | Measured | Recursion |
|---|---|---|
| Optimal | 12.89 | 13.00 |
| c = f/2 | 9.53 | 9.29 |
| c = f | 12.39 | 12.36 |
| c = 3f/2 | 11.64 | 11.42 |
| c = 2f | 9.66 | 9.43 |
| c = 3f | 6.43 | 6.49 |

## 2. Re-applied regularization: a λ-independent floor
Take a per-generation fit with ridge r (or any fixed regularizer tuned for N), a function-space anchor, and exact
solves. In eigendirection i (curvature s_i), in expectation:

    θ_{n,i} = [s_i (f θ*_i + (1 − f) θ_{n−1,i}) + λ_n s_i θ_{n−1,i}] / (s_i (1 + λ_n) + r).

The fixed point is θ∞_i = s_i f θ*_i / (s_i f + r) for every λ_n. The lineage converges to a ridge estimator with
penalty r/f, which is *stronger* than the r tuned for a single fit on N rows.

- Its bias never shrinks while the variance does, so m_eff saturates at the m where the plain-fit risk equals that
  bias. This is the undersmoothing lesson of divide-and-conquer KRR (Zhang, Duchi & Wainwright 2015).
- Signature: a floor that is insensitive to λ and to the schedule, that grows as f falls, and that moves only when
  the regularizer is retuned for the target m.

## 3. Random-design curvature mismatch (from the tractable screen)
- **Exact Bayesian update.** It anchors with the accumulated precision Σ_k X_kᵀX_k, which is recursive least squares.
- **What the KL anchor does instead.** It uses λ_n times the context covariance. Each batch's empirical curvature
  X_bᵀX_b/B differs from the context metric by O(√(d/B)), so the scalar weighting is suboptimal.
- **Size of the loss.** In exact well-specified regression it is small at d/B = 0.1–0.4. The real-only learner
  reaches 10.3–10.6N against an 11N ceiling, while recursive least squares reaches 10.9–11.1N. At d/B = 1 the loss
  is large: real-only 7.8N against 11N, mixed 4.6N against 6.0N.
- **What it does not reproduce.** It shows no history effect (the one-step gain from the lineage equals the gain
  from scratch), and it stays λ-sensitive. So it accounts for a real-only shortfall but not for the LM's history
  signature.

## 4. Tractable reproduction of the LM leftover (`absorption/`, results in `absorption/results/`)
**Setup.** Linear regression, d = 400, power-law spectrum s_i = i^−1.5, N = 100, f = 0.5, 20 generations,
24 trajectories, exact copy (warm start), growing anchor.

**Screen** (S1 real-only shortfall, S2 history over level, S3 λ-insensitive, S4 compounding):

| Learner | Mixed m_eff/N (theory 6.0) | Real-only (ceiling 11) | One-step gain/B: lineage vs scratch | λ×4 | Signatures |
|---|---|---|---|---|---|
| Exact, d = 5 / 20 (well specified) | 5.8 / 6.1 | 10.3 / 10.6 (RLS 10.9 / 11.1) | equal | 2.4 / 2.1 | none |
| Exact, d = 50 = fN | 4.6 | 7.8 | 0.65 / 0.68 | 1.8 | S1 |
| GD, T = 100, no ridge (d = 400) | 5.4 | 8.4 | 0.75 / 0.74 | 3.1 | S1 |
| Diagonal linear network | 4.3 | 5.2 | 0.28 / 0.49 | 2.4 | S1 S2 S4 |
| **GD, T = 100, ridge tuned for N, re-applied each generation** | **2.52** | **7.61 (69%)** | **0.46 / 0.70** | **2.55** | **S1 S2 S3 S4** |
| Same, half the ridge | 4.55 | 8.68 | 0.60 / 0.59 | 2.9 | S1 S4 |
| LM (TinyStories, g6–g20) | 2.06 at g6, 3.44 at g20 | `wo_fresh` 64% | 0.50 / 0.89 | cap ≈ grow | all four |

**Causal test in the toy** (`screen_gdridge_f{50,20}.json`): keep everything and change only the regularizer.

| Regularizer | f = 0.5, g20 (theory 6.0) | f = 0.2, g40 (theory 2.6) |
|---|---|---|
| fixed (toward 0, re-applied) | 2.52 | 0.67 (degrades) |
| annealed to the target m, r/(1 + n f²) | 8.08 | 1.03 |
| relative, centred on θ_{n−1} | 9.96 | **2.65** |

Lower f makes it far worse, as the r/f fixed point predicts. At f = 0.5 the remedies exceed the theory because the
fixed-ridge yardstick is over-regularized at large m. This is a yardstick effect and has to be stated in the paper.

**Reading.** The leftover is an *absolute* regularizer re-applied every generation: dropout in the LM, ridge in the
toy. Each generation pulls toward the same N-tuned fixed point, the anchor and the synthetic rows preserve the pull,
and it compounds into a λ-independent bias.
- It matches the update-only history signature: a lineage model sits at the biased fixed point, so a fresh step is
  partly undone by the regularizer.
- It matches `wo_fresh` being worse: the fresh-only batch has fewer rows per unit of regularizer.
- In the taxonomy it is the **regularization (fit) bias** row, a learner-side cause that is absent from MLE models,
  which explains why the Gaussian and logistic models never showed it.

**LM tests queued** (waves 2 and 3):
- dropout 0 / 0.05 in the update-only control at g2 and g7;
- the mixed fork at g7;
- **relative dropout**: CE without dropout, dropout only inside the matched-mask KL. This is the LM analogue of the
  relative ridge.
