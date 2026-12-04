# Talk script — Beyond the Plateau (8 min)

Each section is one slide: the target time, then what to say. The speaker notes in `index.html` (press `N`) show the same text.
After editing this file, run `python3 sync_notes.py` to copy it into the deck.

## 1 · Title — 0:10
Hi, I’m Joy, and I’m Avril. Our project is about analyzing the model collapse mechanics in a setting of recursive training with synthetic data.

## 2 · Related work and the open question — 0:45
Shamailov defined model collapse in 2024 as the self-recursive model getting worse over generations. Many papers proposed their remedies, including keeping all past data, labeling the synthetic text, or adding a verifier. But in practice, a lineage keeps receiving real data, so one that merely holds its level and wastes the new information is also failing. So, with none of these remedies, we want to investigate how much of its real data a lineage retains, and what causes the rest to be lost.

## 3 · Motivation and setting — 0:50
In our setting, a model for generation n is trained on a fraction of f fresh real data, and (1-f) fraction of synthetic data, so each generation has a fixed budget of N data. Such batch of data is fresh for every generation, has no source label, and is not externally verified, as these are often not available in real-world scenarios.

## 4 · Measuring collapse in real examples — 0:55
We propose to analyze model collapse over generations through Effective Sample Size or ESS. Specifically, we define a model’s risk as how much worse its test loss is than the true distribution, and R_real as the mapping between m real data to the risk a mode trained on these data would have. [click] Inverting this function gives us the ESS [click] Tracking ESS over generation gives us four levels of model collapse as sketched here. Degradation is when the lineage ends below where it started. Saturation is when ESS is bounded while real data keep arriving. Vanishing efficiency is when ESS keeps growing but the efficiency approaches 0. No collapse is when growth in proportion to the data, a straight line.

## 5 · Decomposing the risk of a lineage — 0:45
So, how did we derive these levels? Take one generation of retraining: each fit is pulled toward the truth by the fresh share f, and toward its predecessor by the synthetic share, plus sampling noise on top. Near the optimum, risk is composed of a systematic error B plus a quadratic in the parameter error. [click] Combine the two equations; the risk is B plus noise V, and V follows a recursion. Each generation keeps part of the noise it inherits, plus a copy error, and adds a full batch of new noise. [click] Each term of the risk decomposition gives a cause for model collapse. Sampling error is noise from data and compounds over generations. [click] Copy error is what's lost in reproducing the previous model. [click] Absorption error occurs because each batch holds more than the model can learn from it. Once the batch is discarded, that information is gone, so every generation misses the same part.

For each cause, we will present our theoretical analysis, tractable model experiments, and then the language model results.

## 6 · Controlling sampling error through trust — 0:55
We test the effect of sampling error on model collapse through a trust on the previous model’s weight, which is a less noisy estimate of the true data distribution. Using formulas from the previous slide give us an expression of noise V under this set up, which lets us to control the propagation of sampling error over generations. In standard Gaussian model, we find that if such trust grows over generation, we can reach no collapse. In the language model case, we can use KL as an approximation for trust. however, we observe that with growing trust, the ESS grows but then drops, which we further analyze in the next slide.

## 7 · Controlling copy error with an exact copy — 1:00
In practice, during recursive training, a model often can't faithfully reproduce its predecessor. For example, they can differ in architecture or size, so weights can't be carried over. Whatever it fails to reproduce is then added to the inherited error at every generation. To test our analysis, we inject a copy error of just one percent of the starting risk in our Gaussian model. That caps the lineage at two N, even with the best constant trust. And with growing trust, the lineage now degrades, because it leans ever more on a wrong copy. Only a copy error that fades fast avoids collapse.

In the language model, we measure the copy by training on the anchor alone. Trained from scratch, the copy-only control degrades, showing the presence of copy error, which is why the growing anchor stalled, following a similar trend to the Gaussian. To make copy exact, we start from the previous weights and give the teacher the student's dropout mask. The standard teacher, without dropout, still saturates near two N. With matched masks, however, the plateau is gone, and the lineage continues to improve through all generations.

## 8 · Cause 3: absorption loss — 0:55
However, even with an exact copy, our language model still shows vanishing efficiency, and this is due to the third term in our risk decomposition, absorption loss. For an update, only averages, each one removes a share of the noise, but the systematic error passes through unchanged. So the level depends on how fast that error shrinks, and a scaling law gives the benchmark. If we could keep all the data and fit it directly, risk would fall as n to the minus alpha. The lineage cannot, so its risk falls more slowly: as n to the minus beta, with beta at most alpha.

Now, if beta is zero, the systematic error never shrinks, and so the lineage saturates, as with the example of fixed bins in the histogram. If beta has the same order as alpha, there is no collapse, as with bins that keep pace. Those are the two limits, and our language model sits between them, like bins that grow too slowly. Over forty generations, the language model reaches 4.7 N, but ever more slowly: it follows a square-root law, so beta is half of alpha, and its risk falls at only half the exponent.

## 9 · Summary — 0:20
To sum up, we measured collapse by how much of its real data a lineage keeps, and traced it to three causes. Growing trust controls sampling error, and an exact copy controls copy error, which takes the lineage beyond the plateau. Absorption loss remains, and it makes the lineage learn at half the exponent of a fit on all its data.

## 10 · Contribution, implications and limitation — 0:55
Our contribution is a derivation of how each error propagates across generations, and it gives future methods two principles. First, anchor each model to its predecessor, and trust it more over time. Post-training anchors to the pretrained model for the same reason. The new signal is noisy, so the model should learn without drifting away. KL was only our way of doing it. Second, make synthetic data a faithful summary of the model, because the closer the copy, the higher the ceiling. Matched masks were only our way of doing that. What we leave open is the systematic error. We cannot yet predict how fast it shrinks, and our evidence is one small model on one dataset. If it depends on capacity, the best trust must balance a less noisy predecessor against a more capable successor, and solving for that schedule is the next step.

## 11 · Thank you — questions
Thank you. We are happy to take questions.

---

## Likely questions (backup slides 1–4, after the thank-you slide)
- **What is the evidence that what remains is systematic error? (backup 1)** We have three pieces of evidence that absorption loss is present in the language model. First, two-thirds of this model's risk is systematic, not noise. Second, each update removes the noise the theory predicts, and only five to seven percent more. Third, at the same risk, our lineage gains half as much from a batch as a model fit to real data, because it has less noise left to remove.
- **Is the vanishing-efficiency curve on slide 4 measured?** No, slide 4 is a sketch of the four definitions. Vanishing efficiency is measured in the histogram and in the language model (both on slide 8).
- **Does the growing anchor need the true f?** No. Any linear schedule aₙ ≈ 1/(cn) with 0 < c < 2f still shows no collapse, at a lower efficiency.
- **How is the ESS measured?** By reading the model's test loss across to the learning curve of the same model trained from scratch on real data (backup 2). Past 4N it uses two extra fits at 6N and 8N.
- **Does the measured copy loss predict the from-scratch curve (backup 4, panel b)?** It predicts the shape, with the peak at generation 4, but it is too high at the peak and too low later. The control is the learner's own training run with the cross-entropy switched off, so the gap is what fitting the batch does to the copy. The learner copies slightly worse than the control while its anchor is weak, and better once it is strong. The recursion treats the copy error as independent of the batch, and here it is not.
- **Why not just turn dropout off?** The copy becomes exact, but the fit to fresh data overfits and the lineage ends below N.
- **How is the noise measured?** By averaging the predictions of three independently trained seeds: the noise is 3/2 times the gap between one model and the average of three.
- **Is the square-root law derived?** No, it is empirical: within 5% at all 40 generations. Runs at f = 0.2 and 0.8 agree with it after a one-time gain in the first generation (appendix).
- **What rules out the optimizer or the anchor strength?** Larger learning rates and longer training leave the gain per generation unchanged, and an anchor held constant from generation 6 matches the growing one (appendix).
- **Frontier models change architecture between generations.** Then every generation is trained from scratch, the copy-loss ceiling applies, and the copy is what to spend compute on.
