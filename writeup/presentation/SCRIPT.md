# Talk script — Beyond the Plateau (8 min)

Each section is one slide: the target time, then what to say. The speaker notes in `index.html` (press `N`) show the same text.
After editing this file, run `python3 sync_notes.py` to copy it into the deck.

## 1 · Title — 0:10
Hi, we're Avril and Joy. Language models are increasingly trained on text written by earlier models. We ask how such a chain of models fails, and what causes each kind of failure.

## 2 · Motivation and setting — 0:50
Here is the setting. Generation zero trains on N real examples. Every later generation gets the same budget of N: a fraction f is fresh real data, and the rest is written by the previous model. The learner cannot tell which is which, and after training the batch is thrown away. We also rule out the three things known to help: keeping an archive, labelling synthetic text, and checking it with an outside verifier. They are not always available: old data can be too costly to keep, and synthetic text is hard to spot at web scale. So here the model is the only thing that carries data forward, and we can ask what a model alone can retain.

## 3 · Related work and the open question — 0:45
What is known? A model retrained on its own samples gets worse every generation: that is model collapse. And there are remedies. Keep all past data, and the error stays bounded. Label the synthetic text, and it levels off. Filter it with a verifier, and it can even improve. But each one needs something outside the model. And nearly all of this work asks one question: does the model get worse? In practice a lineage keeps receiving real data, so one that merely holds its level is also failing: it wastes what it is given. So our question is: with none of these remedies, how much of its real data does a lineage retain, and what causes the rest to be lost?

## 4 · Measuring collapse in real examples — 0:55
To answer it, we count a model in real samples. Its risk is how much worse its test loss is than the true distribution's: its distance from the truth. The learning curve gives the same risk for a model trained on m real examples. [click] Inverting it gives the effective sample size: what the model is worth in real data. [click] Its efficiency is that number divided by all the real data the lineage has received: the share it kept. Tracking it gives four levels, sketched here against the real data received. Red is degradation: the lineage ends below where it started. Amber is saturation: it improves, then stops, while real data keep arriving. Blue is vanishing efficiency: it keeps growing, but ever more slowly than its data, so the share it retains goes to zero. Green is no collapse: growth in proportion to the data. Each level of collapse implies the next, and these colours mean the same thing on every slide.

## 5 · Decomposing the risk of a lineage — 0:45
Where do these levels come from? Take one generation of plain retraining. Near the optimum, the fit to its mixed batch lands at a mixture: the fresh share f pulls it toward the truth, the synthetic share pulls it toward its copy of the previous model, and finite samples add noise. And near the optimum, risk is a systematic part B plus a quadratic in the parameter error. [click] Substitute one into the other, and the risk is B plus noise V, which follows this recursion: each generation keeps a share of the error it inherits, plus a copy error, and takes in a full batch of new noise. [click] That gives three causes. Sampling error: noise from data, compounding over generations. Copy error: what is lost in reproducing the previous model. Absorption error: what one batch has too little data to learn. For each cause we show the analysis, a tractable model, then the language model.

## 6 · Cause 1: sampling error — 0:55
First, sampling error. Plain retraining takes in a full batch of noise every generation, so the noise compounds. The remedy is trust: we anchor each model to its predecessor with a KL penalty, which acts as an average that puts weight a-n on the new batch. With constant trust the lineage saturates, because each batch's noise never averages out, and with too little trust, including plain retraining, it degrades. If trust grows with the evidence, the effective sample size grows in proportion to the data: no collapse. The Gaussian shows exactly this; dotted lines are the theory with nothing fitted. No anchor degrades, a constant anchor saturates, and the growing anchor reaches thirteen N, as predicted. Now the language model: a small GPT on TinyStories, half fresh stories each generation, retrained from scratch. With no anchor it degrades, as the theory predicts. With the growing anchor it improves, but it peaks at one point five N and falls back. Trust is already growing, so something else is wrong.

## 7 · Cause 2: copy loss — 1:00
That is copy loss. The analysis: if reproducing the previous model loses something every generation, the lineage saturates under every schedule; only a loss that fades fast escapes. In the Gaussian, a copy error of one percent of the starting risk caps the lineage at two N under the best schedule. In the language model we measure it with a copy-only control: train with the anchor alone. An exact copy stays at one N; from scratch it falls to point two seven. Our fix has two parts: start from the previous weights, and give the teacher the student's dropout mask. Standard distillation runs the teacher without dropout, so even an identical student disagrees with it, and that lineage, in amber, still saturates near two N. With matched masks the copy is exact, and the lineage improves through all twenty generations, to three point four four N. The plateau is gone.

## 8 · Cause 3: absorption loss — 0:55
But it still falls short of the dotted line, and that is the third cause. In the analysis an update only averages, and averaging removes noise: the systematic error passes through unchanged. So the level depends on how fast that error shrinks. Never: saturation. Too slowly: vanishing efficiency. As fast as a fit on all the data: no collapse. A histogram shows all three: fixed bins saturate, bins that grow too slowly lose efficiency, and bins that grow with the data keep pace. Now the language model with its exact copy, over forty generations. It keeps improving, to four point seven N, but ever more slowly. It follows a square-root law, and its efficiency falls from point four three to point two two. That is vanishing efficiency.

## 9 · The evidence for systematic error — 0:50
Is systematic error really the cause? Three measurements say so. First, two thirds of this model's risk is systematic, not noise. Second, each update removes the noise the theory predicts and only five to seven percent more. Third, at the same risk, our lineage gains half as much from a batch as a model fit to real data, because it has less noise left to remove. So the model sits between two limits. It does more than average: it passes the ceiling that averaging alone would give, three point six N. But its systematic error shrinks far more slowly than a fit on all its data would, so its efficiency vanishes.

## 10 · Implications — 0:50
To sum up: three causes, two remedies, one open problem. An anchor that grows fixes trust. An exact copy fixes copy loss, and took the language model past its plateau. Absorption loss is explained, not solved. For theory, collapse is three problems, not one, and what a lineage can keep is set by its learning-curve exponent; the square-root law still needs a derivation. For practice: grow the anchor, make the copy exact, and keep provenance if you can. Without it, a batch's fresh data is worth only f squared N: one percent of the budget when a tenth of the data is fresh. Our limits: one small model, one dataset, forty generations.

## 11 · Thank you — questions
Thank you. We are happy to take questions.

---

## Likely questions (backup slides 1–3, after the thank-you slide)
- **Is the vanishing-efficiency curve on slide 4 measured?** No, slide 4 is a sketch of the four definitions. Vanishing efficiency is measured in the histogram and in the language model (both on slide 8).
- **Does the growing anchor need the true f?** No. Any linear schedule aₙ ≈ 1/(cn) with 0 < c < 2f still shows no collapse, at a lower efficiency.
- **How is the ESS measured?** By reading the model's test loss across to the learning curve of the same model trained from scratch on real data (backup 1). Past 4N it uses two extra fits at 6N and 8N.
- **Does the measured copy loss predict the from-scratch curve (backup 3, panel b)?** It predicts the shape, with the peak at generation 4, but it is too high at the peak and too low later. The control is the learner's own training run with the cross-entropy switched off, so the gap is what fitting the batch does to the copy. The learner copies slightly worse than the control while its anchor is weak, and better once it is strong. The recursion treats the copy error as independent of the batch, and here it is not.
- **Why not just turn dropout off?** The copy becomes exact, but the fit to fresh data overfits and the lineage ends below N.
- **How is the noise measured?** By averaging the predictions of three independently trained seeds: the noise is 3/2 times the gap between one model and the average of three.
- **Is the square-root law derived?** No, it is empirical: within 5% at all 40 generations. Runs at f = 0.2 and 0.8 agree with it after a one-time gain in the first generation (appendix).
- **What rules out the optimizer or the anchor strength?** Larger learning rates and longer training leave the gain per generation unchanged, and an anchor held constant from generation 6 matches the growing one (appendix).
- **Frontier models change architecture between generations.** Then every generation is trained from scratch, the copy-loss ceiling applies, and the copy is what to spend compute on.
