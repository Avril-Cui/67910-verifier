# Talk script — Beyond the Plateau (8 min)

Each section is one slide: the target time, then what to say. The speaker notes in `index.html` (press `N`) show the same text.
After editing this file, run `python3 sync_notes.py` to copy it into the deck.

## 1 · Title — 0:10
Hi, we're Avril and Joy. Language models are increasingly trained on text written by earlier models. We ask how such a chain of models fails, and what causes each kind of failure.

## 2 · Motivation and setting — 0:50
Here is the setting. Generation zero trains on N real examples. Every later generation gets the same budget of N: a fraction f is fresh real data, and the rest is written by the previous model. The learner cannot tell which is which, and after training the batch is thrown away. We also rule out the three things known to help: keeping an archive, labelling synthetic text, and checking it with an outside verifier. They are not always available: old data can be too costly to keep, and synthetic text is hard to spot at web scale. So here the model is the only thing that carries data forward, and we can ask what a model alone can retain.

## 3 · Related work and the open question — 0:45
What is known? A model retrained on its own samples gets worse every generation: that is model collapse. And there are remedies. Keep all past data, and the error stays bounded. Label the synthetic text, and it levels off. Filter it with a verifier, and it can even improve. But each one needs something outside the model. And nearly all of this work asks one question: does the model get worse? In practice a lineage keeps receiving real data, so one that merely holds its level is also failing: it wastes what it is given. So our question is: with none of these remedies, how much of its real data does a lineage retain, and what causes the rest to be lost?

## 4 · Collapse comes in levels — 0:55
To answer it, we count a model in real samples. Its effective sample size is the number of real examples a plain fit would need to be equally accurate. Its efficiency is that number divided by all the real data the lineage has received. Tracking it gives four levels, sketched here against the real data received. Red is degradation: the lineage ends below where it started. Amber is saturation: it improves, then stops, while real data keep arriving. Blue is vanishing efficiency: it keeps growing, but ever more slowly than its data, so the share it retains goes to zero. Green is no collapse: growth in proportion to the data. Each level of collapse implies the next, and these colours mean the same thing on every slide.

## 5 · Three causes — 0:55
Each level has a cause. We model one generation as a weighted average of the fit to its new batch and its copy of the previous model. One minus a-n is its trust in that previous model. The risk then splits into a systematic part, B, and noise, V, which follows this recursion. There are three causes. With too little trust, each batch's noise compounds, and the lineage degrades. With constant trust, new noise never averages out: saturation. So trust has to grow with the evidence. Second, copy loss: if the copy of the predecessor is imperfect, error is added every generation, and no schedule escapes saturation. Third, absorption loss: averaging cancels noise but not systematic error, so efficiency vanishes. In practice we set trust with a KL anchor to the previous model.

## 6 · Test 1: tractable models — 0:50
First test: tractable models, where we can switch each cause on alone. Solid lines are measured; dotted lines are the theory with nothing fitted. Left, trust in a Gaussian: no anchor degrades, a constant anchor saturates, and the growing anchor shows no collapse, thirteen N as predicted. Middle, copy loss: we inject a copy error of just one percent of the starting risk. That caps the lineage at two N under the best possible schedule, and under the growing anchor it even degrades. If the copy loss fades, there is no collapse. Right, absorption loss in a histogram: with a fixed resolution it saturates; if the resolution grows too slowly, efficiency vanishes; if it grows with the data, no collapse. Each cause produces exactly its level.

## 7 · Test 2: language model, from scratch — 0:50
Second test: a real network, a small GPT on TinyStories, half fresh stories each generation, retrained from scratch. With no anchor it degrades. With the growing anchor it improves, but it peaks at one point five N at generation four and falls back: saturation. Trust is already growing, so the theory points at the copy. We measure it with a copy-only control: train on the anchor alone, with no fresh data. An exact copy would not move, so whatever it loses is copy loss. Put into the recursion with nothing fitted, that measured loss predicts the rise and the peak, and it gives a ceiling of one point eight N for any schedule.

## 8 · An exact copy — 0:50
So we remove the copy loss. Start each generation from its predecessor's weights, so an exact copy exists at the start. That alone is not enough. In standard distillation the teacher runs without dropout while the student has it on, so even an identical student disagrees with its teacher, and the anchor pushes the copy away. That lineage, in amber, saturates near two N. Our fix is to give the teacher the student's dropout mask. Identical weights now give identical outputs, and we prove the copy is a fixed point of training. The lineage, in blue, improves through all twenty generations on three seeds, to three point four four N. The plateau is gone.

## 9 · Efficiency still vanishes — 0:55
But look at the gap to the dotted line, the theory with no absorption loss. Over forty generations the model keeps improving, to four point seven N, but ever more slowly. It follows a square-root law, and its efficiency falls from point four three to point two two. That is vanishing efficiency. Trust is right and the copy is exact, so the cause that remains is absorption loss, and three measurements support it. Two thirds of this model's risk is systematic error, not noise. Each update removes the noise the theory predicts and only five to seven percent more. And at the same risk, the lineage gains half as much from a batch as a model fit to real data, because it has less noise left to remove.

## 10 · Implications — 0:50
To sum up: three causes, two remedies, one open problem. An anchor that grows fixes trust. An exact copy fixes copy loss, and took the language model past its plateau. Absorption loss is explained, not solved. For theory, collapse is three problems, not one, and what a lineage can keep is set by its learning-curve exponent; the square-root law still needs a derivation. For practice: grow the anchor, make the copy exact, and keep provenance if you can. Without it, a batch's fresh data is worth only f squared N: one percent of the budget when a tenth of the data is fresh. Our limits: one small model, one dataset, forty generations. Thank you.

---

## Likely questions (backup slides 11–13)
- **Is the vanishing-efficiency curve on slide 4 measured?** No. In the Gaussian it is a theory curve (the exact-copy recursion for the too-fast schedule λₙ = 3fn). It is measured in the histogram (slide 6) and in the language model (slide 9).
- **Does the growing anchor need the true f?** No. Any linear schedule aₙ ≈ 1/(cn) with 0 < c < 2f still shows no collapse, at a lower efficiency.
- **How is the ESS measured?** By reading the model's test loss across to the learning curve of the same model trained from scratch on real data (backup 11). Past 4N it uses two extra fits at 6N and 8N.
- **Why does the from-scratch prediction fall too fast after generation 6?** The copy-only step copies its teacher on the teacher's own samples only, and in later generations those samples drift away from real stories. The learner's anchor also covers the fresh real stories in its batch, so it loses less. A control on the learner's own contexts is set up to test this.
- **Why not just turn dropout off?** The copy becomes exact, but the fit to fresh data overfits and the lineage ends below N.
- **How is the noise measured?** By averaging the predictions of three independently trained seeds: the noise is 3/2 times the gap between one model and the average of three.
- **Is the square-root law derived?** No, it is empirical: within 5% at all 40 generations. Runs at f = 0.2 and 0.8 agree with it after a one-time gain in the first generation (appendix).
- **What rules out the optimizer or the anchor strength?** Larger learning rates and longer training leave the gain per generation unchanged, and an anchor held constant from generation 6 matches the growing one (appendix).
- **Frontier models change architecture between generations.** Then every generation is trained from scratch, the copy-loss ceiling applies, and the copy is what to spend compute on.
