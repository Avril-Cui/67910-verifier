# Talk script — Beyond the Plateau (8 min)

Each section is one slide: the target time, then what to say. The speaker notes in `index.html` (press `N`) show the same text.
After editing this file, run `python3 sync_notes.py` to copy it into the deck.

## 1 · Title — 0:10
Hi, I'm Joy, and this is joint work with Avril. Language models are increasingly trained on text written by earlier models. We ask in what ways such a lineage can fail, and what causes each kind of failure.

## 2 · The setting — 0:35
Generation zero trains on N real examples. After that, each generation gets the same budget of N. A fraction f is fresh real data, and the rest is written by the previous model. The learner can't tell which examples are real. After the fit the batch is thrown away, and nothing outside checks the synthetic text. So the model is the only thing that carries data forward. Keeping all the data, labelling synthetic text, or verifying it would each help, and we rule them out on purpose: we want to know what a model alone can retain.

## 3 · Count a model in real samples — 0:45
To say how much a lineage has retained, we count every model in real samples. The grey points are measured: the same model trained on 9 different amounts of real TinyStories data. Now take two lineages at generation 12, measure each one's test loss, read across to the curve, then down. One that simply refits each batch is at 2.41, which is what 0.66 N real stories would give: worse than where it started. One whose trust in its predecessor grows is at 1.86, worth 2.75 N. That number is the effective sample size. By generation 12 the lineage has received 7 N real stories, so the efficiency, eta, is 0.09 for the first and 0.39 for the second. Eta equal to one would mean nothing was wasted.

## 4 · Collapse comes in levels — 0:40
This gives four levels, shown here in a 5-D Gaussian. Red is degradation: the lineage ends at 0.40 N, below where it started. Most prior work stops at this question. Amber is saturation: much better, but it flattens near 7.8 N while real data keep arriving. Blue, dashed, is vanishing efficiency: it keeps growing, but ever more slowly than its data, so the share it retains goes to zero. Here that is a theory curve; later you will see a real language model do exactly this. Green is no collapse: growth in proportion to the data, 13.1 N here. Each level of collapse implies the next, so the question for any lineage is how far up it gets.

## 5 · One recursion, three causes — 0:40
Each level has a cause, and all of them are terms of one recursion. The risk is a systematic part, B, plus noise, V. Every generation keeps part of the old noise and takes in some new noise from its batch. a-n is the weight on the new batch, so one minus a-n is the trust in the predecessor. Tau-squared is what is lost in copying the predecessor. B is what an average cannot touch. With too little trust the lineage degrades. With constant trust it saturates. With copy loss it saturates again. With systematic error that shrinks too slowly, efficiency vanishes: we call that absorption loss. With none of them, there is no collapse. The rest of the talk takes these one at a time.

## 6 · Trust must grow with the evidence — 0:50
For a Gaussian mean the risk follows this recursion exactly, and to first order for any regular model. Sigma-squared is the risk of one fit on N real samples. Only a fraction f of each step points at the truth, because the batch is mostly the old model's own samples. With a constant anchor the step never shrinks, so the batch noise never averages out: a floor, which is saturation. But the predecessor has absorbed every earlier generation's data, while each new batch is equally noisy, so it deserves growing trust. The optimal schedule adds f-squared N effective samples per generation: linear growth, with efficiency tending to f.

## 7 · The theory holds where copying is exact — 0:30
Is the theory accurate? Here is a second model, logistic regression, where copying is also exact. The dotted lines are the predictions. The growing anchor tracks its prediction for 300 generations: 12.7 N against 13.0 predicted, with efficiency 0.208 against 0.213. The constant anchor flattens at 4.1 N against 4.4 predicted, and no anchor sits at 0.45 N. Where copying is exact, the recursion predicts the measurements.

## 8 · The copy must be faithful — 0:40
That assumed the new model inherits the old one exactly, and a neural network can't. Each generation loses a little in copying, tau-squared. It's a photocopy of a photocopy: the data remove only part of the inherited error, but the copy loss is added in full, and a growing anchor leans on the copy more and more. The result is a ceiling, about f sigma over tau, for every schedule. Copy loss is measurable, though. Train a control with no fresh data, only the anchor. An exact copy would stay put, so its drift is tau-squared.

## 9 · Copy loss caps the gain — 0:45
Now a real network: an 8.6-million-parameter GPT on TinyStories, half fresh stories per generation, retrained from scratch each time. With no anchor, it degrades. The anchor, plus more epochs and extra KL contexts, reverses that, but both schedules peak around generation 4 and then fall. The copy-only control loses about 0.09 per generation, which caps any schedule at 1.79 N, the dashed line. Feeding that measured loss into the recursion, with zero fitted parameters, gives the dash-dot predictions. The bottleneck is the copy, not the schedule.

## 10 · Warm start, with matched dropout masks — 0:35
So we need a better copy. Start each generation from its predecessor's weights, and an exact copy is there at initialization. But the standard teacher runs in eval mode, without dropout, while the student has dropout on. Even an identical student disagrees with it, so the anchor pushes the copy away. Our fix is to run the teacher with the student's exact dropout mask. Identical weights now give identical outputs, the KL is zero, and the copy is a fixed point, at no extra cost.

## 11 · Beyond the plateau — 0:45
With matched masks, the growing anchor improves through all 20 generations, on all three seeds, reaching 3.44 N. Every lossy version stalls: the eval-mode teacher near 2 N, and from scratch back to about 1 N. Warm start alone isn't the reason: with no anchor it reaches 2.2 N and its stories lose diversity. One caveat: efficiency is 0.31 against a predicted 0.55, and still slowly falling. We ruled out the copy, the learning rate and the anchor strength, so this is open.

## 12 · Two conditions — 0:25
To sum up: a moderate anchor prevents degradation. Getting past saturation takes two conditions. Trust must grow with the evidence, and inheritance must be faithful. Where both hold, effective sample size grows linearly, with no stored data, no provenance labels and no verifier. Thank you.

---

## Likely questions (backup slides 13–15)
- **Is the vanishing-efficiency curve on slide 4 measured?** No. It is the exact-copy recursion for λₙ = 3fn, a slope above 2f. We never ran that schedule.
- **Doesn't using the true f cheat?** Any linear schedule λₙ ≈ κn with 0 < κ < 2f still gives efficiency κ(2f−κ)/f. Guessing f within ±50% keeps ¾ of the best efficiency.
- **Gaussian vs theory?** 13.1N at generation 300 against 13.0N predicted; the constant anchor reaches 7.8N against 8.2N predicted (backup 13).
- **Why does the from-scratch prediction fall too fast after gen 6?** With no fresh data, the copy-only control drifts more than the anchored learners do, so it overstates their copy loss (backup 14).
- **Why not just turn dropout off?** The copy becomes exact, but the fit to fresh data overfits, and the learner falls to 0.74N (backup 15).
- **Compute?** The anchored fits use about 6× the compute of a plain fit, and no baseline is compute-matched.
- **Frontier models change architecture between generations.** Then the from-scratch regime and its ceiling apply, and the copy loss is what to spend compute on.
