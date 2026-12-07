# Results — Learning *when* a voice agent should verify what it heard

All numbers below come from **5,000 held-out simulated calls per policy** (≈20,000
entities), using evaluation seeds disjoint from every training and tuning seed.
Confidence intervals are 95% percentile bootstrap, resampling whole calls.
Reproduce with:

```bash
.venv/bin/python scripts/train.py --sweep && .venv/bin/python scripts/evaluate.py
```

---

## 1. Plain-language summary

A voice agent collecting exact values — phone numbers, emails, ID codes — has to
decide, after each thing it hears, whether to just accept it or to spend call time
checking. Today that decision is a fixed rule written into the prompt, and the
choice is bad either way: accepting everything gets 77.6% of values exactly right,
while the full "spell it out, then read it back" scaffold gets 98.6% but costs
16.8 seconds per value. We built a simulator of this situation and trained a
reinforcement-learning policy to make the decision case by case. **It beat every
hand-tuned rule at every point on the accuracy/time curve**: at matched time it is
1.3–3.4 percentage points more accurate, and to match its accuracy the best fixed
rule needs 31–45% more call time. At its best setting it reaches 99.2% accuracy in
12.7 seconds, which no fixed rule reaches at *any* cost. The behaviour it learned
is the obvious-in-hindsight one: barely check easy values like zip codes (1.6s),
spend heavily on ID codes and emails, and spend 44% more time on callers who are
hard to understand — adapting more sharply than any fixed rule can. It also
transferred to a caller type it had never trained on with no measurable loss. The
important caveat is that all of this happens inside our own simulator, whose error
rates and caller behaviour are assumptions, not measurements from real calls.

---

## 2. The headline figure

![Accuracy vs seconds spent verifying](results/pareto.png)

Each point is one policy's (average seconds per entity, exact-match accuracy) on
the held-out calls. The three fixed scaffolds are labelled points; the curves are
swept families — confidence thresholds, per-type tuned thresholds, and PPO trained
once per λ (the seconds penalty in its reward).

**How to read it:** up and to the left is better. The PPO curve sits above every
baseline curve across the whole range. The gap is widest in the middle of the
range (λ=0.2: +3.4pp over anything a baseline achieves at 7.9s), and at the top
end PPO reaches accuracies that are simply unavailable to the fixed rules — the
best baseline anywhere on the chart is 98.6% at 16.8s, while PPO hits 99.2% at
12.7s.

The shape also shows why fixed rules lose. The baseline curves flatten early:
once you are reading back everything, extra time buys almost nothing, because the
time is being spent on values that were already right. PPO keeps climbing because
it is spending the same budget somewhere more useful.

### Primary success criterion

The spec's criterion was that RL points lie **on or beyond** the best tuned
baseline frontier. They lie beyond it at every λ:

| PPO policy | accuracy | sec/entity | best baseline accuracy at ≤ that time | RL gain | baseline seconds needed to match RL accuracy |
|---|---|---|---|---|---|
| PPO(λ=0.4) | 0.962 | 6.09 | 0.944 | **+1.8pp** | 8.79 (**−31% time**) |
| PPO(λ=0.2) | 0.978 | 7.91 | 0.944 | **+3.4pp** | 14.42 (**−45% time**) |
| PPO(λ=0.1) | 0.985 | 9.62 | 0.968 | **+1.7pp** | 15.37 (**−37% time**) |
| PPO(λ=0.05) | 0.991 | 11.97 | 0.977 | **+1.3pp** | not reachable |
| PPO(λ=0.02) | 0.992 | 12.74 | 0.977 | **+1.5pp** | not reachable |

---

## 3. Main table

Exact-match accuracy, wrong-accept rate, average seconds per entity, repair rate
(fraction of initially-wrong first passes that end up correct), and average agent
actions per entity. Brackets are 95% bootstrap CIs.

| policy | accuracy | wrong-accept | sec/entity | repair rate | actions/entity |
|---|---|---|---|---|---|
| NeverVerify | 0.776 [0.769, 0.783] | 0.224 | 0.00 | 0.000 | 1.00 |
| ConfThreshold(t=0.70) | 0.912 [0.907, 0.916] | 0.088 | 6.12 [5.98, 6.27] | 0.611 [0.595, 0.625] | 1.77 |
| PerTypeThreshold(λ=0.1) | 0.937 [0.933, 0.941] | 0.063 | 8.88 [8.71, 9.04] | 0.720 [0.706, 0.734] | 2.17 |
| AlwaysReadBack | 0.939 [0.936, 0.943] | 0.061 | 9.67 [9.49, 9.84] | 0.730 [0.717, 0.743] | 2.30 |
| PerTypeThreshold+Spell(λ=0.1) | 0.977 [0.975, 0.979] | 0.023 | 10.85 [10.70, 11.00] | 0.914 [0.906, 0.924] | 2.29 |
| AlwaysSpellThenReadBack | 0.986 [0.984, 0.988] | 0.014 | 16.75 [16.64, 16.87] | 0.961 [0.954, 0.967] | 3.08 |
| **PPO(λ=0.4)** | 0.962 [0.959, 0.965] | 0.038 | 6.09 [5.97, 6.20] | 0.847 [0.836, 0.857] | 1.69 |
| **PPO(λ=0.2)** | 0.978 [0.976, 0.980] | 0.022 | 7.91 [7.78, 8.05] | 0.919 [0.910, 0.926] | 1.94 |
| **PPO(λ=0.1)** | 0.985 [0.984, 0.987] | 0.015 | 9.62 [9.48, 9.75] | 0.946 [0.939, 0.952] | 2.11 |
| **PPO(λ=0.05)** | 0.991 [0.989, 0.992] | 0.009 | 11.97 [11.81, 12.14] | 0.967 [0.961, 0.972] | 2.39 |
| **PPO(λ=0.02)** | 0.992 [0.991, 0.994] | 0.008 | 12.74 [12.59, 12.90] | 0.974 [0.969, 0.978] | 2.43 |

Two honest notes on this table:

- **Wrong-accept rate is exactly `1 − accuracy` here**, because every entity
  terminates in an accept. It is reported because the spec asks for it, but it
  carries no information beyond the accuracy column.
- **`PerTypeThreshold+Spell` is a sixth baseline we added beyond the spec's five.**
  The spec's `PerTypeThreshold` can only accept or read back, while the RL policy
  is allowed to spell. Comparing against the weaker baseline would have flattered
  RL by about 4 accuracy points. The spell-capable per-type baseline is the honest
  comparison target, and it is the one the Pareto claims above are measured against.

### The repair-rate result

The τ-Elicitation work found that only a minority of detected errors actually got
repaired. Here, at **matched time cost**, PPO repairs more: 0.946 vs 0.914 for the
strongest baseline (which spends 1.2s *more* per entity). The gap is much larger
against the equal-accuracy-class baselines — `AlwaysReadBack` repairs only 0.730.

---

## 4. Breakdowns

### By entity type (accuracy / seconds per entity)

| type | NeverVerify | PerType+Spell(0.1) | AlwaysSpell | PPO(λ=0.1) |
|---|---|---|---|---|
| zip | 0.965 / 0.0s | 0.994 / 3.0s | 0.998 / 9.9s | 0.987 / **1.6s** |
| phone | 0.901 / 0.0s | 0.985 / 6.9s | 0.997 / 14.8s | 0.992 / 6.5s |
| dob | 0.890 / 0.0s | 0.980 / 5.0s | 0.999 / 13.0s | 0.988 / 5.8s |
| name | 0.710 / 0.0s | 0.979 / 16.6s | 0.986 / 20.4s | 0.976 / **12.3s** |
| email | 0.643 / 0.0s | 0.963 / 22.8s | 0.979 / 30.7s | **0.981** / 21.5s |
| alnum_id | 0.545 / 0.0s | 0.962 / 11.1s | 0.959 / 12.0s | **0.988** / 10.4s |

The clearest win is `alnum_id`: PPO is **2.9pp more accurate than the full
scaffold while spending 1.6s less**. The clearest saving is `zip`, where the
scaffold burns 9.9 seconds to move accuracy from 96.5% to 99.8% and PPO takes
1.6 seconds to get 98.7%. Reallocating exactly that kind of budget is where the
whole advantage comes from.

### By caller profile (accuracy / seconds)

| profile | NeverVerify | PerType+Spell(0.1) | AlwaysSpell | PPO(λ=0.1) |
|---|---|---|---|---|
| clear | 0.906 / 0.0s | 0.994 / 10.2s | 0.999 / 16.3s | 0.996 / 8.4s |
| average | 0.810 / 0.0s | 0.986 / 10.5s | 0.994 / 16.6s | 0.991 / 9.2s |
| distracted | 0.749 / 0.0s | 0.972 / 10.7s | 0.977 / 16.7s | **0.979** / 9.6s |
| hard_to_recognize | 0.562 / 0.0s | 0.943 / 12.5s | 0.962 / 17.6s | **0.965** / 12.0s |

On the two hardest caller types PPO beats the full scaffold outright while
spending 5–6 fewer seconds. The `distracted` caller is the interesting one: they
confirm wrong read-backs 35% of the time, so reading back to them is poor value.
`AlwaysReadBack` only reaches 0.91 on them.

### By noise level (accuracy / seconds)

| noise | NeverVerify | PerType+Spell(0.1) | AlwaysSpell | PPO(λ=0.1) |
|---|---|---|---|---|
| low | 0.863 / 0.0s | 0.990 / 10.4s | 0.994 / 16.6s | 0.991 / 8.4s |
| medium | 0.780 / 0.0s | 0.978 / 10.7s | 0.989 / 16.6s | 0.986 / 9.4s |
| high | 0.666 / 0.0s | 0.960 / 11.7s | 0.972 / 17.3s | **0.977** / 11.3s |

PPO spends 35% more time on high-noise lines than low-noise ones (11.3s vs 8.4s),
using only the deliberately noisy observable noise estimate — it never sees the
true level.

![Accuracy and time by caller profile](results/by_caller_profile.png)

---

## 5. What the RL policy actually learned

![Action distribution by entity type](results/action_distribution.png)

Mean count of each action per entity, PPO(λ=0.1):

| type | READ_BACK | ASK_SPELL | ASK_REPEAT | sec |
|---|---|---|---|---|
| zip | 0.11 | 0.19 | 0.00 | 1.6 |
| phone | 0.63 | 0.32 | 0.00 | 6.5 |
| dob | 0.63 | 0.33 | 0.00 | 5.8 |
| name | 0.69 | 0.56 | 0.00 | 12.3 |
| email | 0.62 | 0.78 | 0.00 | 21.5 |
| alnum_id | 0.69 | **1.11** | 0.00 | 10.4 |

In words:

1. **It triages by entity type.** Zip codes get almost nothing — in roughly 70% of
   cases it accepts the first thing it hears. ID codes get spelled more than once
   on average, because spelling cuts their error rate from 40% to 8%.
2. **It triages by confidence within a type.** The per-type numbers above are
   averages over very different individual decisions; the demo transcript below
   shows it accepting a zip at confidence 0.77 and spelling an email at 0.27.
3. **It spends more on the callers it struggles with.** Seconds per entity on the
   hardest caller vs the clearest: PPO 12.0 vs 8.4 (**ratio 1.44**), the tuned
   per-type baseline 12.5 vs 10.2 (ratio 1.27), the full scaffold 17.6 vs 16.3
   (ratio 1.08). This was the spec's secondary success criterion, and it holds.
   It has no access to the caller profile — it infers difficulty from low
   confidence, disagreeing passes and rejected read-backs within the call.
4. **It never uses ASK_REPEAT. Not once, in ~20,000 entities.** This surprised us.
   Repeating is cheaper than spelling (1.5+0.3·len vs 3.0+0.6·len seconds) but only
   cuts the error rate to 0.7× versus spelling's 0.2×, so a repeat usually leaves
   you needing another action anyway and ends up costing more in total. The
   "repeat twice and compare the two transcripts" strategy we hypothesised in the
   spec did **not** emerge — the `agreement` observation feature we built for it
   appears to go unused.

![Effort vs caller profile](results/effort_by_profile.png)

### Demo transcript (same call, two policies)

```
--- call: 4 entities [hidden: profile=hard_to_recognize, noise=medium]

AlwaysSpellThenReadBack                          PPO(lambda=0.1)
[email] heard 'thaddeusfitzwilliam@gmial.com' (conf 0.27)   <- wrong
  ASK_SPELL  (20.4s) -> correct                    ASK_SPELL  (20.4s) -> correct
  READ_BACK  (12.1s) -> YES                        READ_BACK  (12.1s) -> YES
[zip] heard '84531' (conf 0.77)                             <- already right
  ASK_SPELL   (6.0s)                               ACCEPT  (0s)
  READ_BACK   (3.8s) -> YES
[name] heard 'Yuki Keerney' / 'Yuki Kearney'
  ASK_SPELL  (10.2s) -> correct                    READ_BACK   (6.2s) -> YES
  READ_BACK   (6.2s) -> YES
[dob] heard '1995-06-07' (conf 0.63)
  ASK_SPELL   (7.8s)                               READ_BACK   (4.8s) -> YES
  READ_BACK   (4.8s) -> YES

  4/4 correct, 71.3s                               4/4 correct, 43.5s
```

Run it yourself: `python scripts/demo.py --seed 42`.

---

## 6. Generalization: a caller type never seen in training

We retrained the whole λ sweep with the `hard_to_recognize` profile removed from
the training environment, then evaluated on calls forced to that profile
(5,000 calls per cell, λ=0.1).

| policy | accuracy on `hard_to_recognize` | sec/entity | repair rate |
|---|---|---|---|
| PPO trained on all profiles | 0.9664 [0.9638, 0.9688] | 11.84 | 0.932 |
| PPO with `hard_to_recognize` held out | 0.9675 [0.9651, 0.9700] | 12.33 | 0.933 |
| PerTypeThreshold+Spell (tuned) | 0.9391 [0.9358, 0.9427] | 12.78 | 0.875 |

**There is no measurable drop** (−0.11pp, and the CIs overlap almost entirely).
The held-out policy even raised its effort on the unseen caller appropriately
(12.33s vs its own 8.31s on clear callers).

We do not think this means "RL generalizes to anything". It means that in *this*
simulator a harder caller is not a new kind of situation — it is a multiplier on
the error rate, which shows up as lower confidence and more rejected read-backs,
both of which the policy already knows how to respond to. The unseen profile is
effectively in-distribution in observation space. A caller type that broke that
assumption — one who systematically lies on read-backs, or whose errors are
structured rather than random — would be a much harder test and we have not run
it.

---

## 7. Limitations

**These are results about our simulator, not about speech recognition.** Every
number depends on assumptions we chose, listed in full below. The most important:

- **The ASR model is invented.** Errors are character-level corruptions applied at
  a configured rate, not transcription failures from a real acoustic model. Real
  ASR errors are correlated with each other, with the speaker, and across repeats
  of the same utterance — ours are redrawn independently each pass. **That last
  point almost certainly inflates the value of verification**: in the simulator,
  asking again gives a fresh draw, whereas a real recognizer often makes the same
  mistake twice on the same speaker.
- **No real users.** Caller behaviour (confirmation probabilities, immediate
  correction after rejecting) is a four-parameter cartoon.
- **Confidence is synthetic.** We sample it from two Beta distributions by
  correctness, tuned to AUROC ≈ 0.78. Real ASR confidence is miscalibrated in
  ways that vary by entity type and acoustic condition.
- **The time model is linear and invented** — real spelling time depends on the
  caller, not just the string length.
- **One wrong character costs −30 and a correct one earns +10.** That ratio is a
  stand-in for a business cost nobody measured.
- **The agent chooses an action, not words.** An LLM still has to phrase the
  request, and a badly phrased read-back performs worse than our model assumes.
- **Single training seed per λ.** We did not measure run-to-run variance in PPO
  training; the evaluation CIs cover sampling noise in the *evaluation*, not
  seed-to-seed variance in *training*.
- **The `PerTypeThreshold` baselines were tuned on 2,000 training calls** with a
  21-point threshold grid. A more aggressive baseline search (e.g. thresholds
  conditioned on confidence *and* pass count) would narrow the gap somewhat.

### Every default assumption, from `configs/default.yaml`

**Whole-entity first-pass error rate** (average caller, medium noise): zip 3%,
phone 8%, dob 8%, name 25%, email 30%, `alnum_id` 40%. Error probability =
base rate × (length/reference length)^0.5 × caller multiplier × noise multiplier ×
mode factor, capped at 0.95.

**Mode factors:** initial 1.0, repeat 0.7, spell 0.2.

**Caller profiles** (multiplier on error rate / probability of catching a wrong
read-back / sampling weight): clear 0.5× / 0.95 / 0.25; average 1.0× / 0.88 / 0.40;
hard_to_recognize 2.5× / 0.85 / 0.20; distracted 1.2× / 0.65 / 0.15. A correct
read-back is confirmed with probability 0.98.

**Line noise** (multiplier / weight / observable index): low 1.0× / 0.30 / 0.2;
medium 1.6× / 0.45 / 0.5; high 2.5× / 0.25 / 0.8. The observable estimate is the
index plus N(0, 0.18), so adjacent levels overlap heavily.

**Confidence:** correct passes ~ Beta(4.0, 2.0), incorrect ~ Beta(2.5, 3.0);
measured AUROC 0.78–0.79 per entity type (target band 0.75–0.85).

**Time costs (seconds):** ACCEPT 0; READ_BACK 2.0 + 0.35·len; ASK_SPELL
3.0 + 0.6·len; ASK_REPEAT 1.5 + 0.3·len; caller correction after a rejected
read-back 1.5 + 0.3·len; the initial capture pass is free.

**Reward:** +10 correct accept, −30 wrong accept, −λ per second, λ default 0.1,
swept over {0.02, 0.05, 0.1, 0.2, 0.4}.

**Episode:** 3–5 entities per call, uniform over the six types; at most 5 actions
per entity before ACCEPT is forced.

**Training:** PPO (SB3), MlpPolicy with net_arch [64, 64], 300k steps, 8 parallel
envs, lr 3e-4, n_steps 256, batch 256, 10 epochs, γ 0.99, GAE λ 0.95, clip 0.2,
**ent_coef 0.01** (the single deviation from SB3 defaults, to stop the policy
collapsing onto "always accept" early), vf_coef 0.5, max_grad_norm 0.5.

**Evaluation:** 5,000 held-out calls from seed base 1,000,000; tuning on 2,000
calls from seed base 0; 1,000 bootstrap resamples at the call level.

### Checks we ran against ourselves

The spec warned to investigate results that look too good. We did:

- `NeverVerify` accuracy equals the measured first-pass accuracy to 5 decimal
  places — the harness is measuring what we think it is.
- The observation vector contains no caller, noise-level or correctness field by
  construction, and a test asserts it; a policy handed a detached copy of the
  observation produces identical actions.
- PPO still loses accuracy on hard (0.965) and distracted (0.979) callers relative
  to clear ones (0.996). A policy with access to ground truth would not.
- PPO is nowhere near an oracle, which would reach 100% at near-zero time.
- Simulator error rates match their configured targets within ±2pp over 10,000
  samples per type, and confidence AUROC sits in the configured band.

---

## 8. Next steps

1. **Replace the simulated ASR with a real one** (M6 in the spec): synthesize
   caller audio, add noise at controlled SNRs, transcribe with an open-source
   model, and take confidence from token probabilities. The single most valuable
   change, because it removes the independent-redraw assumption that most likely
   flatters verification.
2. **Calibrate against real call data.** Entity-level error rates by type, caller
   confirmation behaviour and the real time cost of spelling are all measurable
   from existing call recordings.
3. **Test caller types that break the current assumptions** — structured rather
   than random errors, callers who systematically mis-confirm — since the
   generalization result above only shows transfer within one family of difficulty.
4. **Measure training variance** across seeds, and add the spec's optional DQN /
   tabular sanity check.
5. **Combine with turn-taking and phrasing.** The policy outputs an action; an
   LLM has to say it. How much of the simulated gain survives real phrasing,
   barge-in and latency is an open question.
6. **Revisit ASK_REPEAT.** It is currently dominated by spelling under our cost
   model. If real spelling is slower or more error-prone than assumed, the
   repeat-and-compare strategy may come back, and the `agreement` feature with it.

