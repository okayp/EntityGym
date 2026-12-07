# EntityGym — Learning *When* a Voice Agent Should Verify What It Heard

> **Build spec for Claude Code.** Read this whole file before writing code. Build milestone by milestone (Section 9). After each milestone, run the tests and stop to summarize what was built and what the results look like.

---

## 1. One-line summary

Build a simulated environment where a voice agent must capture an exact value from a caller (phone number, email, name, ID code) through a noisy speech recognizer, and train a reinforcement-learning policy that decides, step by step, whether to **accept**, **read back**, **ask to spell**, or **ask to repeat**, so it achieves near-perfect accuracy while spending as little call time as possible.

## 2. Background: the problem we are solving

Voice agents constantly collect exact values: names, phone numbers, dates of birth, emails, insurance/order/confirmation IDs. Speech recognition (ASR) gets these wrong far more often than ordinary words. Letters like D/T, B/V, M/N are acoustically confusable, digits get dropped, names have many spellings, email domains get mangled. One wrong character fails the whole task (wrong patient record, failed booking, lost refund).

Agents today use **fixed rules** written in their prompt:

- **Never verify** → fast, but wrong values silently enter the database.
- **Always verify** (read back, ask to spell, confirm) → much more accurate, but adds a lot of time to every call and feels robotic, even for easy values.

Recent public research (Sierra's τ-Elicitation benchmark, 2026) measured this: a scaffold that always prescribes spelling, read-back, correction and confirmation substantially raised reliable success, but cost roughly 20–30 extra seconds per call. It also found that agents do not adapt their verification effort to the callers they struggle with most, and that only a minority of detected errors were actually repaired.

**Our hypothesis:** the right amount of verification depends on context (entity type, ASR confidence, line noise, how this caller has been understood so far, what has already been tried). This is a sequential cost-vs-accuracy decision, which is exactly what RL is good at. A learned policy should reach close to "always verify" accuracy at a fraction of the time.

## 3. Goals and non-goals

### Goals
1. A clean, configurable, reproducible **Gymnasium environment** for entity capture with a realistic, entity-type-aware ASR error model and a simulated caller.
2. A set of **baseline policies** (fixed rules) that represent how agents work today.
3. A **trained RL policy** (PPO via Stable-Baselines3).
4. An **evaluation harness** producing an accuracy-vs-time comparison (Pareto frontier), plus breakdowns by entity type, caller profile and noise level.
5. A short, honest **results report** (`RESULTS.md`) with plots and tables.

### Non-goals (for this POC)
- No real phone calls, no real-time audio streaming, no production deployment.
- No training or fine-tuning of speech or language models.
- No UI beyond plots and a small CLI. (An optional demo is in Section 10.)
- The LLM that would phrase the actual spoken sentences is out of scope; the policy outputs an *action*, not words.

## 4. What we expect at the end (deliverables + success criteria)

| Deliverable | Done when |
|---|---|
| `entitygym` Python package | `pip install -e .` works; environment passes `gymnasium.utils.env_checker.check_env` |
| ASR error model + caller simulator | Unit-tested, seeded, deterministic; error rates match configured targets within tolerance |
| Baseline policies | At least 5 baselines (Section 7.1) run through the same evaluation harness |
| Trained RL policy | Trains from a single CLI command in under ~30 minutes on a laptop CPU |
| Evaluation harness | One command produces all tables and plots from fixed evaluation seeds |
| `RESULTS.md` | Contains the Pareto plot, per-type and per-caller breakdowns, and a plain-language summary including negative results and limitations |

**Primary success criterion:** on held-out evaluation episodes, the RL policy's (accuracy, avg seconds) points lie **on or beyond** the frontier traced by the best tuned threshold baseline, i.e. for a matched time budget it is more accurate, or for matched accuracy it is faster.

**Secondary criteria:**
- On the hardest caller profile, the RL policy verifies *more* than on easy callers (it adapts), unlike the fixed baselines.
- Higher repair rate (fraction of initially wrong captures that end up correct) than fixed baselines at similar time cost.

If the RL policy does **not** beat the tuned baselines, that is still a valid result. Report it honestly and analyze why (e.g., the simulator may be too simple for a learned policy to have an advantage).

## 5. Core concepts and terminology

- **Entity:** one exact value to capture (e.g., `B74D92`).
- **Capture pass:** one time the caller says the value and the ASR transcribes it. Produces a *hypothesis* and a *confidence score*.
- **Hypothesis:** the agent's current best guess of the value.
- **Call:** a sequence of 3–5 entities from the same caller, so the policy can use "how well have I understood this caller so far?"
- **Accept:** commit the current hypothesis. Correct if it exactly equals the true value (after normalization; see 6.1).

## 6. Environment design

### 6.1 Entity generator
Entity types (each with a generator, a normalizer, and a difficulty profile):

| Type | Example | Notes |
|---|---|---|
| `zip` | `94107` | Easy, short, digits only |
| `phone` | `4155550192` | Digits; chunking and dropped digits |
| `dob` | `1987-03-14` | Date; month/day confusions, "thirteen/thirty" |
| `name` | `Siobhan Kearney` | Spelling variants are the main risk; include a pool of common and uncommon names |
| `email` | `j.doe92@gmail.com` | Dots/underscores/domain errors |
| `alnum_id` | `B74D92` | Hardest: no linguistic structure |

Normalization: case-insensitive, strip spaces and dashes for numeric types; names and emails compared case-insensitively.

### 6.2 Caller simulator
Each call samples a hidden **caller profile**. Defaults (all configurable in YAML):

| Profile | Base ASR difficulty multiplier | Prob. of catching a wrong read-back |
|---|---|---|
| `clear` | 0.5× | 0.95 |
| `average` | 1.0× | 0.88 |
| `hard_to_recognize` (heavy accent / mumbling) | 2.5× | 0.85 |
| `distracted` | 1.2× | 0.65 (often says "yes" to a wrong read-back) |

Each call also samples a **line noise level** ∈ {low, medium, high} multiplying error rates (e.g., 1.0×, 1.6×, 2.5×).

Caller behavior per agent action:
- On a **read-back of a correct value**: says "yes" with p≈0.98 (small chance of a false "no").
- On a **read-back of a wrong value**: says "no" with the profile's catch probability; otherwise wrongly confirms. If "no", the caller immediately repeats the value → triggers a new capture pass (in `repeat` mode).
- On **ask to spell**: the caller spells the value character by character (NATO-style "D as in dog") → a capture pass in `spell` mode.
- On **ask to repeat**: the caller says it again, more slowly → a capture pass in `repeat` mode.

### 6.3 ASR error model
Character/token-level corruption with **entity-type-specific confusion patterns**. Must include at least:
- **Letter confusions:** the "E-set" (B, C, D, E, G, P, T, V, Z), M/N, F/S, A/J/K, I/Y.
- **Digit errors:** 5/9, "fifteen/fifty", "thirteen/thirty", "oh" vs 0, dropped or duplicated digits in long sequences.
- **Names:** plausible spelling variants (Jon/John, Catherine/Kathryn, Siobhan→Shivon), plus phonetic substitutions.
- **Emails:** dot/underscore swaps, digits dropped, domain mangling (`gmail` → `g mail` / `gmal`).

Error rate per pass = base rate (by entity type and length) × caller multiplier × noise multiplier × mode factor.

| Mode | Error factor (default) |
|---|---|
| `initial` | 1.0 |
| `repeat` (slower) | 0.7 |
| `spell` | 0.2 |

Starting default base rates should roughly produce: `zip` ~3%, `phone` ~8%, `dob` ~8%, `name` ~25%, `email` ~30%, `alnum_id` ~40% whole-entity error on an average caller with medium noise. These are **assumptions**; put them in config and log them in the report. (Public ASR entity benchmarks show alphanumerics and names are by far the worst categories, which these defaults reflect.)

**Confidence score:** each pass returns a confidence in [0,1] that is *informative but imperfect*. Implement as a noisy signal correlated with correctness (e.g., sample from different Beta distributions for correct vs incorrect passes), configurable so that its AUROC for separating correct from incorrect passes is roughly 0.75–0.85 by default. Confidence must not leak the ground truth perfectly.

### 6.4 Time cost model (seconds, configurable)
| Action | Default cost |
|---|---|
| `ACCEPT` | 0 |
| `READ_BACK` | 2.0 + 0.35 × entity length |
| `ASK_SPELL` | 3.0 + 0.6 × entity length |
| `ASK_REPEAT` | 1.5 + 0.3 × entity length |
| Caller correction after a rejected read-back | same as `ASK_REPEAT` |

The initial capture pass is free (every policy pays it equally).

### 6.5 Hypothesis tracking
- The hypothesis is updated after every capture pass to that pass's output.
- Track all hypotheses for the current entity. Expose a feature for **agreement**: number of passes that exactly match the current hypothesis. (Two independent passes agreeing is strong evidence; the policy may learn "repeat and compare" as a cheap check.)
- A read-back answered "yes" sets a `confirmed` flag on the current hypothesis.

### 6.6 Gymnasium interface
- **Episode = one call** (3–5 entities, random types).
- **Action space:** `Discrete(4)` → `ACCEPT`, `READ_BACK`, `ASK_SPELL`, `ASK_REPEAT`.
- **Per-entity cap:** after 5 actions on one entity, the environment forces `ACCEPT`.
- **Observation (flat vector, normalized):**
  - entity type (one-hot), entity length
  - current pass confidence, mode of current pass (one-hot)
  - number of passes so far for this entity, agreement count, `confirmed` flag
  - whether the last read-back was rejected
  - actions taken so far on this entity (counts per action)
  - call-level history: number of entities done, fraction of earlier read-backs rejected, mean confidence so far in this call
  - observable noise estimate (true noise level + Gaussian noise; the true level is hidden)
- **Hidden (never observed):** true value, caller profile, true noise level.
- **Reward:**
  - on `ACCEPT` correct: `+R_correct` (default +10)
  - on `ACCEPT` wrong: `−R_wrong` (default −30)
  - every action: `−λ × seconds` (default λ = 0.1)
- `info` dict must include: true value, accepted value, correct flag, seconds spent, caller profile, noise level, and entity type (for evaluation only).

## 7. Policies to compare

### 7.1 Baselines (fixed rules)
1. `NeverVerify` → always `ACCEPT` immediately.
2. `AlwaysReadBack` → read back once; if rejected, take the correction and read back again (up to cap); accept when confirmed.
3. `AlwaysSpellThenReadBack` → the "full scaffold": spell, then read back, then accept when confirmed.
4. `ConfidenceThreshold(t)` → accept if confidence ≥ t, else read back; sweep t to trace a frontier.
5. `PerTypeThreshold` → a separate threshold per entity type, tuned by grid search on training seeds (the strongest hand-tuned baseline; important for a fair comparison).

### 7.2 RL policy
- PPO from Stable-Baselines3 with an MLP policy; default hyperparameters first, light tuning only.
- Train **one policy per λ value** in a sweep (e.g., λ ∈ {0.02, 0.05, 0.1, 0.2, 0.4}) so the RL policies also trace a frontier.
- Optional sanity check: a simple tabular Q-learning or DQN version, to confirm PPO is not doing something strange.

## 8. Evaluation

- Fixed evaluation seeds, separate from training seeds. At least 5,000 evaluation calls per policy. Report 95% confidence intervals (bootstrap).
- **Metrics:** exact-match accuracy, wrong-accept rate, average seconds per entity, repair rate (initially wrong first pass → correct final value), average actions per entity.
- **Breakdowns:** by entity type, caller profile, noise level.
- **Plots** (matplotlib, saved as PNG to `results/`):
  1. **Pareto plot:** x = avg seconds per entity, y = accuracy. Threshold-sweep baselines as a line, fixed baselines as points, RL λ-sweep as a line. *This is the headline figure.*
  2. Accuracy and seconds by caller profile (grouped bars) for the main policies.
  3. Action distribution by entity type for the RL policy (which action it chooses for which entity types).
  4. Verification effort vs caller profile: does the RL policy spend more time on hard callers?
- **Generalization test:** train with `hard_to_recognize` callers held out; evaluate on them. Report how much performance drops vs a policy trained on all profiles.

## 9. Milestones (build in this order)

**M1. Simulator core.** Entity generators, normalizers, caller profiles, ASR error model, confidence model, time model. All config-driven (YAML). Unit tests: determinism under a seed, error rates within ±2 percentage points of targets over 10k samples, confidence AUROC in the configured range.
*Stop and report: a table of measured error rates and AUROC per entity type and caller profile.*

**M2. Gymnasium environment.** `EntityCaptureEnv` per Section 6.6. Pass `check_env`. Tests for reward correctness, forced accept at cap, read-back/correction dynamics, and hidden state never leaking into observations.
*Stop and report: a few printed example episodes (human-readable trace of actions, hypotheses, confidences, rewards).*

**M3. Baselines + evaluation harness.** All baselines from 7.1, the evaluation runner, metrics, bootstrapped CIs, and plots 1–2 for baselines only. Sanity check: `NeverVerify` accuracy ≈ 1 − configured first-pass error rate.
*Stop and report: baseline table and Pareto plot.*

**M4. RL training.** PPO training script with λ sweep, saved models, training curves. Then full evaluation including RL.
*Stop and report: full Pareto plot and breakdowns.*

**M5. Analysis + report.** Generalization test, action-distribution plots, and `RESULTS.md` (see Section 11).

**M6 (optional stretch). Real audio backend.** Add an alternative ASR backend with the *same interface* as the simulated one: generate caller audio with an open-source TTS, add noise at controlled SNRs, transcribe with an open-source ASR (e.g., Whisper via faster-whisper) and derive confidence from token probabilities. Pre-compute and cache transcripts offline so training stays fast. Check package availability and ask before adding heavy dependencies.

## 10. Optional demo (only after M5)

A small script `demo.py` that plays out one call as a readable transcript, e.g.:

```
[alnum_id] true=B74D92 | heard=B74T92 (conf 0.58, noisy line, caller misheard once already)
  RL policy → ASK_SPELL   (+6.6s)  heard=B74D92 (conf 0.91)
  RL policy → ACCEPT      ✓ correct
[zip] true=94107 | heard=94107 (conf 0.93)
  RL policy → ACCEPT      ✓ correct  (0s spent verifying)
```

with a side-by-side run of `AlwaysSpellThenReadBack` on the same call for comparison.

## 11. Results report (`RESULTS.md`) must contain

1. A plain-language summary (5–8 sentences) of what was found, written for a non-RL reader.
2. The Pareto plot and a short interpretation.
3. A main table: each policy's accuracy, wrong-accept rate, avg seconds, repair rate (with CIs).
4. Breakdowns by entity type and caller profile.
5. What the RL policy learned (action patterns per entity type and caller condition), described in words.
6. Generalization result.
7. **Limitations, stated honestly:** results depend on simulator assumptions (error rates, confidence model, caller behavior); simulated ASR is not real ASR; no real users. List every default assumption from the config.
8. Next steps (e.g., real audio backend, combining with turn-taking, calibrating the simulator from real call data).

## 12. Tech stack and repository layout

- Python 3.11, `gymnasium`, `stable-baselines3`, `numpy`, `pandas`, `matplotlib`, `pyyaml`, `pytest`. Nothing heavier for M1–M5.

```
entitygym/
├── pyproject.toml
├── README.md               # how to install, run, reproduce
├── SPEC.md                 # this file
├── RESULTS.md              # written in M5
├── configs/
│   └── default.yaml        # all simulator, reward and time parameters
├── entitygym/
│   ├── entities.py         # generators + normalizers
│   ├── caller.py           # caller profiles + behavior
│   ├── asr.py              # ASR error + confidence models (interface for M6 backend)
│   ├── timing.py           # time cost model
│   ├── env.py              # EntityCaptureEnv
│   ├── policies/
│   │   ├── baselines.py
│   │   └── rl.py           # loading/wrapping trained SB3 models
│   └── eval/
│       ├── runner.py
│       ├── metrics.py
│       └── plots.py
├── scripts/
│   ├── train.py            # python scripts/train.py --config configs/default.yaml --lam 0.1
│   ├── evaluate.py         # runs all policies, writes results/
│   └── demo.py
├── results/                # generated tables (CSV) and plots (PNG)
└── tests/
```

## 13. Engineering rules for Claude Code

- **Everything configurable, nothing magic:** every number in Sections 6–8 lives in `configs/default.yaml`.
- **Reproducible:** every random component takes a seed; evaluation must give identical results on re-run.
- **No ground-truth leakage:** hidden state must never appear in observations. Add a test for this.
- **Same harness for everyone:** baselines and RL go through the exact same evaluation code and seeds.
- **Keep it small and readable:** prefer clear code over clever code; type hints and docstrings on public functions.
- **Stop at each milestone** and summarize results before continuing. If a result looks suspicious (e.g., RL reaches 100% accuracy at 0 seconds), investigate leakage or bugs before moving on.
- **Ask before** adding dependencies beyond Section 12, changing the reward design, or changing the scope.

## 14. References (context, not dependencies)

- Sierra, *τ-Elicitation: Benchmarking multi-turn entity extraction in voice agents* (2026), https://arxiv.org/pdf/2609.13602
- Sierra blog, *τ-Entity: Can voice agents get the details right?*, https://sierra.ai/kr/blog/tau-entity-can-voice-agents-get-the-details-right
- Hume AI, *When low word error rate is not enough: Measuring entity accuracy in ASR*, https://hume.ai/blog/asr-entity-accuracy-benchmark
- AssemblyAI, *The voice agent accuracy problem nobody benchmarks*, https://www.assemblyai.com/blog/voice-agent-accuracy-problem-benchmarks
- τ-bench / τ-Voice (voice agent benchmark framework), https://github.com/sierra-research/tau2-bench
- Stable-Baselines3 docs, https://stable-baselines3.readthedocs.io

