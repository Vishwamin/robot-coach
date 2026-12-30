# Can a robot coach trained on simulated humans be trusted on a different kind of learner?

A simulation study of shared control under delay

Vishwamin Patha, December 2026. Simulation only; no human participants. Code: this repository.

## 1. Question

A robot that corrects your movements can make you look skilled while you practise without making you skilled. Coaches that decide how much to help are often trained or designed using a mathematical model of the learner, but real people may not learn that way.

**Research question.** If a reinforcement learning (RL) coach is trained to maximize a learner's unaided skill one week later, does it still work on a learner who learns by a different mechanism than the one it was trained on, and how does control delay change this?

## 2. Set-up

**Task.** A simulated two-link planar arm (links 0.30 m and 0.25 m) traces a circle of 10 cm radius in 4 s. The hand position comes from forward kinematics; the reference joint angles come from inverse kinematics.

**Shared control.** The executed command is `lam * expert + (1 - lam) * human`. The coach sets `lam` in [0, 1] before each practice trial. The human command carries tremor-like noise that shrinks with skill; low skill also means reacting late. The expert command leads the reference by the known link delay plus the joint's natural lag. Control delay is 0, 100, 200, 300 or 400 ms.

**Joint plant.** Each joint is a second-order system (4 Hz, damping 0.9). This is a simplification, not a MuJoCo physics model.

**Learners (all constants are my assumptions, not measured human values).**

| Model | Mechanism |
|---|---|
| M1 two-state | Fast memory that forgets quickly plus slow memory that lasts |
| M2 one-state | One skill variable that grows with effortful practice and decays |
| M3 reliance | Like M2, but receiving help builds reliance, which reduces learning and unaided skill |
| M4 demonstrations | Watching the robot perform also teaches. Never used for training the M1-only or mixed coaches |

In every model, learning needs effort (`1 - lam`) and an error that is neither too small nor hopeless. A session is 60 practice trials, followed by a simulated week without practice (forgetting constants differ by model).

**Coach.** A small neural network (5 inputs, 6 hidden units) observes last-trial error, a running average of error, progress through the session, the previous `lam` and error change. It sees error with 10% noise and cannot see the learner's true skill. It is trained with evolution strategies, a black-box RL method, with reward equal to minus the unaided tracking error one week later.

**Comparisons.**
- No help, always help (0.9), constant help, linear fading, and error-based assist-as-needed. Constant, fading and assist-as-needed are tuned once on M1 at 100 ms, the same condition the coach trains on.
- An *oracle* simple rule: the best of constant, fading and assist-as-needed, re-tuned separately for every test cell using test information. It is an upper bound for simple rules, not a fair competitor.
- RL coach trained on M1 only (8 seeds), RL coach trained on a mix of M1, M2 and M3 (8 seeds), and leave-one-model-out coaches trained on three models and tested on the fourth (3 seeds each).

**Evaluation.** 600 simulated learners per model and delay, with the same random learners for every policy. Seed ranges in the figures show variation from coach training only.

## 3. Results

![Skill one week later against control delay](fig1_week_later_error.png)

![Transfer to learners the coach was not trained on](fig2_transfer.png)

1. **Looking skilled during practice is not the same as being skilled.** On M1 at 100 ms, "always help" cut practice error to 0.82 cm, yet unaided error after the week was 8.08 cm, against 5.23 cm for no help at all.
2. **The coach beats help rules tuned once.** On M1 to M3, the M1-trained coach had 14.8% lower one-week error than assist-as-needed and 12.7% lower than fading, averaged over delays. At 300 and 400 ms the gaps were 25.1% and 23.1%.
3. **It matches, but does not beat, the oracle simple rule on M1 to M3.** The coach was within about ±2% of the oracle, which is inside the seed-to-seed range, so I cannot claim an advantage. One fixed coach matches rules re-tuned for every condition.
4. **Training on a mix of learner models did not help** on M1 to M3. The mixed coach was slightly worse than the M1-only coach.
5. **The coach failed on M4.** It was about 30 to 34% worse than the oracle, which for M4 is simply "always help" (help teaches there). It still beat the tuned fading and assist-as-needed rules on M4 (4.5 cm against 5.0 to 5.1 cm). Coaches trained on the other three models, including one coach evaluated on M4 after training on M1, M2 and M3, showed the same failure, so adding more learner types of the same kind does not fix it.
6. **The coach asks for little help.** Its mean `lam` rose from about 0.1 at 0 ms to about 0.3 at 400 ms, similar to the oracle on M1 to M3, but on M4 the oracle uses 0.9.

## 4. Interpretation

My explanation, which I have **not tested**, is that error alone cannot reveal whether help teaches or harms. On M1 to M3 more help means worse unaided skill, and on M4 the reverse, yet in a session the coach sees only a noisy error. A coach that probes, for example by briefly reducing help and watching the response, or one with memory across sessions, might identify the regime. That is the natural next experiment.

## 5. Limitations

- **Everything is simulated.** The learner models share my assumptions and cannot show how real people learn. Results should be read as a stress test of coach design, not as evidence about humans.
- **M4 was added after I saw M1 to M3 results**, because those three models behaved alike. It was not specified in advance.
- **Not MuJoCo.** The arm uses analytical kinematics and a linear joint model with a precomputed error table, so a laptop can run the study in minutes.
- **The expert knows the delay exactly.** Real delay estimation would add error.
- **Small numbers of seeds** (8, and 3 for leave-one-out) and no formal significance tests.
- **Novelty is unconfirmed.** I have not completed a literature review. Related work on assist-as-needed and RL assistance exists, and my contribution is at most this particular robustness test.
- No hardware, EMG or human trial has been done.

## 6. Reproduce

See `README.md`. All runs are seeded; a spot-check recomputation matched the saved results to six decimals.

## Follow-up: does an unaided probe trial fix the held-out model? (probe.py)

Hypothesis from the first study: error alone cannot tell whether help is teaching or harming, so a coach that also sees the person's unaided error should do better on the held-out model M4.

Test: every 10th trial the robot gives no help (a probe). Two coaches, trained on M1+M2+M3 only at 100 ms, 6 seeds each. "Probe-aware" sees the last probe error and the time since it. "Probe-blind" pays for the same probe trials but cannot see them. Mean one-week-later unaided error (cm), averaged over 0 to 400 ms:

| Model | Oracle | Mix coach (no probes) | Probe-blind | Probe-aware |
|---|---|---|---|---|
| M1 | 5.11 | 5.31 | 5.63 | 5.80 |
| M2 | 4.28 | 4.37 | 4.62 | 4.79 |
| M3 | 4.71 | 4.72 | 4.92 | 5.08 |
| M4 (held out) | 3.46 | 4.61 | 4.80 | 4.91 |

Result: the hypothesis is not supported in this form. Probe-aware was not better than probe-blind on any model (M4: 4.91 against 4.80, with per-seed means from 4.81 to 5.01 for aware and 4.69 to 4.95 for blind). Forced probes cost about 0.3 to 0.5 cm on M1 to M3.

Possible explanation (untested): training contains no world where "keep helping when unaided error stays high" is the right response, so there is nothing for the coach to learn to do with the probe information. The information is available, but the training set gives no reason to use it. Testing this would need a coach trained with M4-like learners, which would no longer be a held-out test. Other limits: fixed probe schedule, one training delay, 6 seeds, no significance test. Data: `probe_results.csv`, `probe_weights.npy`.

## Stage 2: the command travels over a lossy, jittery link (netlink.py)

Setup: 100 ms base delay, exponential jitter (0, 50, 100 ms), packet loss 0 to 30% (independent or bursty), out-of-order arrival. Operator skill 0.6, expert help 0.5, 200 runs per cell, same noise and network for every strategy. Receiver strategies: hold the last packet; straight-line extrapolation; a constant-velocity Kalman filter on the packet stream predicted forward by packet age; a playout buffer. The Kalman parameters were chosen on separate seeds (loss 10%, jitter 50 ms). Optional shield: stop if the newest packet is over 300 ms old, and limit the command to 0.4 rad from the current angle.

Findings (see `fig3_network_link.png`, `netlink_results.csv`, `netlink_blackout.csv`):
- With bursty loss and 50 ms jitter the Kalman receiver had the lowest RMS error at every loss level: 1.28 cm at 0% loss against 1.52 for hold, 1.78 for extrapolation and 2.00 for the buffer, and 1.37 cm at 30% bursty loss against 1.73, 2.28 and 2.20. Under the harshest link (30% bursts, 100 ms jitter) hold and Kalman were equal (1.47 and 1.50).
- Naive extrapolation was the worst under bursty loss, because it amplifies tremor noise over the packet age.
- Blackout stress test (5% bursty loss, 50 ms jitter, one random outage per run): at 600 ms the share of runs whose peak deviation exceeded 10 cm was 3% for Kalman, 12% for hold, 36% for the buffer and 46% for extrapolation. At 1000 ms every strategy failed in most runs.
- The shield helped extrapolation (46% to 22% at 600 ms) and did nothing for hold and the buffer, which already stop. It made the Kalman receiver worse at 600 to 1000 ms, because stopping is a worse guess than predicting a smooth reference. A simple "stop" shield gives no guarantee here, because the target keeps moving while the arm waits.

Limits: the learned coach from stage 1 is not yet in this loop, this stage uses fixed help and skill; one operator setting; one seed set per cell and no significance tests; the link is a statistical model, not a recorded or ns-3 trace; the 10 cm threshold and 300 ms stop time are my choices. No embedded timing was measured.

## Stage 3: the stage-1 coaches on a lossy link, with no retraining (linkcoach.py)

I rebuilt the skill-by-help error table through the lossy-link simulation (stage 2) for three links, and re-ran the existing coaches (trained on plain delay) and all baselines on those tables. Mean one-week-later unaided error (cm), 600 simulated learners per model, 8 coach seeds, tuned baselines as before:

| Learner models | Link | Fading | Assist-as-needed | RL (M1-trained) | RL (mixed) | Oracle |
|---|---|---|---|---|---|---|
| M1 to M3 | plain 100 ms delay | 3.79 | 3.84 | 3.65 | 3.64 | 3.78 |
| M1 to M3 | jitter 50, 20% bursts, hold | 3.93 | 4.12 | 3.80 | 3.81 | 3.95 |
| M1 to M3 | jitter 50, 20% bursts, Kalman | 3.60 | 3.76 | 3.42 | 3.41 | 3.60 |
| M1 to M3 | jitter 100, 30% bursts, Kalman | 3.65 | 3.83 | 3.44 | 3.43 | 3.65 |
| M4 (held out) | plain 100 ms delay | 3.97 | 4.13 | 3.92 | 3.96 | 2.98 |
| M4 (held out) | jitter 100, 30% bursts, Kalman | 3.80 | 4.10 | 3.75 | 3.79 | 2.72 |

- On M1 to M3 the M1-trained coach stayed below assist-as-needed on every link, by 4.9% on the plain delay and by 7.8% to 10.2% on the lossy links, with no retraining.
- It was 3.4% to 5.8% below the oracle at this delay. Earlier, averaged over all five delays, I reported it as matching the oracle within about 2%; the two results are not in conflict only if you remember that this table is one delay slot and the oracle is a family of simple rules.
- The Kalman receiver lowered every policy's error against the hold receiver on the same link (for example 3.42 against 3.80 for the M1-trained coach), so the link receiver mattered more than the coach choice.
- The held-out M4 gap remained: the coach was about 38% worse than the oracle on the hardest link (3.75 against 2.72).

Limits: the link only enters the coaching simulation through the error table, so this tests the coach's sensitivity to the table, not a coach acting inside a live packet loop. The learner models are unchanged assumptions. No significance tests. Data: `link_coach_results.csv`, `link_tables.npy`.

## Stage 4: a bounded shield (shield.py)

Stage 2 scored "safety" as a tracking error over 10 cm, which is a task metric. Here safety means no lurch: a run lurches if any joint exceeds 1.55 rad/s, which is 2 times the nominal path's peak joint speed (0.77 rad/s). The threshold was fixed before the runs. Three shields on a link with 5% bursty loss, 50 ms jitter and one random blackout per run, 200 runs per cell: none; the stop-shield (stop after 300 ms of silence); and a bounded shield (extrapolation fades out over 800 ms and the command changes by at most 1.2 rad/s).

Design note: I first set the slew limit to 2 rad/s, which was above the lurch threshold, so it could not pass. I lowered it to 1.2 rad/s after seeing that. The result below uses 1.2 rad/s.

| Blackout | Receiver | Lurch runs: none / stop / bounded | RMS error cm: none / bounded | Runs over 10 cm: none / bounded |
|---|---|---|---|---|
| 0 ms | Kalman | 66% / 66% / 0% | 1.24 / 1.28 | 0% / 0% |
| 300 ms | Kalman | 88% / 93% / 0% | 1.38 / 1.59 | 0% / 0% |
| 600 ms | Kalman | 98% / 100% / 0% | 1.90 / 3.09 | 3% / 10% |
| 600 ms | extrapolation | 100% / 100% / 0% | 3.41 / 3.13 | 46% / 16% |
| 600 ms | hold | 100% / 100% / 0% | 2.74 / 3.54 | 12% / 28% |

- The speed bound holds by construction, because the command cannot change faster than the slew limit. It is not a surprising result. The useful part is the cost.
- Without any shield, the Kalman receiver exceeded the lurch threshold in 66% of runs even with no blackout, because velocity corrections jump when packets arrive in bursts. The stop-shield did not help with this.
- The cost of the bound is tracking: at 600 ms the Kalman receiver's RMS error rose from 1.90 to 3.09 cm and its share of runs over 10 cm from 3% to 10%. For hold the bounded shield made things worse on both measures. For extrapolation it improved both.
- At a 1000 ms blackout no strategy or shield kept the hand near the path. A shield bounds speed, not task success.

Limits: the guarantee is on commanded speed in this linear plant model, not a verified safety proof; one operator setting and one seed set; thresholds are my choices; the slew limit was changed after a first run. Data: `shield_results.csv`.

## Stage 5: the Kalman receiver in fixed-point arithmetic (fixedpoint.py)

A 32-bit microcontroller without a floating-point unit runs integer maths, so I re-implemented the receiver's Kalman filter in Q-format integers (F fractional bits, 64-bit products shifted back down, divisions in integers) and compared it with the floating-point filter on identical packet streams: 40 runs, 10% bursty loss, 50 ms jitter. Figure: `fig4_fixed_point.png`. Data: `fixedpoint_results.csv`.

| F (fractional bits) | RMS command difference from float | Worst-case difference | Mean path error (float 1.277 cm) |
|---|---|---|---|
| 10 | 2.7e-2 rad | 2.1e-1 rad | 1.408 cm |
| 12 | 8.4e-3 rad | 8.3e-2 rad | 1.297 cm |
| 16 | 4.1e-3 rad | 2.7e-2 rad | 1.278 cm |
| 20 | 3.3e-4 rad | 1.7e-3 rad | 1.277 cm |
| 24 | 1.5e-5 rad | 1.3e-4 rad | 1.277 cm |

- At 14 or more fractional bits the closed-loop path error equals the float filter's to three decimals. At 10 bits it is 10% worse, so there is a real word-length threshold.
- The command itself matches the float filter more closely as bits are added, falling about 4 times for every 2 bits. For the command to agree within 0.001 rad on average, about 20 fractional bits are needed; for tracking alone, 14 to 16 are enough because the arm's plant smooths the command.
- The RMS difference rose slightly between 12 and 14 bits (8.4e-3 to 1.1e-2). I did not investigate it; it may come from rounding of the small process-noise constant, which is only about 0.08 of a least-significant bit at F=12.
- Stored states fit in int32 at every F tested, and products fit in int64. I did not check the intermediate sums in the covariance prediction; they can exceed 32 bits (the packet gap enters squared), so those must be kept in 64-bit.
- One packet update costs 15 multiplies and 2 divides, plus 2 multiplies per joint each tick for the output. State is about a dozen 32-bit words (about 50 bytes).
- Rough time estimate, using ASSUMED costs of 10 cycles per 64-bit multiply and 60 per divide: about 270 cycles for an update, about 1.1 microseconds at 240 MHz, far below a 10 ms tick. This is an estimate, not a measurement; the costs depend on the chip and compiler.

Limits: one operator setting and link; the filter's tuning constants are the ones from stage 2; no code was run on a microcontroller; the integer code is Python, not C.

## Stage 6: robustness curves (robust.py, plot_robust.py)

The stage-1 failure on M4 was a single yes-or-no result. To see where it starts, I tested the existing coaches (trained on M1 to M3 at 100 ms, not retrained) on a dial of learners. Figure: `fig5_robustness.png`; data: `robust_results.csv`; 600 learners per cell, 8 coach seeds, tested at 100 and 300 ms.

**A. Mechanism dial alpha.** Learners are M2 at alpha 0 and the held-out M4 at alpha 1 (watching the robot teaches as well), and beyond 1 an even stronger demonstration effect.
- The coach stays below the once-tuned assist-as-needed and fading rules at every alpha tested: 5 to 6% below assist-as-needed at 100 ms, and 13 to 26% below at 300 ms.
- Against the oracle it is close up to alpha 0.75 (within about 4% at 100 ms and 5% at 300 ms), then falls away: 29% worse at alpha 1 and 114% worse at 1.5 (100 ms), because from about alpha 0.75 the best simple rule becomes "always help", which the coach never chooses.
- Across the 8 coach seeds the spread was small (for example 3.92 to 3.99 cm at alpha 1, 100 ms), so the trend is not a seed artefact.

**B. Parameter drift kappa** (M2, learning rate multiplied by 0.25 to 4, same mechanism): the coach stayed within 5% of the oracle at 100 ms and 6% at 300 ms across the whole range, and below assist-as-needed except at 4 times the learning rate at 100 ms, where it was 2% worse (2.68 against 2.62 cm).

**Reading it:** a coach trained on M1 to M3 tolerates quite large changes in the numbers of a learner (a 16-fold range of learning rate) but not a change in mechanism where help itself teaches. The break point is where "help more" becomes the right answer and a policy trained only on worlds where heavy help is harmful has no reason to choose it. This is an explanation consistent with the curve, not a tested cause.

Limits: the alpha family is one interpolation I chose, built so that its ends are M2 and M4 exactly; the learner constants are assumptions; the oracle is a family of simple rules; no significance tests; 100 and 300 ms only.

## Stage 7: confidence intervals (stats.py)

Paired bootstrap, 95%, 4000 resamples. Part 1 uses fresh learner populations (800 per model, seeds not used before), paired by learner. Part 2 uses fresh link and noise seeds, 1000 runs, paired by run. Files: `stats_coach.csv`, `stats_link.csv`.

**What these intervals cover and what they do not.** They show how much the result moves when a different set of learners or runs is drawn, with the same 8 trained coaches. They do not cover coach training seeds, and they do not cover my modelling assumptions. The coach seeds vary much more: at 300 ms on M1 to M3 the 8 M1-trained coaches had mean errors from 5.21 to 5.69 cm (about 9% apart); at 100 ms the spread was 3.65 to 3.67 cm.

**Coach against baselines (M1-trained coach, percent difference in week-later error; negative means the coach is lower):**

| Learners | Delay | vs assist-as-needed | vs fading | vs oracle |
|---|---|---|---|---|
| M1 to M3 pooled | 100 ms | -5.0% [-5.1, -4.8] | -3.6% [-3.7, -3.5] | -3.4% [-3.5, -3.3] |
| M1 to M3 pooled | 300 ms | -25.7% [-26.2, -25.2] | -21.1% [-21.6, -20.7] | +0.1% [-0.1, 0.4] |
| M4 held out | 100 ms | -5.6% [-5.9, -5.2] | -1.5% [-1.6, -1.3] | +28.8% [27.4, 30.1] |
| M4 held out | 300 ms | -17.7% [-18.1, -17.3] | -13.9% [-14.3, -13.5] | +28.8% [28.4, 29.3] |

- The earlier "14.8% lower than assist-as-needed" is an average over all five delays. At 100 ms alone the gap is 5%, and at 300 ms it is 26%, so it grows with delay.
- Against the oracle the coach was 3.4% lower at 100 ms and level at 300 ms. The oracle is picked among simple rules on the test learners themselves, so it is not a fair rival, and the wording should be "within a few percent", not "beats".
- The M4 gap to the oracle (+29%) is stable across both delays and its interval is far from zero. The coach still beats the once-tuned rules on M4.

**Link receivers and shield (1000 runs per cell; mean RMS error in cm, and rates of runs over 10 cm off the path or above the lurch speed):**

| Scenario | Comparison | Result |
|---|---|---|
| Bursty loss 20%, jitter 50 ms | Kalman minus hold, RMS | -0.34 cm [-0.35, -0.32] (1.31 against 1.64) |
| Bursty loss 20%, jitter 50 ms | Kalman minus extrapolation, RMS | -0.78 cm [-0.81, -0.76] |
| Blackout 600 ms, loss 5% | Kalman minus hold, RMS | -0.85 cm [-0.88, -0.82] |
| Blackout 600 ms, loss 5% | Runs over 10 cm: Kalman 7% against hold 16% | -8.7 points [-11.3, -6.1] |
| Blackout 600 ms, loss 5% | Runs over 10 cm: Kalman 7% against extrapolation 48% | -40.7 points [-44.0, -37.4] |
| Bursty loss 20% | Bounded shield minus none: lurch runs | 79% to 0% (-79 points [-81.5, -76.5]); RMS cost +0.10 cm |
| Blackout 600 ms | Bounded shield minus none: lurch runs | 96% to 0% (-96 points [-97.2, -94.8]); RMS cost +1.19 cm [1.17, 1.22] |

Limits: these are intervals over runs for one fixed configuration of the link, operator and tuning, so the Kalman advantage is shown for this setting only, not for all links. Earlier I found hold tied with Kalman under the harshest link (100 ms jitter, 30% bursts); that case was not re-tested here.
