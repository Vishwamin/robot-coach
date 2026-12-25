# Robot coach robustness study

## Why this project

Robots that help a person learn a motor skill (rehabilitation arms, surgical trainers, teleoperated tools) face a trap. The more the robot helps, the better the learner looks during practice, but the less the learner may actually learn. A shared-control robot also works through a communication link, so every command arrives late. Delay makes the human's job harder and tempts a system to help more.

## The question

Can a small learned coach decide *how much* the robot should help, moment to moment, so that the learner is better **unaided one week later**? And can a coach trained on one mathematical model of a learner be trusted on other learners it never saw, under 0 to 400 ms of control delay?

## What I built

- A two-link planar arm with real forward and inverse kinematics, a second-order joint plant, tremor-like noise and a command delay.
- Shared control: `executed = lam * expert + (1 - lam) * human`, where `lam` is set by the coach.
- Four simulated learner models (two-state memory, one-state, reliance on help, learning from demonstrations). The last is held out of training.
- A coach: a small neural network (5 inputs, 6 hidden units) trained by evolution strategies. It sees only noisy error and session progress, never the learner's true skill.
- Baselines: no help, always help, constant, fading, assist-as-needed, and an oracle rule tuned with test information (an upper bound, not a fair rival).
- Leave-one-model-out transfer tests, to measure how the coach behaves on learners it was not trained for.

## What I found

Always helping looks best during practice and is worst a week later. The learned coach beat the tuned fading and assist-as-needed rules, and matched but did not beat the oracle, within seed noise. On the held-out demonstration-learning model it failed to match the oracle, so training on one learner model does not guarantee behaviour on another. That is the main result. Full numbers and limitations are in `REPORT.md`.

## What this is not

It is simulation only. The learner models are my assumptions, not data from people. There are 8 training seeds (3 for leave-one-out) and no formal significance tests. I have not done a full literature review, so I do not claim novelty. I would treat this as a testbed for the failure modes, not a finished result.

## Related work

A first literature check (see `LITERATURE.md`) found prior work on each piece: RL assist-as-needed (AR3n, arXiv 2303.00085), delay-aware teleoperation with learned estimators (arXiv 2605.15480), and runtime shields over delayed links (arXiv 2302.09182). This project is a small testbed with measured trade-offs and negative results, not a new state-of-the-art method. The classical motor-learning literature behind the assistance idea has not yet been reviewed here.

## Where it goes next (planned, not built)

Stage 2 (link, estimator, basic shield) is built in `netlink.py`. Still to do: put the learned coach inside the lossy-link loop, a shield with a real safety bound, and check embedded feasibility such as fixed-point arithmetic and sampling-rate budget on a microcontroller-class timing model.

![Same arm, same shaky operator, 300 ms control delay, three levels of expert help](watch.gif)

*Same two-link arm, same shaky operator, 300 ms control delay. Left to right: no help (7.7 cm path error), light help (5.4 cm), heavy help (1.1 cm). Heavy help wins during practice, but the study measures unaided error one simulated week later.*

## Demo: what happens when the link drops

![Naive receiver against Kalman receiver with bounded shield, through a 0.6 s link blackout](demo_link.gif)

*Same operator, same lossy link (100 ms delay, 10% bursty loss, 50 ms jitter), one 0.6 s blackout (shaded). Left: hold the last packet, no shield. When packets resume the arm lurches at 4.2 rad/s. Right: Kalman receiver with the bounded shield, capped at 1.2 rad/s. In this single run the shielded arm's RMS error is slightly higher (3.2 against 3.0 cm), so the shield buys smoothness, not accuracy. The statistics over 200 runs per case are in `REPORT.md` (stage 4). Reproduce with `python3 demo_link.py`.*

## ROS 2 run in RViz

![ROS 2 run: hold with no shield against Kalman receiver with bounded shield](media/ros2_compare.gif)

*Two real ROS 2 Humble runs, same link settings (10% bursty loss, 50 ms jitter, a 0.6 s blackout every 4 s lap), recorded separately and placed side by side. The two panels are not time-aligned, so they show different points of the lap. This clip shows that the node graph runs; it is not a measurement. Lap error numbers come from the node logs.*

## Headline results

![Week-later unaided error by policy and delay](fig1_week_later_error.png)

![Transfer to learner models the coach was not trained on](fig2_transfer.png)

- "Always help" on M1 at 100 ms: practice error 0.82 cm, but unaided error a week later 8.08 cm, against 5.23 cm with no help. Low error during practice is not learning.
- The RL coach trained on M1 had 14.8% lower week-later error than assist-as-needed on M1 to M3, and 25% lower at 300 to 400 ms. It matched the oracle simple rule within seed noise, not beat it.
- On the held-out model M4 (learns from demonstrations) the coach was about 30% worse than the oracle. It still beat the once-tuned fading and assist-as-needed rules. Mixed training did not fix this.
![Network link results: receiver strategies and blackout stress test](fig3_network_link.png)

- Follow-up: giving the coach unaided probe trials did **not** close the gap on the held-out model (see `REPORT.md`). Training data, not missing information alone, seems to be the limit. Untested.
- Stage 2 (network link): a Kalman receiver on the packet stream kept error lowest under jitter and bursty loss, and was the most robust to a 600 ms blackout. A simple stop-shield helped naive extrapolation but hurt the Kalman receiver. See `fig3_network_link.png`.
- Stage 3: coaches trained on plain delay, tested unchanged on lossy-link tables, kept beating assist-as-needed (by 8% to 10% on the lossy links) and the held-out-model gap stayed. The receiver (Kalman against hold) changed error more than the choice of coach.
- Stage 4 (shield): a bounded shield (fading prediction plus a command slew limit) removed joint-speed lurches in every tested case, at a cost in tracking error. Without any shield the Kalman receiver lurched in two thirds of runs even with no blackout. See `REPORT.md`.
- Stage 5 (embedded): the Kalman receiver in 32-bit fixed-point matched the float filter's closed-loop error from 14 fractional bits up, took 15 multiplies and 2 divides per packet, and an estimated (not measured) 1 microsecond at 240 MHz. See `fig4_fixed_point.png`.
- Stage 6 (robustness): the coach tolerates a 16-fold change in a learner's learning rate (within 6% of the oracle), but breaks where help itself teaches (alpha above about 0.75), because the best rule there becomes "always help". See `fig5_robustness.png`.
- Simulation only. The learner constants are assumptions, 8 seeds (3 for leave-one-out), no significance tests. See `REPORT.md` for the full limitations.

## ROS 2 version

`ros2_ws/src/delay_arm` splits the link study into ROS 2 nodes (operator, link emulator, Kalman receiver with bounded shield, arm) plus a launch file and URDF. The ROS-free core was checked against the Python study (`selftest.py`: 1.26, 1.54 and 1.29 cm against 1.26, 1.50 and 1.28 cm). The nodes built and ran on ROS 2 Humble (lap RMS error about 1.1 to 1.9 cm at 10% bursty loss, 50 ms jitter, one run). No ROS 2 strategy comparison has been done yet. See `ros2_ws/README_ROS2.md`.

## Watch it

- `watch.py`: `python3 watch.py 300` renders the three-panel animation (`watch.mp4`, `watch.gif`). Set `SHOW = True` for a live window.
- `viewer.html`: open in a browser for sliders over delay, skill and help. No install needed.

## Files


| File | Role |
|---|---|
| `arm.py` | Two-link arm, forward and inverse kinematics, delayed and noisy shared control, error table |
| `learners.py` | Four simulated learner models (M1 to M4) |
| `coach.py` | Coaching session, baselines, neural-network policy, evolution-strategies training |
| `run.py` | Tunes baselines, trains RL coaches (M1-only and mixed), tests on M1 to M3; writes `results.csv` |
| `extra.py` | Tests all policies on held-out model M4; appends to `results.csv` |
| `loo.py` | Leave-one-model-out training; writes `loo_results.csv` |
| `watch.py` | Animates one learner at three help levels; writes `watch.mp4`, `watch.gif` |
| `viewer.html` | Interactive sliders for delay, skill and help |
| `probe.py` | Follow-up: coach that can see unaided probe trials; writes `probe_results.csv` |
| `netlink.py` | Stage 2: lossy, jittery link, four receiver strategies, safety shield; writes `netlink_results.csv`, `netlink_blackout.csv` |
| `linkcoach.py` | Stage 3: tests the stage-1 coaches on lossy-link error tables; writes `link_coach_results.csv` |
| `shield.py` | Stage 4: none vs stop vs bounded shield under blackouts; writes `shield_results.csv` |
| `ros2_ws/` | ROS 2 package: nodes, launch file, URDF, ROS-free core and self-test |
| `demo_link.py` | Side-by-side blackout demo; writes `demo_link.gif`, `demo_link.mp4` |
| `fixedpoint.py` | Stage 5: Kalman receiver in fixed-point integers vs float; word-length sweep; op counts; writes `fixedpoint_results.csv`, `fig4_fixed_point.png` |
| `robust.py`, `plot_robust.py` | Stage 6: robustness curves over a mechanism dial and learning-rate drift; writes `robust_results.csv`, `fig5_robustness.png` |
| `plots.py` | Draws `fig1_week_later_error.png`, `fig2_transfer.png`, `transfer_summary.csv` |

## Run

Requires Python 3 with NumPy, pandas and matplotlib. No GPU. Run from this folder, in this order:

```
python3 run.py      # about 9 minutes
python3 extra.py    # seconds
python3 loo.py      # about 15 minutes
python3 plots.py
```

`run.py` builds `table.npy` (the arm error table) if it is missing. Everything is seeded.
