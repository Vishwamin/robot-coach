# Shared control over a lossy link: a simulation testbed

A simulation study of a robot arm that blends a human's command with an expert controller (`executed = lam * expert + (1 - lam) * human`), in two parts:

- **Part A, the coach.** A small learned controller decides how much the robot should help during practice. The score is the person's *unaided* error one simulated week later, because heavy help looks good in practice and can teach less. How far can a coach trained on a few learner models be trusted on others?
- **Part B, the link.** The command crosses a lossy, jittery wireless-style link. What should the receiver do with late, missing or out-of-order packets, what does a safety layer cost, and what does the estimator need on a small microcontroller?

Everything is simulation: the learner models are my assumptions, there are no human participants, and nothing ran on hardware. This is a testbed with measured trade-offs and negative results, not a new method (see Related work).

![Naive receiver against Kalman receiver with bounded shield, through a 0.6 s link blackout](demo_link.gif)

*Same operator, same lossy link (100 ms delay, 10% bursty loss, 50 ms jitter), one 0.6 s blackout (shaded). Left: hold the last packet, no shield; when packets resume the arm lurches at 4.2 rad/s. Right: Kalman receiver with a bounded shield, capped at 1.2 rad/s. In this one run the shielded arm's RMS error is slightly higher (3.2 against 3.0 cm): the shield buys smoothness, not accuracy. Statistics over 200 runs per case are in `REPORT.md`, stage 4. Reproduce with `python3 demo_link.py`.*

## Findings

| # | Finding | Evidence |
|---|---|---|
| 1 | Low error in practice is not learning. "Always help" gave 0.82 cm in practice but 8.08 cm unaided a week later, against 5.23 cm with no help (learner model M1, 100 ms). | `fig1_week_later_error.png` |
| 2 | The coach trained on M1 had 14.8% lower week-later error than a once-tuned assist-as-needed rule on M1 to M3 (averaged over delays; 5% lower at 100 ms and 26% lower at 300 ms, 95% intervals under 1 point over learners), and stayed within a few percent of an oracle rule re-tuned on the test cell. Coach training seeds vary more than the intervals show. | `REPORT.md`, `fig2_transfer.png` |
| 3 | On a held-out learner model where help itself teaches (M4) the coach was about 30% worse than the oracle. Mixed training did not fix it. Giving the coach unaided probe trials did not fix it either (probe-aware 4.91 cm, probe-blind 4.80 cm, oracle 3.46 cm). | `REPORT.md` follow-up |
| 4 | Robustness curve: the coach stayed within about 6% of the oracle across a 16-fold change in a learner's learning rate, but broke when the demonstration effect passed about 0.75 of M4's, where the best rule becomes "always help". | `fig5_robustness.png` |
| 5 | Receiver: a Kalman filter on the packet stream had the lowest error under jitter and bursty loss, and was the most robust to a 600 ms blackout (3% of runs went over 10 cm off the path, against 12% for hold and 46% for straight-line extrapolation). | `fig3_network_link.png` |
| 6 | Shield: a bounded shield removed joint-speed lurches in every tested case, but cost tracking (Kalman, 600 ms blackout: 1.90 to 3.09 cm). A plain stop-shield helped extrapolation and hurt the Kalman receiver. | `REPORT.md`, stages 2 and 4 |
| 7 | Embedded: the Kalman receiver in 32-bit fixed point matched the float filter's closed-loop error from 14 fractional bits up. One packet update takes 15 multiplies and 2 divides; at assumed cycle costs that is about 1 microsecond at 240 MHz (an estimate, not a measurement). | `fig4_fixed_point.png` |
| 8 | ROS 2: the link, receiver, shield and arm run as separate nodes on ROS 2 Humble. One run of hold with no shield and a blackout every lap gave a mean lap error of about 2.9 cm over 17 laps. The matching shielded run was recorded but not yet tabulated. | `ros2_ws/`, `media/ros2_compare.gif` |

![Unaided error one week later, by policy and delay](fig1_week_later_error.png)

![Robustness of the coach to learner mismatch](fig5_robustness.png)

![Receiver strategies and blackout stress test](fig3_network_link.png)

![ROS 2 run: hold with no shield against Kalman receiver with bounded shield](media/ros2_compare.gif)

*Two ROS 2 Humble runs, recorded separately and placed side by side; the panels are not time-aligned. The clip shows that the node graph runs. It is not a measurement.*

## Limitations

- Simulation only. Learner constants are assumptions, not human data; the arm is an analytical two-link model with a linear joint plant (not a physics engine).
- The held-out learner model M4 was added after I saw the first results.
- 8 coach seeds (3 for leave-one-out) and no formal significance tests. Several thresholds (10 cm, 1.55 rad/s, 300 ms) and one shield setting were my choices, and the slew limit was changed once after a first run (see `REPORT.md`).
- The link only reaches the coaching study through an error table; no coach acts inside a live packet loop.
- The embedded numbers come from a Python integer model with assumed cycle costs, not from a microcontroller.
- Not done: a human study, a physics engine, hardware, a ROS 2 table for both strategies, and a review of the classical motor-learning literature.

## Related work

A first check (`LITERATURE.md`) found prior work on each piece: RL assist-as-needed (AR3n, arXiv 2303.00085), delayed teleoperation with learned estimators and real hardware (arXiv 2605.15480), and shields over delayed links with a probabilistic guarantee (arXiv 2302.09182). Four searches cannot show that nothing similar exists, so I do not claim novelty.

## Repository

| File | Role |
|---|---|
| `arm.py`, `learners.py`, `coach.py` | Arm and shared control; four learner models (M1 to M4); coaching session, baselines, neural-network coach trained by evolution strategies |
| `run.py`, `extra.py`, `loo.py`, `plots.py` | Stage 1: train and test coaches, held-out M4, leave-one-model-out, figures 1 and 2 |
| `probe.py` | Probe-trial experiment (negative result) |
| `netlink.py`, `shield.py` | Lossy link, four receivers, shields; blackout stress tests |
| `linkcoach.py` | Stage-1 coaches tested on lossy-link error tables |
| `fixedpoint.py` | Fixed-point Kalman receiver, word-length sweep |
| `robust.py`, `plot_robust.py` | Robustness curves |
| `ros2_ws/` | ROS 2 package (nodes, launch, URDF, RViz config), ROS-free core and self-test; see `ros2_ws/README_ROS2.md` |
| `demo_link.py`, `watch.py`, `viewer.html` | Demos: blackout comparison, three-panel help animation, interactive sliders |
| `stats.py` | Paired bootstrap confidence intervals for the coach and link comparisons; writes `stats_coach.csv`, `stats_link.csv` |
| `REPORT.md`, `LITERATURE.md` | Full results with limitations; related work |

## Run

Python 3 with NumPy, pandas and matplotlib; no GPU. Stage 1, in order: `python3 run.py` (about 9 minutes), `python3 extra.py`, `python3 loo.py` (about 15 minutes), `python3 plots.py`. Later stages: `python3 netlink.py`, `shield.py`, `linkcoach.py`, `fixedpoint.py`, `robust.py` then `plot_robust.py` (each takes minutes). Everything is seeded.
