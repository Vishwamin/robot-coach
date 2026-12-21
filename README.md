# Robot coach robustness study

Simulation study: can an RL coach that sets how much a robot arm helps a learner, trained on one mathematical learner model, be trusted on others, under control delay? See `REPORT.md` for results and limitations.

![Same arm, same shaky operator, 300 ms control delay, three levels of expert help](watch.gif)

*Same two-link arm, same shaky operator, 300 ms control delay. Left to right: no help (7.7 cm path error), light help (5.4 cm), heavy help (1.1 cm). Heavy help wins during practice, but the study measures unaided error one simulated week later.*

## Headline results

![Week-later unaided error by policy and delay](fig1_week_later_error.png)

![Transfer to learner models the coach was not trained on](fig2_transfer.png)

- "Always help" on M1 at 100 ms: practice error 0.82 cm, but unaided error a week later 8.08 cm, against 5.23 cm with no help. Low error during practice is not learning.
- The RL coach trained on M1 had 14.8% lower week-later error than assist-as-needed on M1 to M3, and 25% lower at 300 to 400 ms. It matched the oracle simple rule within seed noise, not beat it.
- On the held-out model M4 (learns from demonstrations) the coach was about 30% worse than the oracle. It still beat the once-tuned fading and assist-as-needed rules. Mixed training did not fix this.
- Simulation only. The learner constants are assumptions, 8 seeds (3 for leave-one-out), no significance tests. See `REPORT.md` for the full limitations.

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
