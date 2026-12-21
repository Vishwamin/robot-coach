# Robot coach robustness study

Simulation study: can an RL coach that sets how much a robot arm helps a learner, trained on one mathematical learner model, be trusted on others, under control delay? See `REPORT.md` for results and limitations.

## Files

| File | Role |
|---|---|
| `arm.py` | Two-link arm, forward and inverse kinematics, delayed and noisy shared control, error table |
| `learners.py` | Four simulated learner models (M1 to M4) |
| `coach.py` | Coaching session, baselines, neural-network policy, evolution-strategies training |
| `run.py` | Tunes baselines, trains RL coaches (M1-only and mixed), tests on M1 to M3; writes `results.csv` |
| `extra.py` | Tests all policies on held-out model M4; appends to `results.csv` |
| `loo.py` | Leave-one-model-out training; writes `loo_results.csv` |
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
