"""Run the whole study:  python3 run.py   (about a minute on a laptop CPU)

1. build the arm error table
2. tune the simple baselines on the TRAINING condition (model M1, 100 ms delay)
3. train the RL coach with 8 seeds, two ways: on M1 only, and on a mix of M1+M2+M3
4. test everything on every learner model x every delay
5. save results.csv and figures
"""
import json
import numpy as np
import pandas as pd
import arm
import coach
from learners import Pop, MODELS

SEEDS = range(8)
TRAIN_D = 1                      # index of the 100 ms delay
N_TEST = 600
log = print

tab = np.load("table.npy") if __import__("os").path.exists("table.npy") else arm.build_table()[2]
coach.set_table(tab)


def evaluate(policy, m, d, seed=123):
    r = coach.rollout(policy, [Pop(m, N_TEST, np.random.default_rng(seed + m))], d, np.random.default_rng(seed))
    return r


# ---- 2. tune baselines on the training condition only ----
def tune(make, grid):
    scores = [evaluate(make(g), 0, TRAIN_D, seed=777)["week"].mean() for g in grid]
    return grid[int(np.argmin(scores))]


c_best = tune(coach.p_const, list(np.linspace(0.05, 0.9, 18)))
f_best = tune(coach.p_fade, list(np.linspace(0.1, 1.0, 19)))
a_best = tune(coach.p_aan, list(np.linspace(0.02, 0.6, 30)))
log(f"tuned on M1 @100ms: constant {c_best:.2f}, fading start {f_best:.2f}, assist-as-needed k {a_best:.2f}")

baselines = {
    "No help": coach.p_none,
    "Always help (0.9)": coach.p_const(0.9),
    f"Constant ({c_best:.2f})": coach.p_const(c_best),
    f"Fading ({f_best:.2f}->0)": coach.p_fade(f_best),
    f"Error-based assist-as-needed (k={a_best:.2f})": coach.p_aan(a_best),
}

# oracle grids: simple rules re-tuned for each test condition (uses test information)
oracle_grids = [("const", coach.p_const, np.linspace(0.05, 0.9, 12)),
                ("fade", coach.p_fade, np.linspace(0.1, 1.0, 10)),
                ("aan", coach.p_aan, np.linspace(0.02, 0.6, 14))]

# ---- 3. train coaches ----
coaches = {"RL coach (trained on M1)": [], "RL coach (trained on mix)": []}
for s in SEEDS:
    coaches["RL coach (trained on M1)"].append(
        coach.train_es([0], TRAIN_D, seed=s, gens=150, pairs=24, n_per=64, log=log if s == 0 else None))
    coaches["RL coach (trained on mix)"].append(
        coach.train_es([0, 1, 2], TRAIN_D, seed=100 + s, gens=150, pairs=24, n_per=40, log=log if s == 0 else None))

# ---- 4. test grid ----
rows = []
for m in range(3):
    for d in range(len(arm.DELAYS_MS)):
        for name, pol in baselines.items():
            r = evaluate(pol, m, d)
            rows.append(dict(model=MODELS[m], delay_ms=int(arm.DELAYS_MS[d]), policy=name, seed=-1,
                             week=r["week"].mean(), imm=r["imm"].mean(), train=r["train"].mean(), lam=r["lam"].mean()))
        best = None
        for _, make, grid in oracle_grids:
            for g in grid:
                r = evaluate(make(g), m, d)
                if best is None or r["week"].mean() < best["week"]:
                    best = dict(week=r["week"].mean(), imm=r["imm"].mean(), train=r["train"].mean(), lam=r["lam"].mean())
        rows.append(dict(model=MODELS[m], delay_ms=int(arm.DELAYS_MS[d]), policy="Best simple rule, re-tuned (oracle)",
                         seed=-1, **best))
        for name, ws in coaches.items():
            for s, w in enumerate(ws):
                r = evaluate(coach.p_nn(w), m, d)
                rows.append(dict(model=MODELS[m], delay_ms=int(arm.DELAYS_MS[d]), policy=name, seed=s,
                                 week=r["week"].mean(), imm=r["imm"].mean(), train=r["train"].mean(), lam=r["lam"].mean()))

df = pd.DataFrame(rows)
df.to_csv("results.csv", index=False)
np.save("coach_weights.npy", {k: np.array(v) for k, v in coaches.items()}, allow_pickle=True)
log("saved results.csv")
