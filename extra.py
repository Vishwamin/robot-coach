"""Held-out test: model M4 (never used in training). Run after run.py."""
import numpy as np, pandas as pd
import arm, coach
from learners import Pop, MODELS
tab = np.load("table.npy"); coach.set_table(tab)
W = np.load("coach_weights.npy", allow_pickle=True).item()
N = 600
ev = lambda pol, d, seed=123: coach.rollout(pol, [Pop(3, N, np.random.default_rng(seed + 3))], d, np.random.default_rng(seed))
base = {"No help": coach.p_none, "Always help (0.9)": coach.p_const(0.9), "Constant (0.15)": coach.p_const(0.15),
        "Fading (0.35->0)": coach.p_fade(0.35), "Error-based assist-as-needed (k=0.12)": coach.p_aan(0.12)}
grids = [(coach.p_const, np.linspace(0.05, 0.9, 12)), (coach.p_fade, np.linspace(0.1, 1.0, 10)), (coach.p_aan, np.linspace(0.02, 0.6, 14))]
rows = []
for d in range(5):
    for n, p in base.items():
        r = ev(p, d); rows.append(dict(model=MODELS[3], delay_ms=int(arm.DELAYS_MS[d]), policy=n, seed=-1, week=r["week"].mean(), imm=r["imm"].mean(), train=r["train"].mean(), lam=r["lam"].mean()))
    best = min((ev(mk(g), d) for mk, gr in grids for g in gr), key=lambda r: r["week"].mean())
    rows.append(dict(model=MODELS[3], delay_ms=int(arm.DELAYS_MS[d]), policy="Best simple rule, re-tuned (oracle)", seed=-1, week=best["week"].mean(), imm=best["imm"].mean(), train=best["train"].mean(), lam=best["lam"].mean()))
    for n, ws in W.items():
        for s, w in enumerate(ws):
            r = ev(coach.p_nn(w), d); rows.append(dict(model=MODELS[3], delay_ms=int(arm.DELAYS_MS[d]), policy=n, seed=s, week=r["week"].mean(), imm=r["imm"].mean(), train=r["train"].mean(), lam=r["lam"].mean()))
old = pd.read_csv("results.csv")
pd.concat([old, pd.DataFrame(rows)]).to_csv("results.csv", index=False)
print("M4 added")
