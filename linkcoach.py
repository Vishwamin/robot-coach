"""Stage 3: does a coach trained on plain delay still work when the link is lossy?

Builds skill x help error tables through the lossy-link simulation (Kalman or hold receiver),
then tests the EXISTING coaches (no retraining) and baselines on them, for all four learner models.
Conditions (index = table slot): 0 plain 100 ms delay (reference, from table.npy),
1 jitter 50 / loss 20% bursty, Kalman receiver; 2 same link, hold receiver; 3 jitter 100 / loss 30% bursty, Kalman.
"""
import numpy as np, pandas as pd
import arm, coach, netlink
from learners import Pop, MODELS

COND = {0: "plain 100 ms delay", 1: "jitter 50, loss 20% burst, Kalman", 2: "jitter 50, loss 20% burst, hold",
        3: "jitter 100, loss 30% burst, Kalman"}
SPEC = {1: ("kalman", 50, 0.2), 2: ("hold", 50, 0.2), 3: ("kalman", 100, 0.3)}


def link_table(strategy, jit, loss, reps=4, seed=5):
    g = np.linspace(0, 1, 21)
    TH, LA = np.meshgrid(g, g, indexing="ij")
    th = np.repeat(TH.ravel(), reps); la = np.repeat(LA.ravel(), reps); m = len(th)
    rng = np.random.default_rng(seed)
    noise = np.zeros((arm.NSTEP, m, 2)); n = np.zeros((m, 2)); sd = arm.noise_sd(th)[:, None]; a = 0.97
    for t in range(arm.NSTEP):
        n = a * n + np.sqrt(1 - a * a) * sd * rng.standard_normal((m, 2)); noise[t] = n
    arr = netlink.make_net(m, loss, jit, True, rng)
    dn = netlink.D0 + int(round(jit / 10.0))
    err = netlink.rollout(strategy, False, noise, arr, th, la, dn)[0]
    return err.reshape(-1, reps).mean(1).reshape(21, 21)


if __name__ == "__main__":
    e, kf = netlink.tune(); netlink.KF_Q, netlink.KF_R, netlink.KF_GAIN = kf
    base = np.load("table.npy")
    tabs = [base[1]] + [link_table(*SPEC[k]) for k in (1, 2, 3)]
    np.save("link_tables.npy", np.stack(tabs))
    coach.set_table(np.stack(tabs))
    W = np.load("coach_weights.npy", allow_pickle=True).item()
    N = 600
    ev = lambda pol, c, m: coach.rollout(pol, [Pop(m, N, np.random.default_rng(123 + m))], c, np.random.default_rng(123))["week"].mean()
    grids = [(coach.p_const, np.linspace(0.05, 0.9, 12)), (coach.p_fade, np.linspace(0.1, 1.0, 10)), (coach.p_aan, np.linspace(0.02, 0.6, 14))]
    rows = []
    for c in COND:
        for m in range(4):
            for n, p in {"No help": coach.p_none, "Always help (0.9)": coach.p_const(0.9), "Fading (0.35->0)": coach.p_fade(0.35),
                         "Assist-as-needed (k=0.12)": coach.p_aan(0.12)}.items():
                rows.append(dict(cond=COND[c], model=MODELS[m], policy=n, seed=-1, week=ev(p, c, m)))
            rows.append(dict(cond=COND[c], model=MODELS[m], policy="Oracle (re-tuned)", seed=-1,
                             week=min(ev(mk(x), c, m) for mk, gr in grids for x in gr)))
            for n, ws in W.items():
                for s, w in enumerate(ws):
                    rows.append(dict(cond=COND[c], model=MODELS[m], policy=n, seed=s, week=ev(coach.p_nn(w), c, m)))
        print(COND[c], "done", flush=True)
    pd.DataFrame(rows).to_csv("link_coach_results.csv", index=False)
