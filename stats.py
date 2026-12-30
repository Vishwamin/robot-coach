"""Confidence intervals for the key comparisons (paired bootstrap, 95%, 4000 resamples).
Part 1: coach vs baselines on FRESH learner populations (new seeds, never used before), paired by learner.
Part 2: link receivers and shields on FRESH link/noise seeds, paired by run."""
import numpy as np, pandas as pd
import coach, netlink as nl
from learners import Pop, MODELS

rng_b = np.random.default_rng(2026)
B = 4000


def boot(x, y=None):
    """Mean of x (or of x vs y as % change of means), with a paired bootstrap CI."""
    n = len(x); idx = rng_b.integers(0, n, (B, n))
    if y is None:
        m = x[idx].mean(1)
        return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
    r = (x[idx].mean(1) / y[idx].mean(1) - 1) * 100
    return (x.mean() / y.mean() - 1) * 100, np.percentile(r, 2.5), np.percentile(r, 97.5)


# ---------------- Part 1: coach ----------------
coach.set_table(np.load("table.npy"))
W = np.load("coach_weights.npy", allow_pickle=True).item()
N = 800
grids = [(coach.p_const, np.linspace(0.05, 0.9, 12)), (coach.p_fade, np.linspace(0.1, 1.0, 10)), (coach.p_aan, np.linspace(0.02, 0.6, 14))]
rows = []
for d in (1, 3):                       # 100 ms and 300 ms
    per = {}
    for m in range(4):
        ev = lambda pol: coach.rollout(pol, [Pop(m, N, np.random.default_rng(900 + m))], d, np.random.default_rng(55))["week"]
        res = {"AAN": ev(coach.p_aan(0.12)), "Fading": ev(coach.p_fade(0.35))}
        cand = [ev(mk(g)) for mk, gr in grids for g in gr]
        res["Oracle"] = min(cand, key=lambda a: a.mean())
        for name, ws in W.items():
            ens = np.mean([ev(coach.p_nn(w)) for w in ws], axis=0)     # ensemble mean over 8 coach seeds, per learner
            res[name] = ens
            res[name + " seeds"] = [ev(coach.p_nn(w)).mean() for w in ws]
        per[m] = res
    for label, ms in (("M1-M3 pooled", [0, 1, 2]), ("M4 held out", [3])):
        cat = lambda k: np.concatenate([per[m][k] for m in ms])
        for cn in ("RL coach (trained on M1)", "RL coach (trained on mix)"):
            c = cat(cn)
            for bn in ("AAN", "Fading", "Oracle"):
                est, lo, hi = boot(c, cat(bn))
                rows.append(dict(delay_ms=[0, 100, 200, 300, 400][d], learners=label, coach=cn.split("(")[1][:-1], versus=bn,
                                 pct_diff=est, ci_lo=lo, ci_hi=hi))
        seeds = np.mean([per[m]["RL coach (trained on M1)" + " seeds"] for m in ms], axis=0)
        print(f"{[0,100,200,300,400][d]} ms {label}: M1-coach per-seed means (cm) min {seeds.min():.2f} max {seeds.max():.2f}")
S1 = pd.DataFrame(rows); S1.to_csv("stats_coach.csv", index=False)
pd.set_option("display.width", 200)
print(S1[S1.coach == "trained on M1"].round(1).to_string(index=False))

# ---------------- Part 2: link ----------------
nl.KF_Q, nl.KF_R, nl.KF_GAIN = 1e-5, 1e-3, 0.6
M = 1000
def run(st, sh, loss, jit, burst, bo, seed=31415):
    return nl.run_cfg(st, sh, loss, jit, burst, seed, m=M, blackout=bo, ret_all=True)
rows = []
def pair(label, a, b, metric, kind):
    x, y = a[metric], b[metric]
    if kind == "rate":
        x, y = (x > thr[metric]).astype(float), (y > thr[metric]).astype(float)
        n = len(x); idx = rng_b.integers(0, n, (B, n)); r = (x[idx].mean(1) - y[idx].mean(1)) * 100
        est = (x.mean() - y.mean()) * 100
    else:
        n = len(x); idx = rng_b.integers(0, n, (B, n)); r = (x - y)[idx].mean(1); est = (x - y).mean()
    rows.append(dict(comparison=label, metric=metric, kind=kind, a_mean=x.mean(), b_mean=y.mean(), diff=est, ci_lo=np.percentile(r, 2.5), ci_hi=np.percentile(r, 97.5)))
thr = {"peak_cm": nl.VIOL, "vpk": nl.VLIM}
def pack(t): return {"rms": t[0], "peak_cm": t[1], "vpk": t[3]}
scen = {"bursty loss 20%, jitter 50": (0.2, 50, True, 0), "blackout 600 ms, loss 5%": (0.05, 50, True, 60)}
for sname, (loss, jit, burst, bo) in scen.items():
    K = pack(run("kalman", False, loss, jit, burst, bo)); H = pack(run("hold", False, loss, jit, burst, bo)); E = pack(run("extrap", False, loss, jit, burst, bo))
    pair(f"[{sname}] Kalman minus hold", K, H, "rms", "mean")
    pair(f"[{sname}] Kalman minus extrapolation", K, E, "rms", "mean")
    pair(f"[{sname}] Kalman minus hold", K, H, "peak_cm", "rate")
    pair(f"[{sname}] Kalman minus extrapolation", K, E, "peak_cm", "rate")
    KB = pack(run("kalman", "bounded", loss, jit, burst, bo))
    pair(f"[{sname}] Kalman bounded shield minus no shield", KB, K, "rms", "mean")
    pair(f"[{sname}] Kalman bounded shield minus no shield", KB, K, "vpk", "rate")
S2 = pd.DataFrame(rows); S2.to_csv("stats_link.csv", index=False)
print(S2.round(2).to_string(index=False))
