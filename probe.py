"""Probe experiment: does an unaided 'probe' trial let the coach tell learners apart?

Every PROBE_EVERY-th trial the robot gives NO help (lam = 0). That trial's error is
a (noisy) direct reading of the person's own skill. Two coaches are trained on
M1+M2+M3 only and tested on all four models, M4 included:
    'probe-aware'    sees the last probe error and the trials since it
    'probe-blind'    pays for the same probe trials but cannot see them (control)
Comparing the two separates information from the cost of giving up help.
"""
import sys, numpy as np, pandas as pd
import arm, coach
from learners import Pop, MODELS

PROBE_EVERY = 10
NFP, HID = 7, 6
NPARP = NFP * HID + HID + HID + 1
T, EREF = coach.T, coach.EREF


def rollout_probe(policy, pops, d_idx, rng, aware, obs_noise=0.1):
    tab = coach.TABLE[d_idx]
    out = {"train": [], "week": [], "lam": []}
    for pop in pops:
        n = pop.n
        e_prev = np.full(n, EREF); ema = np.full(n, EREF); lam_prev = np.zeros(n)
        probe_e = np.full(n, EREF); since = 0
        tr = np.zeros(n); lm = np.zeros(n)
        for t in range(T):
            probe = (t % PROBE_EVERY == PROBE_EVERY - 1)
            pe = probe_e / EREF if aware else np.zeros(n)
            sn = since / PROBE_EVERY if aware else 0.0
            feats = np.stack([e_prev / EREF, ema / EREF, np.full(n, t / T), lam_prev,
                              (e_prev - ema) / EREF, pe, np.full(n, sn)], axis=1)
            lam = np.zeros(n) if probe else np.clip(policy(feats, t), 0, 1)
            err = arm.lookup(tab, pop.theta_now(), lam)
            pop.step(lam, err / EREF)
            e_obs = err * np.exp(obs_noise * rng.standard_normal(n))
            ema = 0.7 * ema + 0.3 * e_obs
            e_prev, lam_prev = e_obs, lam
            if probe:
                probe_e, since = e_obs, 0
            else:
                since += 1
            tr += err; lm += lam
        out["train"].append(tr / T); out["lam"].append(lm / T)
        pop.week()
        out["week"].append(arm.lookup(tab, pop.theta_now(), np.zeros(n)))
    return {k: np.concatenate(v) for k, v in out.items()}


def p_nn7(w):
    W1 = w[:NFP * HID].reshape(NFP, HID); b1 = w[NFP * HID:NFP * HID + HID]
    W2 = w[NFP * HID + HID:NFP * HID + 2 * HID]; b2 = w[-1]
    return lambda f, t: 1 / (1 + np.exp(-(np.tanh(f @ W1 + b1) @ W2 + b2)))


def train(aware, d_idx, seed, gens=70, pairs=16, sigma=0.3, lr=0.15, n_per=48):
    rng = np.random.default_rng(seed)
    mu = 0.3 * rng.standard_normal(NPARP); mu[-1] = 0.0
    best = (-1e9, mu.copy())
    for g in range(gens):
        gseed = int(rng.integers(1 << 31))
        eps = rng.standard_normal((pairs, NPARP))
        cand = np.concatenate([mu + sigma * eps, mu - sigma * eps])
        fit = np.zeros(len(cand))
        for i, w in enumerate(cand):
            r2 = np.random.default_rng(gseed)
            pops = [Pop(m, n_per, r2) for m in (0, 1, 2)]
            fit[i] = -rollout_probe(p_nn7(w), pops, d_idx, r2, aware)["week"].mean()
        ranks = fit.argsort().argsort() / (len(fit) - 1) - 0.5
        grad = ((ranks[:pairs] - ranks[pairs:])[:, None] * eps).sum(0) / (pairs * sigma)
        mu = mu + lr * sigma * grad * 2
        r2 = np.random.default_rng(gseed + 1)
        f = -rollout_probe(p_nn7(mu), [Pop(m, n_per, r2) for m in (0, 1, 2)], d_idx, r2, aware)["week"].mean()
        if f > best[0]: best = (f, mu.copy())
    return best[1]


if __name__ == "__main__":
    coach.set_table(np.load("table.npy"))
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    W = {}
    for aware, name in [(True, "probe-aware"), (False, "probe-blind")]:
        W[name] = [train(aware, 1, s) for s in range(seeds)]   # trained at 100 ms, as before
        print("trained", name, flush=True)
    np.save("probe_weights.npy", W, allow_pickle=True)
    rows, N = [], 600
    for m in range(4):
        for d in range(5):
            for name, ws in W.items():
                for s, w in enumerate(ws):
                    r = rollout_probe(p_nn7(w), [Pop(m, N, np.random.default_rng(123 + m))], d,
                                      np.random.default_rng(123), name == "probe-aware")
                    rows.append(dict(model=MODELS[m], delay_ms=int(arm.DELAYS_MS[d]), policy=name,
                                     seed=s, week=r["week"].mean(), train=r["train"].mean()))
    pd.DataFrame(rows).to_csv("probe_results.csv", index=False)
    print("done")
