"""Part 3: the coach (a policy), the baselines and the training loop.

A coaching session = 60 practice trials. Before every trial the coach picks the
robot's share of control (lam in 0..1) from what it can SEE:
    last trial's error, a running average of error, how far through the
    session we are, and the previous lam.  It cannot see the human's true skill.

Reward = how well the human steers WITHOUT help, one simulated week later.

The coach is trained with evolution strategies (ES), a black-box reinforcement
learning method: try many slightly different policies, keep what scores higher.
"""
import numpy as np
import arm
from learners import Pop

T = 60
NF = 5                      # number of observed features
HID = 6
EREF = 4.0                  # cm, reference scale for errors (about half a novice's error)


def rollout(policy, pops, d_idx, rng, obs_noise=0.1):
    """Run a coaching session for each population in `pops`.
    Returns arrays (concatenated over pops): training error, end-of-session
    unaided error, one-week-later unaided error, mean assistance."""
    tab = TABLE[d_idx]
    out = {"train": [], "imm": [], "week": [], "lam": []}
    for pop in pops:
        n = pop.n
        e_prev = np.full(n, EREF)
        ema = np.full(n, EREF)
        lam_prev = np.zeros(n)
        tr = np.zeros(n)
        lm = np.zeros(n)
        for t in range(T):
            feats = np.stack([e_prev / EREF, ema / EREF, np.full(n, t / T), lam_prev,
                              (e_prev - ema) / EREF], axis=1)
            lam = np.clip(policy(feats, t), 0, 1)
            err = arm.lookup(tab, pop.theta_now(), lam)
            # the human experiences the error as it is; the coach sees a noisy reading
            pop.step(lam, err / EREF)
            e_obs = err * np.exp(obs_noise * rng.standard_normal(n))
            ema = 0.7 * ema + 0.3 * e_obs
            e_prev, lam_prev = e_obs, lam
            tr += err
            lm += lam
        out["train"].append(tr / T)
        out["lam"].append(lm / T)
        out["imm"].append(arm.lookup(tab, pop.theta_now(), np.zeros(n)))
        pop.week()
        out["week"].append(arm.lookup(tab, pop.theta_now(), np.zeros(n)))
    return {k: np.concatenate(v) for k, v in out.items()}


# ---------------- baselines ----------------
def p_none(f, t):
    return np.zeros(len(f))


def p_const(c):
    return lambda f, t: np.full(len(f), c)


def p_fade(l0):
    return lambda f, t: np.full(len(f), l0 * (1 - t / T))


def p_aan(k):
    """Classic error-based assist-as-needed: help in proportion to current error."""
    return lambda f, t: np.clip(k * f[:, 0], 0, 1)


# ---------------- learned coach ----------------
NPAR = NF * HID + HID + HID + 1


def p_nn(w):
    W1 = w[:NF * HID].reshape(NF, HID)
    b1 = w[NF * HID:NF * HID + HID]
    W2 = w[NF * HID + HID:NF * HID + 2 * HID]
    b2 = w[-1]

    def pol(f, t):
        h = np.tanh(f @ W1 + b1)
        return 1 / (1 + np.exp(-(h @ W2 + b2)))
    return pol


def train_es(model_ids, d_idx, seed, gens=70, pairs=16, sigma=0.3, lr=0.15, n_per=48, log=None):
    """Evolution strategies. Fitness = -(mean one-week-later unaided error)."""
    rng = np.random.default_rng(seed)
    mu = 0.3 * rng.standard_normal(NPAR)
    mu[-1] = 0.0
    best = (-1e9, mu.copy())
    for g in range(gens):
        gseed = int(rng.integers(1 << 31))
        eps = rng.standard_normal((pairs, NPAR))
        cand = np.concatenate([mu + sigma * eps, mu - sigma * eps])
        fit = np.zeros(len(cand))
        for i, w in enumerate(cand):
            r2 = np.random.default_rng(gseed)       # same learners for every candidate
            pops = [Pop(m, n_per, r2) for m in model_ids]
            fit[i] = -rollout(p_nn(w), pops, d_idx, r2)["week"].mean()
        ranks = fit.argsort().argsort() / (len(fit) - 1) - 0.5
        grad = ((ranks[:pairs] - ranks[pairs:])[:, None] * eps).sum(0) / (pairs * sigma)
        mu = mu + lr * sigma * grad * 2
        r2 = np.random.default_rng(gseed + 1)
        f_mu = -rollout(p_nn(mu), [Pop(m, n_per, r2) for m in model_ids], d_idx, r2)["week"].mean()
        if f_mu > best[0]:
            best = (f_mu, mu.copy())
        if log and g % 10 == 0:
            log(f"  seed {seed} gen {g:3d} week-later error {-f_mu:.3f} cm")
    return best[1]


TABLE = np.load("table.npy") if __import__("os").path.exists("table.npy") else None


def set_table(t):
    global TABLE
    TABLE = t
