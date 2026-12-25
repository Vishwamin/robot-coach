"""Stage 6: robustness curves for the stage-1 coaches (no retraining).

A. MECHANISM dial alpha: learner = M2 at alpha 0, the held-out M4 at alpha 1 (watching the robot teaches),
   and beyond 1 an even stronger demonstration effect.
      th += eta * ((1 - 0.5*alpha) * s + 0.8*alpha*lam) * (1 - th),  weekly decay 0.85 + 0.03*alpha
B. PARAMETER drift kappa: M2 with the learning rate multiplied by kappa (0.25x to 4x), same mechanism.
Coaches were trained on M1, M2, M3 only, at 100 ms. Everything is tested at 100 and 300 ms."""
import numpy as np, pandas as pd
import coach
from learners import Pop

coach.set_table(np.load("table.npy"))
W = np.load("coach_weights.npy", allow_pickle=True).item()
N = 600


class PopX(Pop):
    def __init__(self, n, rng, alpha=None, kappa=1.0):
        super().__init__(1 if alpha is None else 3, n, rng)
        self.alpha, self.eta = alpha, self.eta * (1.0 if kappa is None else kappa)

    def step(self, lam, u):
        if self.alpha is None:
            return super().step(lam, u)
        q = np.exp(-(np.log(np.maximum(u, 1e-3)) / 0.5) ** 2)
        s = (1 - lam) * q
        a = self.alpha
        self.th += self.eta * ((1 - 0.5 * a) * s + 0.8 * a * lam) * (1 - self.th)

    def week(self):
        self.th *= 0.85 if self.alpha is None else 0.85 + 0.03 * self.alpha


def ev(pol, d, alpha, kappa):
    return coach.rollout(pol, [PopX(N, np.random.default_rng(300), alpha, kappa)], d, np.random.default_rng(123))["week"].mean()


grids = [(coach.p_const, np.linspace(0.05, 0.9, 12)), (coach.p_fade, np.linspace(0.1, 1.0, 10)), (coach.p_aan, np.linspace(0.02, 0.6, 14))]
base = {"No help": coach.p_none, "Always help (0.9)": coach.p_const(0.9), "Fading (once tuned)": coach.p_fade(0.35), "Assist-as-needed (once tuned)": coach.p_aan(0.12)}
cells = [("alpha", a, None) for a in (0, 0.25, 0.5, 0.75, 1.0, 1.5)] + [("kappa", None, k) for k in (0.25, 0.5, 1.0, 2.0, 4.0)]
rows = []
for d in (1, 3):
    for kind, a, k in cells:
        x = a if kind == "alpha" else k
        for n, p in base.items():
            rows.append(dict(kind=kind, x=x, delay_ms=[0, 100, 200, 300, 400][d], policy=n, seed=-1, week=ev(p, d, a, k)))
        rows.append(dict(kind=kind, x=x, delay_ms=[0, 100, 200, 300, 400][d], policy="Oracle (re-tuned per cell)", seed=-1,
                         week=min(ev(mk(g), d, a, k) for mk, gr in grids for g in gr)))
        for n, ws in W.items():
            for s, w in enumerate(ws):
                rows.append(dict(kind=kind, x=x, delay_ms=[0, 100, 200, 300, 400][d], policy=n, seed=s, week=ev(coach.p_nn(w), d, a, k)))
    print("delay", d, "done", flush=True)
pd.DataFrame(rows).to_csv("robust_results.csv", index=False)
