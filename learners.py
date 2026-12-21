"""Part 2: four different mathematical 'humans'.

All four learn from practice, but through different mechanisms. That is the
point of the study: a coach trained on one model may fail on another.

  M1  two-state     fast memory (forgets quickly) + slow memory (lasts)   [motor-learning literature]
  M2  one-state     a single skill that grows with practice and decays
  M3  reliance      like M2, but receiving help builds reliance, which cuts
                    practice effort and hurts unassisted performance later
                    (inspired by the persistence loss seen with AI help)
  M4  demonstrations  held out of ALL training: watching the robot perform also teaches

ASSUMPTION WARNING: every constant below is a modelling choice, not a measured
human value. The study asks how much the conclusions depend on these choices.
"""
import numpy as np

MODELS = ["M1 two-state", "M2 one-state", "M3 reliance", "M4 learns from demonstrations"]


def _logn(rng, mean, n, sd=0.35):
    return np.exp(rng.normal(np.log(mean), sd, n))


class Pop:
    def __init__(self, model, n, rng):
        self.model, self.n = model, n
        self.th = rng.uniform(0.0, 0.1, n)
        self.xf = np.zeros(n)
        self.xs = self.th.copy()
        self.r = np.zeros(n)
        if model == 0:
            self.af = rng.uniform(0.75, 0.9, n)
            self.bf = _logn(rng, 0.03, n)
            self.bs = _logn(rng, 0.015, n)
        else:
            self.eta = _logn(rng, 0.03, n)

    def theta_now(self):
        """Skill the human would show right now if the robot stopped helping."""
        if self.model == 0:
            return np.clip(self.xf + self.xs, 0, 1)
        if self.model == 2:
            return np.clip(self.th * (1 - 0.3 * self.r), 0, 1)
        return np.clip(self.th, 0, 1)

    def step(self, lam, u):
        """One practice trial. lam = robot help, u = experienced error / reference error.
        Learning needs BOTH effort (1 - lam) and a challenging experienced error
        (a zone-of-proximal-development bump: not too easy, not hopeless)."""
        q = np.exp(-(np.log(np.maximum(u, 1e-3)) / 0.5) ** 2)   # peaks at u = 1, near 0 when hopeless
        s = (1 - lam) * q
        if self.model == 0:
            self.xf = self.af * self.xf + self.bf * s
            self.xs = 0.995 * self.xs + self.bs * s
        elif self.model == 1:
            self.th += self.eta * s * (1 - self.th)
        elif self.model == 3:
            # held-out model with a DIFFERENT mechanism: watching the robot do it teaches too
            self.th += self.eta * (0.5 * s + 0.8 * lam) * (1 - self.th)
        else:
            self.r += 0.05 * (lam - self.r)
            self.th += self.eta * s * (1 - 0.7 * self.r) * (1 - self.th)

    def week(self):
        """Seven days without practice: forgetting (assumed constants)."""
        if self.model == 0:
            self.xf *= 0.2
            self.xs *= 0.9
        elif self.model == 1:
            self.th *= 0.85
        elif self.model == 3:
            self.th *= 0.88
        else:
            self.th *= 0.9
            self.r *= 0.7


def make_mixed(n, rng):
    """A test population drawn equally from all three models, as one list."""
    k = n // 3
    return [Pop(m, k, rng) for m in range(3)]
