"""ROS-free core of the delay-arm study (numpy only). The ROS 2 nodes are thin wrappers around this.
Time is in 10 ms steps (floats) so it matches the Python study."""
import numpy as np, heapq

L1, L2, DT = 0.30, 0.25, 0.01
NSTEP = 400
WN, ZETA = 2 * np.pi * 4.0, 0.9
PLANT_LAG = int(round(2 * ZETA / WN / DT))
LAG0 = 30


def fk(q):
    return np.array([L1 * np.cos(q[0]) + L2 * np.cos(q[0] + q[1]), L1 * np.sin(q[0]) + L2 * np.sin(q[0] + q[1])])


def ik(p):
    x, y = p
    c2 = np.clip((x * x + y * y - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1)
    q2 = np.arccos(c2)
    return np.array([np.arctan2(y, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2)), q2])


_a = 2 * np.pi * np.arange(NSTEP) / NSTEP
PATH = np.stack([0.28 + 0.10 * np.cos(_a), 0.12 + 0.10 * np.sin(_a)], axis=1)
QREF = np.array([ik(p) for p in PATH])


class Operator:
    """Shared-control command: lam * expert + (1 - lam) * (human with tremor)."""
    def __init__(self, skill, lam, dnom_steps, rng):
        self.rng, self.lam, self.dnom = rng, lam, int(dnom_steps)
        self.shift = int(round(-(1 - skill) * LAG0 + skill * (self.dnom + PLANT_LAG)))
        self.sd = 0.12 * (1 - skill) + 0.01
        self.n = np.zeros(2)

    def cmd(self, tick):
        a = 0.97
        self.n = a * self.n + np.sqrt(1 - a * a) * self.sd * self.rng.standard_normal(2)
        human = QREF[(tick + self.shift) % NSTEP] + self.n
        expert = QREF[(tick + self.dnom + PLANT_LAG) % NSTEP]
        return self.lam * expert + (1 - self.lam) * human


class LinkEmulator:
    """Per-packet delay (seconds) or None if lost. Loss is independent or bursty (Gilbert-Elliott, mean burst 5)."""
    def __init__(self, base_ms, jitter_ms, loss, burst, rng):
        self.base, self.jit, self.loss, self.burst, self.rng = base_ms / 1000.0, jitter_ms / 1000.0, loss, burst, rng
        self.bad = False
        self.pbg = 0.2
        self.pgb = loss * self.pbg / (1 - loss) if loss > 0 else 0.0

    def packet(self):
        if self.burst:
            self.bad = (self.rng.random() > self.pbg) if self.bad else (self.rng.random() < self.pgb)
            lost = self.bad
        else:
            lost = self.rng.random() < self.loss
        if lost:
            return None
        return self.base + (self.rng.exponential(self.jit) if self.jit > 0 else 0.0)


class Receiver:
    """Constant-velocity Kalman filter on the packet stream, predicted forward by packet age.
    shield='bounded': prediction fades out over TAPER steps and the command slews at most SLEW rad/step."""
    TAPER, SLEW = 80.0, 0.012

    def __init__(self, q0, strategy="kalman", shield="bounded", kf=(1e-5, 1e-3, 0.6)):
        self.strategy, self.shield = strategy, shield
        self.qk, self.rk, self.gk = kf
        self.ls = None
        self.val = q0.copy(); self.pos = q0.copy(); self.vel = np.zeros(2)
        self.P = np.array([1.0, 0.0, 1.0])        # P00, P01, P11 (shared by both joints)
        self.u_app = q0.copy()
        self.pending = []

    def on_packet(self, sent_steps, z):
        self.pending.append((sent_steps, np.asarray(z, float)))

    def _update(self, seq, z):
        if self.ls is None:
            self.pos, self.vel = z.copy(), np.zeros(2)
        else:
            g = seq - self.ls
            P00, P01, P11 = self.P
            q = self.qk
            pos_p = self.pos + self.vel * g
            P00p = P00 + 2 * g * P01 + g * g * P11 + q * g ** 4 / 4
            P01p = P01 + g * P11 + q * g ** 3 / 2
            P11p = P11 + q * g * g
            S = P00p + self.rk
            K0, K1 = P00p / S, P01p / S
            res = z - pos_p
            self.pos = pos_p + K0 * res
            self.vel = self.vel + K1 * res
            self.P = np.array([(1 - K0) * P00p, (1 - K0) * P01p, P11p - K1 * P01p])
        self.val, self.ls = z.copy(), seq

    def step(self, now_steps):
        if self.pending:
            seq, z = max(self.pending, key=lambda p: p[0])
            self.pending = []
            if self.ls is None or seq > self.ls:
                self._update(seq, z)
        if self.ls is None:
            u = self.u_app
        else:
            age = now_steps - self.ls
            tap = np.clip(1 - age / self.TAPER, 0, 1) if self.shield == "bounded" else 1.0
            if self.strategy == "hold":
                u = self.val
            else:
                u = self.pos + np.clip(self.gk * self.vel * age * tap, -0.5, 0.5)
        if self.shield == "bounded":
            u = self.u_app + np.clip(u - self.u_app, -self.SLEW, self.SLEW)
        self.u_app = np.asarray(u, float)
        return self.u_app


class Plant:
    def __init__(self, q0):
        self.q, self.v = q0.copy(), np.zeros(2)

    def step(self, u):
        acc = WN * WN * (u - self.q) - 2 * ZETA * WN * self.v
        self.v = self.v + acc * DT
        self.q = self.q + self.v * DT
        return self.q
