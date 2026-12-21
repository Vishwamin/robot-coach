"""Part 1: a two-link robot arm that traces a circle while the human's command
is delayed, noisy and blended with an expert controller.

Everything here is plain NumPy, so it runs on any laptop.

Key idea (shared control):
    executed command = lam * expert + (1 - lam) * human
    lam = 0 -> the human steers alone, lam = 1 -> the expert robot does everything.
"""
import numpy as np

L1, L2 = 0.30, 0.25            # link lengths in metres
DT = 0.01                      # 10 ms time step
NSTEP = 400                    # 4 second trial = one lap of the circle
WN, ZETA = 2 * np.pi * 4.0, 0.9  # joint plant: 4 Hz, well damped
PLANT_LAG = int(round(2 * ZETA / WN / DT))  # ~7 steps of natural lag the expert can lead
LAG0 = 30                      # a total novice reacts 0.3 s late
DELAYS_MS = np.array([0, 100, 200, 300, 400])
DELAY_STEPS = (DELAYS_MS / (DT * 1000)).astype(int)


def fk(q):
    """Forward kinematics: joint angles -> hand (x, y). Exactly Lesson 1."""
    x = L1 * np.cos(q[..., 0]) + L2 * np.cos(q[..., 0] + q[..., 1])
    y = L1 * np.sin(q[..., 0]) + L2 * np.sin(q[..., 0] + q[..., 1])
    return np.stack([x, y], axis=-1)


def ik(p):
    """Inverse kinematics (elbow-down): hand (x, y) -> joint angles."""
    x, y = p[..., 0], p[..., 1]
    c2 = (x * x + y * y - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    q2 = np.arccos(np.clip(c2, -1, 1))
    q1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    return np.stack([q1, q2], axis=-1)


# the target path: a circle the hand must follow, one lap per trial
_t = np.arange(NSTEP) * DT
PATH = np.stack([0.28 + 0.10 * np.cos(2 * np.pi * _t / (NSTEP * DT)),
                 0.12 + 0.10 * np.sin(2 * np.pi * _t / (NSTEP * DT))], axis=-1)
QREF = ik(PATH)                # (NSTEP, 2) joint angles that trace the circle


def noise_sd(theta):
    """Novices are shakier: command noise (rad) shrinks with skill."""
    return 0.12 * (1 - theta) + 0.01


def simulate(theta, lam, d_steps, rng):
    """Run one trial for a batch of (skill, assistance) pairs.
    Returns RMS hand tracking error in centimetres for each pair."""
    theta = np.asarray(theta, float)
    lam = np.asarray(lam, float)
    m = theta.shape[0]
    idx = np.arange(m)
    # human command: reference shifted by skill (late if novice, leading if skilled) + AR(1) tremor
    shift = -(1 - theta) * LAG0 + theta * (d_steps + PLANT_LAG)
    shift = np.round(shift).astype(int)
    sd = noise_sd(theta)[:, None]
    noise = np.zeros((m, 2))
    q = np.repeat(QREF[0][None, :], m, axis=0)
    v = np.zeros((m, 2))
    cmd = np.empty((NSTEP, m, 2))
    err = np.zeros(m)
    a = 0.97
    for t in range(NSTEP):
        noise = a * noise + np.sqrt(1 - a * a) * sd * rng.standard_normal((m, 2))
        human = QREF[(t + shift) % NSTEP] + noise
        expert = QREF[(t + d_steps + PLANT_LAG) % NSTEP]
        cmd[t] = lam[:, None] * expert + (1 - lam[:, None]) * human
        u = cmd[t - d_steps] if t >= d_steps else QREF[0][None, :]
        acc = WN * WN * (u - q) - 2 * ZETA * WN * v
        v = v + acc * DT
        q = q + v * DT
        err += np.sum((fk(q) - PATH[t]) ** 2, axis=-1)
    return 100 * np.sqrt(err / NSTEP)


def build_table(reps=6, seed=0):
    """Pre-compute error for a grid of (skill, assistance, delay).
    Training then only needs a quick table lookup instead of a physics run."""
    rng = np.random.default_rng(seed)
    th_grid = np.linspace(0, 1, 21)
    lam_grid = np.linspace(0, 1, 21)
    table = np.zeros((len(DELAY_STEPS), 21, 21))
    for k, ds in enumerate(DELAY_STEPS):
        TH, LA = np.meshgrid(th_grid, lam_grid, indexing="ij")
        th = np.repeat(TH.ravel(), reps)
        la = np.repeat(LA.ravel(), reps)
        e = simulate(th, la, ds, rng).reshape(-1, reps).mean(axis=1)
        table[k] = e.reshape(21, 21)
    return th_grid, lam_grid, table


def lookup(table_d, theta, lam):
    """Fast bilinear interpolation into one delay's (21x21) error table."""
    x = np.clip(theta, 0, 1) * 20
    y = np.clip(lam, 0, 1) * 20
    i = np.minimum(x.astype(int), 19)
    j = np.minimum(y.astype(int), 19)
    fx, fy = x - i, y - j
    return ((1 - fx) * (1 - fy) * table_d[i, j] + fx * (1 - fy) * table_d[i + 1, j]
            + (1 - fx) * fy * table_d[i, j + 1] + fx * fy * table_d[i + 1, j + 1])
