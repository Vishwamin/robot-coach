"""Stage 2 (ECE core): the command travels over a lossy, jittery wireless-style link.

Sender: shared-control command c[t] (human + expert blend), one packet per 10 ms step.
Link:   delay = 100 ms base + exponential jitter, packets lost iid or in bursts
        (Gilbert-Elliott), packets may arrive out of order.
Receiver strategies (what the arm does with what arrives):
    hold      zero-order hold of the newest packet
    extrap    hold + straight-line extrapolation from the last two packets
    kalman    constant-velocity Kalman filter on the packet stream, predicted forward by packet age
    buffer    playout buffer: wait a fixed latency so packets are in order, hold if still missing
Safety shield (optional): if the newest packet is older than 300 ms the arm stops (command = own
position), and the command is limited to +-0.4 rad from the current joint angle.
Metric: RMS hand-path error (cm); peak deviation (cm); a run 'violates' if the peak exceeds 10 cm.
"""
import numpy as np
import arm
from arm import fk, QREF, PATH, NSTEP, DT, WN, ZETA, PLANT_LAG, LAG0

D0 = 10                    # 100 ms base one-way delay (steps)
A_MAX = 30                 # shield: stop if newest packet older than 300 ms
CLIP = 0.4                 # shield: max command distance from current angle (rad)
VIOL = 10.0                # cm, peak deviation counted as unsafe
BIG = 10 ** 6
KF_Q, KF_R, KF_GAIN = 1e-6, 1e-3, 1.0     # set by tune() on separate seeds


def make_net(m, loss, jit_ms, burst, rng, blackout=0):
    t = np.arange(NSTEP)[None, :]
    delay = D0 + np.round(rng.exponential(jit_ms / 10.0, (m, NSTEP))).astype(int) if jit_ms > 0 else np.full((m, NSTEP), D0)
    if burst:
        pbg = 0.2
        pgb = loss * pbg / (1 - loss) if loss > 0 else 0.0
        bad = np.zeros(m, bool); lost = np.zeros((m, NSTEP), bool)
        for k in range(NSTEP):
            bad = np.where(bad, rng.random(m) > pbg, rng.random(m) < pgb)
            lost[:, k] = bad
    else:
        lost = rng.random((m, NSTEP)) < loss
    arr = t + delay
    arr[lost] = BIG
    if blackout:
        st = rng.integers(60, NSTEP - blackout - 40, m)[:, None]
        arr[(t >= st) & (t < st + blackout)] = BIG      # nothing sent in this window arrives
    return arr


TAPER = 80                 # bounded shield: prediction fades out over 800 ms of silence
SLEW = 0.012               # bounded shield: max command change per 10 ms step (rad) = 1.2 rad/s (first tried 0.02, above the lurch threshold)
VREF = np.abs(np.diff(QREF, axis=0)).max() / DT   # peak joint speed of the nominal path (rad/s)
VLIM = 2 * VREF            # a run 'lurches' if any joint exceeds this speed


def rollout(strategy, shield, noise, arr, theta, lam, dnom, kf=None, ret_all=False):
    m = noise.shape[1]
    q_kf, r_kf, g_kf = kf if kf else (KF_Q, KF_R, KF_GAIN)
    theta = np.asarray(theta, float); lam = np.asarray(lam, float)
    shift = np.round(-(1 - theta) * LAG0 + theta * (dnom + PLANT_LAG)).astype(int)
    lam = lam[:, None] if lam.ndim else lam
    q = np.repeat(QREF[0][None, :], m, 0); v = np.zeros((m, 2))
    cmd = np.zeros((NSTEP, m, 2)); idx = np.arange(m)
    ls = np.full(m, -1); val = np.repeat(QREF[0][None, :], m, 0)
    pls = np.full(m, -1); pval = val.copy(); slope = np.zeros((m, 2))
    pos = val.copy(); vel = np.zeros((m, 2)); P00 = np.full((m, 2), 1.0); P01 = np.zeros((m, 2)); P11 = np.full((m, 2), 1.0)
    u_prev = val.copy()
    se = np.zeros(m); peak = np.zeros(m); safe_t = np.zeros(m); vpk = np.zeros(m); u_app = val.copy()
    seqs = np.arange(NSTEP)[None, :]
    for t in range(NSTEP):
        human = QREF[(t + shift) % NSTEP] + noise[t]
        expert = QREF[(t + dnom + PLANT_LAG) % NSTEP]
        cmd[t] = lam * expert + (1 - lam) * human
        # packets arriving now: newest sequence number among them
        s_new = np.where(arr == t, seqs, -1).max(axis=1)
        new = s_new > ls
        if new.any():
            z = cmd[np.clip(s_new, 0, NSTEP - 1), idx]
            first = new & (ls < 0)
            g = np.where(ls < 0, 0, s_new - ls).astype(float)[:, None]
            # linear extrapolation slope
            sl = np.clip((z - val) / np.maximum(g, 1), -0.02, 0.02)
            slope = np.where((new & ~first)[:, None], sl, slope)
            # Kalman: predict across the gap, then update with the packet
            pos_p = pos + vel * g
            P00p = P00 + 2 * g * P01 + g * g * P11 + q_kf * g ** 4 / 4
            P01p = P01 + g * P11 + q_kf * g ** 3 / 2
            P11p = P11 + q_kf * g * g
            S = P00p + r_kf; K0 = P00p / S; K1 = P01p / S; res = z - pos_p
            npos = pos_p + K0 * res; nvel = vel + K1 * res
            nP00 = (1 - K0) * P00p; nP01 = (1 - K0) * P01p; nP11 = P11p - K1 * P01p
            nm = new[:, None]
            fm = first[:, None]
            pos = np.where(fm, z, np.where(nm, npos, pos)); vel = np.where(fm, 0, np.where(nm, nvel, vel))
            P00 = np.where(nm, nP00, P00); P01 = np.where(nm, nP01, P01); P11 = np.where(nm, nP11, P11)
            val = np.where(nm, z, val); ls = np.where(new, s_new, ls)
        age = (t - ls).astype(float)[:, None]
        if strategy == "hold":
            u = val
        elif strategy == "extrap":
            tap = np.clip(1 - age / TAPER, 0, 1) if shield == "bounded" else 1.0
            u = val + np.clip(slope * age * tap, -0.5, 0.5)
        elif strategy == "kalman":
            tap = np.clip(1 - age / TAPER, 0, 1) if shield == "bounded" else 1.0
            u = pos + np.clip(g_kf * vel * age * tap, -0.5, 0.5)
        else:  # buffer: play packet (t - dnom) if it has arrived, else hold the last played value
            sq = t - dnom
            if sq >= 0:
                ok = arr[:, sq] <= t
                u = np.where(ok[:, None], cmd[sq], u_prev)
            else:
                u = u_prev
        u_prev = u
        if shield == "bounded":
            u = u_app + np.clip(u - u_app, -SLEW, SLEW)
        elif shield:
            unsafe = ((ls < 0) | (t - ls > A_MAX))[:, None]
            u = np.where(unsafe, q, q + np.clip(u - q, -CLIP, CLIP))
            safe_t += unsafe[:, 0]
        u_app = u
        acc = WN * WN * (u - q) - 2 * ZETA * WN * v
        v = v + acc * DT; q = q + v * DT
        vpk = np.maximum(vpk, np.abs(v).max(axis=1))
        d2 = np.sum((fk(q) - PATH[t]) ** 2, axis=-1)
        se += d2; peak = np.maximum(peak, np.sqrt(d2))
    if ret_all:
        return 100 * np.sqrt(se / NSTEP), 100 * peak, safe_t / NSTEP, vpk
    return 100 * np.sqrt(se / NSTEP), 100 * peak, safe_t / NSTEP


def run_cfg(strategy, shield, loss, jit, burst, seed, m=200, theta=0.6, lam=0.5, kf=None, blackout=0, ret_all=False):
    rng = np.random.default_rng(seed)
    noise = np.zeros((NSTEP, m, 2)); n = np.zeros((m, 2)); sd = arm.noise_sd(theta); a = 0.97
    for t in range(NSTEP):
        n = a * n + np.sqrt(1 - a * a) * sd * rng.standard_normal((m, 2)); noise[t] = n
    arr = make_net(m, loss, jit, burst, rng, blackout)
    dn = D0 + int(round(jit / 10.0))
    if strategy == "buffer":
        dn = D0 + int(round(2 * jit / 10.0))
    return rollout(strategy, shield, noise, arr, theta, lam, dn, kf, ret_all)


def tune():
    best = None
    for q in (1e-7, 1e-6, 1e-5):
        for r in (1e-4, 1e-3, 1e-2):
            for g in (0.6, 1.0):
                e = np.mean([run_cfg("kalman", False, 0.1, 50, False, 9000 + k, m=100, kf=(q, r, g))[0].mean() for k in range(2)])
                if best is None or e < best[0]:
                    best = (e, (q, r, g))
    return best


if __name__ == "__main__":
    import pandas as pd, time
    t0 = time.time()
    e, kf = tune(); KF_Q, KF_R, KF_GAIN = kf
    print("KF tuned on separate seeds:", kf, "err", round(e, 2), flush=True)
    rows = []
    for burst in (False, True):
        for loss in (0.0, 0.05, 0.1, 0.2, 0.3):
            for jit in (0, 50, 100):
                for sh in (False, True):
                    for st in ("hold", "extrap", "kalman", "buffer"):
                        err, pk, sf = run_cfg(st, sh, loss, jit, burst, 1234)
                        rows.append(dict(loss=loss, jitter_ms=jit, burst=burst, shield=sh, strategy=st,
                                         rms_cm=err.mean(), peak_cm=pk.mean(), viol=(pk > VIOL).mean(), safe_frac=sf.mean()))
        print("burst", burst, "done", round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv("netlink_results.csv", index=False)
    rows = []
    for bo in (0, 30, 60, 100):
        for sh in (False, True):
            for st in ("hold", "extrap", "kalman", "buffer"):
                err, pk, sf = run_cfg(st, sh, 0.05, 50, True, 777, blackout=bo)
                rows.append(dict(blackout_ms=bo * 10, shield=sh, strategy=st, rms_cm=err.mean(), peak_cm=pk.mean(),
                                 viol=(pk > VIOL).mean(), safe_frac=sf.mean()))
    pd.DataFrame(rows).to_csv("netlink_blackout.csv", index=False)
