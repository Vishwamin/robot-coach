"""Embedded check: the Kalman receiver in integer (fixed-point) arithmetic, as a microcontroller would run it.

All state is held in integers with F fractional bits (Q format). Products are 64-bit then shifted, as on a 32-bit MCU
using a multiply-high instruction. We sweep F and compare with the floating-point receiver on identical packet streams:
 - how far the output command differs (rad),
 - the closed-loop path error with each,
 - whether stored values fit in int32 and products in int64,
 - how many multiplies and divides one packet update needs.
Cycle estimates use ASSUMED per-operation costs; nothing here is measured on hardware."""
import sys, os, heapq, numpy as np
sys.path.insert(0, "ros2_ws/src/delay_arm")
from delay_arm import core as C
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

QK, RK, GK = 1e-5, 1e-3, 0.6


class FixedKF:
    def __init__(self, F, q0):
        self.F, self.S = F, 1 << F
        self.qq, self.rq, self.gq = [int(round(x * self.S)) for x in (QK, RK, GK)]
        self.q0 = [int(round(x * self.S)) for x in q0]
        self.ls = None
        self.pos = list(self.q0); self.vel = [0, 0]
        self.P = [self.S, 0, self.S]
        self.mul_ops = self.div_ops = 0
        self.maxstore = 0; self.maxprod = 0
        self.upd_mul = self.upd_div = 0

    def M(self, a, b, shift=True):
        self.mul_ops += 1
        p = a * b
        self.maxprod = max(self.maxprod, abs(p))
        return p >> self.F if shift else p

    def update(self, seq, z):
        zi = [int(round(x * self.S)) for x in z]
        m0, d0 = self.mul_ops, self.div_ops
        if self.ls is None:
            self.pos, self.vel = zi, [0, 0]
        else:
            g = seq - self.ls; F = self.F
            P00, P01, P11 = self.P
            M = self.M
            g2, g3, g4 = g * g, g ** 3, g ** 4
            pos_p = [self.pos[j] + M(self.vel[j], g, False) for j in range(2)]
            P00p = P00 + 2 * M(g, P01, False) + M(g2, P11, False) + (M(self.qq, g4, False)) // 4
            P01p = P01 + M(g, P11, False) + (M(self.qq, g3, False)) // 2
            P11p = P11 + M(self.qq, g2, False)
            Sv = P00p + self.rq
            self.div_ops += 2
            K0 = (P00p << F) // Sv; K1 = (P01p << F) // Sv
            for j in range(2):
                res = zi[j] - pos_p[j]
                self.pos[j] = pos_p[j] + M(K0, res)
                self.vel[j] = self.vel[j] + M(K1, res)
            one = self.S
            self.P = [M(one - K0, P00p), M(one - K0, P01p), P11p - M(K1, P01p)]
        self.ls = seq
        self.upd_mul, self.upd_div = self.mul_ops - m0, self.div_ops - d0
        for v in (*self.pos, *self.vel, *self.P):
            self.maxstore = max(self.maxstore, abs(v))

    def step(self, now):
        if self.ls is None:
            return np.array(self.q0) / self.S
        age = now - self.ls
        out = []
        for j in range(2):
            corr = self.M(self.gq, self.vel[j]) * age
            corr = max(-self.S // 2, min(self.S // 2, corr))
            out.append((self.pos[j] + corr) / self.S)
        return np.array(out)


def packets(seed, theta=0.6, lam=0.5, loss=0.1, jit=50):
    rng = np.random.default_rng(seed)
    op = C.Operator(theta, lam, int(10 + round(jit / 10)), rng)
    lk = C.LinkEmulator(100, jit, loss, True, rng)
    heap, cnt, arr = [], 0, []
    for t in range(C.NSTEP):
        z = op.cmd(t); d = lk.packet()
        if d is not None:
            heapq.heappush(heap, (t * C.DT + d, cnt, t, z)); cnt += 1
        now = []
        while heap and heap[0][0] <= t * C.DT + 1e-9:
            _, _, s, zz = heapq.heappop(heap); now.append((s, zz))
        arr.append(now)
    return arr


def closed_loop(arr, rx_step):
    pl = C.Plant(C.QREF[0]); se = 0.0; us = []
    for t in range(C.NSTEP):
        u = rx_step(t, arr[t]); us.append(u)
        q = pl.step(u)
        se += np.sum((C.fk(q) - C.PATH[t]) ** 2)
    return 100 * np.sqrt(se / C.NSTEP), np.array(us)


def run_float(arr):
    rx = C.Receiver(C.QREF[0], "kalman", "none")
    def st(t, pk):
        for s, z in pk: rx.on_packet(s, z)
        return rx.step(t)
    return closed_loop(arr, st)


def run_fixed(arr, F):
    rx = FixedKF(F, C.QREF[0])
    def st(t, pk):
        if pk:
            s, z = max(pk, key=lambda p: p[0])
            if rx.ls is None or s > rx.ls: rx.update(s, z)
        return rx.step(t)
    e, us = closed_loop(arr, st)
    return e, us, rx


if __name__ == "__main__":
    seeds = range(40)
    FS = [10, 12, 14, 16, 18, 20, 24, 28]
    rows = []
    fl = {s: run_float(packets(s)) for s in seeds}
    base = np.mean([fl[s][0] for s in seeds])
    print(f"float receiver: mean path error {base:.3f} cm")
    for F in FS:
        d_rms, d_max, de, fit32, fit64 = [], [], [], True, True
        um = dm = 0
        for s in seeds:
            e, us, rx = run_fixed(packets(s), F)
            diff = np.abs(us - fl[s][1])
            d_rms.append(np.sqrt((diff ** 2).mean())); d_max.append(diff.max()); de.append(e)
            fit32 &= rx.maxstore < 2 ** 31; fit64 &= rx.maxprod < 2 ** 63
            um, dm = rx.upd_mul, rx.upd_div
        rows.append((F, np.mean(d_rms), np.max(d_max), np.mean(de), fit32, fit64, um, dm))
        print(f"F={F:2d}  output diff rms {np.mean(d_rms):.2e} rad  max {np.max(d_max):.2e}  path error {np.mean(de):.3f} cm  int32 {fit32}  int64 prod {fit64}  update: {um} mul + {dm} div")
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    Fv = [r[0] for r in rows]
    ax[0].semilogy(Fv, [r[1] for r in rows], "o-", color="#0b6fb3", label="RMS")
    ax[0].semilogy(Fv, [r[2] for r in rows], "s--", color="#d55e00", label="worst case")
    ax[0].set(xlabel="fractional bits F (Q format)", ylabel="command difference from float (rad)", title="Fixed point against float, same packets")
    ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(Fv, [r[3] for r in rows], "o-", color="#009e73", label="fixed point")
    ax[1].axhline(base, color="#555", ls=":", label="floating point")
    ax[1].set(xlabel="fractional bits F (Q format)", ylabel="mean path error (cm)", title="Effect on closed-loop tracking"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig("fig4_fixed_point.png", dpi=150)
    import csv
    with open("fixedpoint_results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["F", "out_diff_rms_rad", "out_diff_max_rad", "path_error_cm", "fits_int32", "fits_int64_products", "mults_per_update", "divs_per_update"]); w.writerows(rows)
