"""Check the ROS-free core against the Python study (netlink.py), with no ROS needed.
Run from the repository root:  python3 ros2_ws/src/delay_arm/selftest.py"""
import sys, os, heapq, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from delay_arm import core as C

def run(strategy, shield, loss, jit, burst, seed, theta=0.6, lam=0.5, base=100, blackout_ms=0):
    rng = np.random.default_rng(seed)
    dnom = int(base / 10 + round(jit / 10))
    op = C.Operator(theta, lam, dnom, rng)
    lk = C.LinkEmulator(base, jit, loss, burst, rng)
    rx = C.Receiver(C.QREF[0], strategy, shield)
    pl = C.Plant(C.QREF[0])
    heap, cnt, se, pk, vk = [], 0, 0.0, 0.0, 0.0
    bo0 = rng.integers(60, 360) if blackout_ms else -1
    for t in range(C.NSTEP):
        z = op.cmd(t)
        d = lk.packet()
        if bo0 <= t < bo0 + blackout_ms // 10:
            d = None
        if d is not None:
            heapq.heappush(heap, (t * C.DT + d, cnt, t, z)); cnt += 1
        while heap and heap[0][0] <= t * C.DT + 1e-9:
            _, _, s, zz = heapq.heappop(heap); rx.on_packet(s, zz)
        q = pl.step(rx.step(t))
        e = np.linalg.norm(C.fk(q) - C.PATH[t])
        se += e * e; pk = max(pk, e); vk = max(vk, np.abs(pl.v).max())
    return 100 * np.sqrt(se / C.NSTEP), 100 * pk, vk

if __name__ == "__main__":
    ref = {}
    for strat, sh, loss, jit, burst in [("kalman", "none", 0.10, 50, False), ("hold", "none", 0.10, 50, False), ("kalman", "bounded", 0.10, 50, False)]:
        r = np.mean([run(strat, sh, loss, jit, burst, s)[0] for s in range(60)])
        print(f"core {strat:7s} shield={sh:8s} loss 10% jitter 50: RMS {r:.2f} cm")
