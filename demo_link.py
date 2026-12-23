"""Side-by-side demo: same operator, same lossy link, one 0.6 s blackout.
Left: naive receiver (hold last packet, no shield). Right: Kalman receiver + bounded shield.
Writes demo_link.mp4, demo_link.gif, demo_link_last.png. Needs numpy + matplotlib (+ ffmpeg for mp4)."""
import sys, os, heapq, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ros2_ws/src/delay_arm"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from delay_arm import core as C

SEED, LOSS, JIT, BO0, BOLEN, THETA, LAM = 11, 0.10, 50, 130, 60, 0.6, 0.5
VLIM = 2 * np.abs(np.diff(C.QREF, axis=0)).max() / C.DT


def run(strategy, shield):
    rng = np.random.default_rng(SEED)
    op = C.Operator(THETA, LAM, int(10 + round(JIT / 10)), rng)
    lk = C.LinkEmulator(100, JIT, LOSS, True, rng)
    rx = C.Receiver(C.QREF[0], strategy, shield); pl = C.Plant(C.QREF[0])
    heap, cnt, Q, V, got, E = [], 0, [], [], [], []
    for t in range(C.NSTEP):
        z = op.cmd(t); d = lk.packet()
        if BO0 <= t < BO0 + BOLEN:
            d = None
        if d is not None:
            heapq.heappush(heap, (t * C.DT + d, cnt, t, z)); cnt += 1
        n = 0
        while heap and heap[0][0] <= t * C.DT + 1e-9:
            _, _, s, zz = heapq.heappop(heap); rx.on_packet(s, zz); n += 1
        q = pl.step(rx.step(t)); Q.append(q.copy()); V.append(np.abs(pl.v).max()); got.append(n > 0)
        E.append(np.linalg.norm(C.fk(q) - C.PATH[t]))
    return np.array(Q), np.array(V), np.array(got), np.array(E)


runs = {"Naive: hold last packet, no shield": run("hold", "none"), "Kalman receiver + bounded shield": run("kalman", "bounded")}
fig, axs = plt.subplots(2, 2, figsize=(11, 6.6), gridspec_kw=dict(height_ratios=[3, 1.1]))
bg, fg, ok, bad, tr = "#ffffff", "#15212b", "#0f8a6a", "#b4312a", "#0b6fb3"
arts = []
for j, (name, (Q, V, got, E)) in enumerate(runs.items()):
    a, b = axs[0, j], axs[1, j]
    a.set_xlim(-0.1, 0.58); a.set_ylim(-0.32, 0.42); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    a.set_title(f"{name}\nRMS error {100*np.sqrt((E**2).mean()):.1f} cm, peak joint speed {V.max():.1f} rad/s", fontsize=10)
    a.plot(*C.PATH.T, "--", color="#8a96a0", lw=1.2)
    trail, = a.plot([], [], color=tr, lw=2); arm, = a.plot([], [], "-o", color=fg, lw=5, ms=6)
    tgt, = a.plot([], [], "o", color="#d4561a", ms=8)
    txt = a.text(0.02, 0.03, "", transform=a.transAxes, fontsize=10, color=bad, weight="bold")
    tt = np.arange(C.NSTEP) * C.DT
    b.axvspan(BO0 * C.DT, (BO0 + BOLEN) * C.DT, color=bad, alpha=0.12, lw=0)
    b.axhline(VLIM, color=bad, ls=":", lw=1); b.text(0.05, VLIM * 1.03, "lurch threshold", color=bad, fontsize=8)
    b.plot(tt, np.where(got, 0.0, np.nan) , alpha=0)
    line, = b.plot([], [], color=fg, lw=1.6)
    b.set_xlim(0, 4); b.set_ylim(0, 7); b.set_xlabel("time (s)"); b.set_ylabel("joint speed (rad/s)")
    arts.append((trail, arm, tgt, txt, line, Q, V))
fig.suptitle("Same operator, same 100 ms link (10% bursty loss, 50 ms jitter), one 0.6 s blackout (shaded)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95))
tt = np.arange(C.NSTEP) * C.DT


def draw(k):
    for trail, arm, tgt, txt, line, Q, V in arts:
        H = np.array([C.fk(q) for q in Q[:k + 1]])
        trail.set_data(H[:, 0], H[:, 1])
        e = np.array([C.L1 * np.cos(Q[k, 0]), C.L1 * np.sin(Q[k, 0])])
        arm.set_data([0, e[0], H[-1, 0]], [0, e[1], H[-1, 1]])
        tgt.set_data([C.PATH[k, 0]], [C.PATH[k, 1]])
        txt.set_text("LINK DOWN" if BO0 <= k < BO0 + BOLEN else "")
        line.set_data(tt[:k + 1], V[:k + 1])
    return []


frames = list(range(0, C.NSTEP, 4)) + [C.NSTEP - 1] * 10
ani = FuncAnimation(fig, lambda i: draw(frames[i]), frames=len(frames), interval=40)
draw(C.NSTEP - 1); fig.savefig("demo_link_last.png", dpi=130)
ani.save("demo_link.gif", writer=PillowWriter(fps=25), dpi=70)
try:
    ani.save("demo_link.mp4", writer=FFMpegWriter(fps=25), dpi=110)
except Exception as e:
    print("mp4 skipped:", e)
for name, (Q, V, got, E) in runs.items():
    print(name, "| RMS %.2f cm | peak dev %.1f cm | peak speed %.1f rad/s" % (100 * np.sqrt((E ** 2).mean()), 100 * E.max(), V.max()))
