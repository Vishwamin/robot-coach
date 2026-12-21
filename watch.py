"""Watch the arm: python3 watch.py [delay_ms]   (default 300)

Draws one 4-second trial of the same arm used in the study, for three policies,
side by side, plus the command signals underneath (the ECE view).

  - dashed circle = the path the hand must trace
  - blue line     = the hand's trail so far
  - bottom strip  = joint-1 command: what is sent, and what the joint actually does

Saves watch.mp4 and watch.gif. On your laptop, set SHOW = True to open a window.
"""
import sys
import numpy as np
import matplotlib
SHOW = False
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
import arm

DELAY_MS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
D = int(round(DELAY_MS / (arm.DT * 1000)))
THETA = 0.3                                   # a fairly unskilled learner


def trial(lam, seed=4):
    """Same physics as arm.simulate for ONE learner, but it keeps the whole trajectory."""
    rng = np.random.default_rng(seed)
    shift = int(round(-(1 - THETA) * arm.LAG0 + THETA * (D + arm.PLANT_LAG)))
    sd = arm.noise_sd(np.array([THETA]))[0]
    noise = np.zeros(2)
    q = arm.QREF[0].copy()
    v = np.zeros(2)
    cmd = np.zeros((arm.NSTEP, 2)); qs = np.zeros((arm.NSTEP, 2)); err2 = 0.0
    a = 0.97
    for t in range(arm.NSTEP):
        noise = a * noise + np.sqrt(1 - a * a) * sd * rng.standard_normal(2)
        human = arm.QREF[(t + shift) % arm.NSTEP] + noise
        expert = arm.QREF[(t + D + arm.PLANT_LAG) % arm.NSTEP]
        cmd[t] = lam * expert + (1 - lam) * human
        u = cmd[t - D] if t >= D else arm.QREF[0]
        acc = arm.WN ** 2 * (u - q) - 2 * arm.ZETA * arm.WN * v
        v = v + acc * arm.DT
        q = q + v * arm.DT
        qs[t] = q
        err2 += np.sum((arm.fk(q) - arm.PATH[t]) ** 2)
    return cmd, qs, 100 * np.sqrt(err2 / arm.NSTEP)


policies = [("No help  (lam = 0)", 0.0), ("Light shared control  (lam = 0.3)", 0.3), ("Heavy help  (lam = 0.9)", 0.9)]
runs = [trial(l) for _, l in policies]

# faithfulness check: our trajectory error must equal the study's simulate() for the same noise
for (name, lam), (cmd, qs, e) in zip(policies, runs):
    e_ref = arm.simulate(np.array([THETA]), np.array([lam]), D, np.random.default_rng(4))[0]
    assert abs(e - e_ref) < 1e-9, (name, e, e_ref)

fig = plt.figure(figsize=(13, 7.2))
gs = fig.add_gridspec(2, 3, height_ratios=[3, 1.25], hspace=0.28, wspace=0.12)
axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
sig = [fig.add_subplot(gs[1, i]) for i in range(3)]
trail_lines, arm_lines, dots, cursors = [], [], [], []
tt = np.arange(arm.NSTEP) * arm.DT
for i, ((name, lam), (cmd, qs, e)) in enumerate(zip(policies, runs)):
    ax = axs[i]
    ax.plot(arm.PATH[:, 0], arm.PATH[:, 1], "--", color="#999999", lw=1.2)
    ax.plot(0, 0, "ks", ms=7)
    ax.set_xlim(-0.1, 0.58); ax.set_ylim(-0.32, 0.42); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{name}\nRMS path error {e:.1f} cm", fontsize=11)
    (tr,) = ax.plot([], [], color="#0072B2", lw=1.8); trail_lines.append(tr)
    (al,) = ax.plot([], [], "-o", color="#222222", lw=3, ms=5); arm_lines.append(al)
    (dt,) = ax.plot([], [], "o", color="#D55E00", ms=7); dots.append(dt)
    s = sig[i]
    s.plot(tt, cmd[:, 0], color="#E69F00", lw=1.2, label="command sent")
    s.plot(tt, qs[:, 0], color="#009E73", lw=1.2, label="joint 1 actual")
    s.plot(tt, arm.QREF[:, 0], ":", color="#666666", lw=1, label="ideal")
    s.set_xlim(0, tt[-1]); s.set_xlabel("time (s)", fontsize=9)
    s.tick_params(labelsize=8)
    cur = s.axvline(0, color="k", lw=1); cursors.append(cur)
    if i == 0:
        s.set_ylabel("joint 1 angle (rad)", fontsize=9); s.legend(fontsize=7, loc="upper right", frameon=False)
fig.suptitle(f"Two-link arm tracing a circle with {DELAY_MS} ms control delay, tremor noise and an unskilled learner (skill {THETA})",
             fontsize=12)


def update(f):
    t = min(f * 4, arm.NSTEP - 1)
    for (cmd, qs, e), tr, al, dt, cur in zip(runs, trail_lines, arm_lines, dots, cursors):
        q = qs[t]
        elbow = np.array([arm.L1 * np.cos(q[0]), arm.L1 * np.sin(q[0])])
        hand = arm.fk(q)
        al.set_data([0, elbow[0], hand[0]], [0, elbow[1], hand[1]])
        h = arm.fk(qs[: t + 1])
        tr.set_data(h[:, 0], h[:, 1])
        dt.set_data([arm.PATH[t, 0]], [arm.PATH[t, 1]])
        cur.set_xdata([tt[t], tt[t]])
    return []


anim = FuncAnimation(fig, update, frames=arm.NSTEP // 4 + 8, interval=40, blit=False)
if SHOW:
    plt.show()
else:
    anim.save("watch.mp4", writer=FFMpegWriter(fps=25, bitrate=2400))
    anim.save("watch.gif", writer=PillowWriter(fps=20))
    update(arm.NSTEP // 4 * 4 // 1)
    fig.savefig("watch_last_frame.png", dpi=110)
    print("saved watch.mp4, watch.gif, watch_last_frame.png")
