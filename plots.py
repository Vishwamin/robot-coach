import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
df = pd.read_csv("results.csv")
loo = pd.read_csv("loo_results.csv") if os.path.exists("loo_results.csv") else None
if loo is not None: df = pd.concat([df, loo])
models = list(dict.fromkeys(df.model))
INK, GRID = "#222222", "#dddddd"
style = {  # name prefix -> (label, colour, linestyle, width)
    "No help": ("No help", "#8a8a8a", "-", 1.6),
    "Always help": ("Always help (0.9)", "#CC79A7", "-", 1.6),
    "Fading": ("Fading help (tuned at 100 ms)", "#E69F00", "-", 1.6),
    "Error-based": ("Error-based assist-as-needed", "#009E73", "-", 1.6),
    "Best simple": ("Best simple rule re-tuned per cell (oracle)", "#000000", "--", 1.6),
    "RL coach (trained on M1)": ("RL coach, trained on M1 only", "#0072B2", "-", 2.4),
    "RL coach (leave": ("RL coach, never saw this model", "#D55E00", "-", 2.4),
}
def key(p):
    for k in style:
        if p.startswith(k): return k
fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
for ax, m in zip(axes, models):
    d = df[df.model == m]
    for p in d.policy.unique():
        k = key(p)
        if k is None: continue
        g = d[d.policy == p].groupby("delay_ms")["week"].agg(["mean", "min", "max"])
        lab, c, ls, lw = style[k]
        ax.plot(g.index, g["mean"], color=c, ls=ls, lw=lw, label=lab, marker="o", ms=4)
        if k.startswith("RL"): ax.fill_between(g.index, g["min"], g["max"], color=c, alpha=0.18, lw=0)
    ax.set_title(m, fontsize=11, color=INK); ax.set_xlabel("control delay (ms)")
    ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("tracking error one week later, unaided (cm)  ↓ better")
h, l = axes[0].get_legend_handles_labels()
for ax in axes:
    hh, ll = ax.get_legend_handles_labels()
    for a, b in zip(hh, ll):
        if b not in l: h.append(a); l.append(b)
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle("Skill one week later vs. control delay (shaded band = range over coach training seeds)", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0.13, 1, 0.94)); fig.savefig("fig1_week_later_error.png", dpi=160)

# fig 2: how much worse than the oracle simple rule, averaged over delays
rows = []
for m in models:
    d = df[df.model == m]
    orc = d[d.policy.str.startswith("Best simple")].groupby("delay_ms")["week"].mean()
    for p, lab in [("RL coach (trained on M1)", "RL coach, M1 only"), ("RL coach (trained on mix)", "RL coach, M1+M2+M3"),
                   ("RL coach (leave-one-model-out)", "RL coach, other 3 models")]:
        x = d[d.policy == p]
        if len(x) == 0: continue
        per_seed = x.groupby("seed").apply(lambda s: ((s.set_index("delay_ms")["week"] / orc - 1) * 100).mean())
        rows.append((m, lab, per_seed.mean(), per_seed.min(), per_seed.max()))
r = pd.DataFrame(rows, columns=["model", "coach", "mean", "lo", "hi"])
fig, ax = plt.subplots(figsize=(9, 4.2))
cols = {"RL coach, M1 only": "#0072B2", "RL coach, M1+M2+M3": "#56B4E9", "RL coach, other 3 models": "#D55E00"}
w = 0.26
for i, lab in enumerate(cols):
    s = r[r.coach == lab]
    xs = [models.index(m) + (i - 1) * w for m in s.model]
    ax.bar(xs, s["mean"], width=w - 0.03, color=cols[lab], label=lab)
    ax.errorbar(xs, s["mean"], yerr=[s["mean"] - s["lo"], s["hi"] - s["mean"]], fmt="none", ecolor=INK, lw=1)
ax.axhline(0, color=INK, lw=1)
ax.set_xticks(range(len(models))); ax.set_xticklabels([m.replace(" learns from", "\nlearns from") for m in models], fontsize=9)
ax.set_ylabel("% worse than best re-tuned simple rule\n(average over 5 delays; lower is better)")
ax.grid(axis="y", color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9); ax.set_title("Does the coach transfer to learners it was not trained on?", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig("fig2_transfer.png", dpi=160)
r.round(1).to_csv("transfer_summary.csv", index=False)
print(r.round(1).to_string())
