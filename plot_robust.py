"""Draws fig5_robustness.png from robust_results.csv."""
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
d = pd.read_csv("robust_results.csv")
d["policy"] = d.policy.str.replace(r"RL coach \(trained on (.*)\)", r"RL-\1", regex=True)
sty = {"RL-M1": ("#0072B2", "-", "o", "RL coach (trained on M1)"), "Fading (once tuned)": ("#009E73", "--", "s", "Fading, once tuned"),
       "Assist-as-needed (once tuned)": ("#CC79A7", "--", "^", "Assist-as-needed, once tuned"), "Always help (0.9)": ("#E69F00", ":", "v", "Always help"),
       "Oracle (re-tuned per cell)": ("#222222", "-", "D", "Oracle (re-tuned per cell)")}
fig, ax = plt.subplots(2, 2, figsize=(11, 7.2), sharey="row")
for i, dm in enumerate((100, 300)):
    for j, kind in enumerate(("alpha", "kappa")):
        a = ax[i, j]; s = d[(d.kind == kind) & (d.delay_ms == dm)]
        for p, (c, ls, m, lab) in sty.items():
            g = s[s.policy == p].groupby("x").week; xs = g.mean().index.values
            a.plot(xs, g.mean().values, color=c, ls=ls, marker=m, ms=5, label=lab, lw=2 if p == "RL-M1" else 1.4)
            if p == "RL-M1": a.fill_between(xs, g.min().values, g.max().values, color=c, alpha=.18, lw=0)
        a.set_title(f"{'Mechanism dial (M2 to M4)' if kind == 'alpha' else 'Learning-rate drift, same mechanism'}, {dm} ms")
        a.set_xlabel("alpha  (0 = M2, 1 = held-out M4)" if kind == "alpha" else "learning rate multiplier")
        if kind == "kappa":
            a.set_xscale("log"); a.set_xticks([.25, .5, 1, 2, 4]); a.set_xticklabels(["0.25", "0.5", "1", "2", "4"]); a.xaxis.set_minor_formatter(NullFormatter())
        a.set_ylabel("unaided error one week later (cm)" if j == 0 else ""); a.grid(alpha=.3); a.set_ylim(0, 10.5)
ax[0, 0].legend(fontsize=8, loc="upper center")
plt.tight_layout(); plt.savefig("fig5_robustness.png", dpi=150)
