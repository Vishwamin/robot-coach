"""Leave-one-model-out: train a coach on three learner models, test on the fourth it never saw."""
import numpy as np, pandas as pd
import arm, coach
from learners import Pop, MODELS
coach.set_table(np.load("table.npy"))
N = 600
rows = []
for held in range(4):
    train_ids = [m for m in range(4) if m != held]
    for s in range(3):
        w = coach.train_es(train_ids, 1, seed=500 + 10 * held + s, gens=150, pairs=24, n_per=32)
        for d in range(5):
            r = coach.rollout(coach.p_nn(w), [Pop(held, N, np.random.default_rng(123 + held))], d, np.random.default_rng(123))
            rows.append(dict(model=MODELS[held], delay_ms=int(arm.DELAYS_MS[d]), policy="RL coach (leave-one-model-out)", seed=s,
                             week=r["week"].mean(), imm=r["imm"].mean(), train=r["train"].mean(), lam=r["lam"].mean()))
        print("held", held, "seed", s, flush=True)
pd.DataFrame(rows).to_csv("loo_results.csv", index=False)
print("done")
