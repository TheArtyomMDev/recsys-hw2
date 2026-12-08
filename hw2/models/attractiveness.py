import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from .relevance import F as RF

F = RF + ["relevance", "dense_cos", "log_deg_c", "log_shows_c", "ctr_c", "log_deg_a", "ctr_a", "cond_rate",
          "log_n_shown", "ppr", "rp3", "rank_dense", "rank_lexical", "rank_als", "rank_ppr", "n_sources"]


def groups(an, l, r, b=2000):
    r = r[["u", "i", "rating"]].rename(columns={"i": "c", "rating": "y"})
    u = np.sort(an.u.unique())
    d = pd.concat([an[an.u.isin(u[s:s + b])].merge(l[["a", "c"]], on="a").merge(r[r.u.isin(u[s:s + b])], on=["u", "c"])
                   for s in range(0, len(u), b)])
    s = d.groupby(["u", "a"]).y.transform("mean")
    d = d[(s > 0) & (s < 1)].sort_values(["u", "a", "c"])
    d["g"] = d.groupby(["u", "a"], sort=False).ngroup()
    return d.merge(l, on=["a", "c"], how="left")


def fit(t, v, seed=42):
    m = CatBoostRanker(loss_function="YetiRank", eval_metric="NDCG:top=10", iterations=1500, learning_rate=0.05,
                       depth=6, random_seed=seed, od_type="Iter", od_wait=100, thread_count=16, verbose=False)
    return m.fit(Pool(t[F], label=t.y, group_id=t.g), eval_set=Pool(v[F], label=v.y, group_id=v.g), use_best_model=True)

