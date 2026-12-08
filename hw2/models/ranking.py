from itertools import islice

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

F = ["rrf", "n_support", "support_share", "best_rank", "max_rel", "mean_rel", "max_attr", "mean_attr",
     "log_deg_c", "ctr_c", "als_score", "profile_cos", "log_n_anchors", "user_pos_rate"]


def order(l, s, name):
    l = l.sort_values(["a", s, "c"], ascending=[True, False, True])
    return l.assign(**{name: l.groupby("a").cumcount().values + 1})


def pool(an, l, seen, col, n=30, m=200, k=10.0, b=2000):
    h = l.loc[l[col] <= n, ["a", "c", col, "relevance", "attract"]].sort_values(["a", col], kind="stable")
    ha, hc = h.a.values.astype(np.int64), h.c.values.astype(np.int64)
    N = int(max(ha.max(), hc.max(), seen.i.max(), an.a.max())) + 1
    cnt = np.bincount(ha, minlength=N)
    off = np.concatenate([[0], np.cumsum(cnt)])
    an = an.sort_values("u", kind="stable")
    au, aa = an.u.values.astype(np.int64), an.a.values.astype(np.int64)
    sk = np.sort(seen.u.values.astype(np.int64) * N + seen.i.values)
    us, out = np.unique(au), []
    for s in range(0, len(us), b):
        lo, hi = np.searchsorted(au, us[s]), np.searchsorted(au, us[min(s + b, len(us)) - 1], "right")
        bu, ba = au[lo:hi], aa[lo:hi]
        w = cnt[ba]
        j = np.repeat(off[ba], w) + np.arange(w.sum()) - np.repeat(np.cumsum(w) - w, w)
        u, c = np.repeat(bu, w), hc[j]
        key = u * N + c
        keep = sk[np.minimum(np.searchsorted(sk, key), len(sk) - 1)] != key
        o = np.argsort(key[keep], kind="stable")
        key, u, c, j = key[keep][o], u[keep][o], c[keep][o], j[keep][o]
        r, rel, att = h[col].values[j].astype(float), h.relevance.values[j], h.attract.values[j]
        st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        q = np.diff(np.r_[st, len(key)])
        g = pd.DataFrame({"u": u[st], "c": c[st], "rrf": np.add.reduceat(1 / (k + r), st), "n_support": q,
                          "best_rank": np.minimum.reduceat(r, st), "max_rel": np.maximum.reduceat(rel, st),
                          "mean_rel": np.add.reduceat(rel, st) / q, "max_attr": np.maximum.reduceat(att, st),
                          "mean_attr": np.add.reduceat(att, st) / q})
        g = g.iloc[np.lexsort((g.c.values, -g.rrf.values, g.u.values))]
        g["rank"] = g.groupby("u", sort=False).cumcount() + 1
        out.append(g[g["rank"] <= m])
    d = pd.concat(out, ignore_index=True)
    return d.assign(support_share=d.n_support / np.bincount(au)[d.u.values])


def user_features(d, st, uv, iv, prof, dense, na, pr):
    u, c = d.u.values, d.c.values
    return d.assign(log_deg_c=np.log1p(st.deg.values[c]), ctr_c=st.ctr.values[c],
                    als_score=np.einsum("ij,ij->i", uv[u], iv[c]), profile_cos=np.einsum("ij,ij->i", prof[u], dense[c]),
                    log_n_anchors=np.log1p(na.reindex(u).fillna(0).values), user_pos_rate=pr.reindex(u).fillna(0).values)


def label(d, t):
    return d.merge(t.rename(columns={"i": "c"}).assign(y=1), on=["u", "c"], how="left").y.fillna(0).values


def fit(t, v, seed=42):
    m = CatBoostRanker(loss_function="YetiRank", eval_metric="NDCG:top=10", iterations=1000, learning_rate=0.05,
                       depth=6, random_seed=seed, od_type="Iter", od_wait=100, thread_count=16, verbose=False)
    return m.fit(Pool(t[F], label=t.y, group_id=t.u), eval_set=Pool(v[F], label=v.y, group_id=v.u), use_best_model=True)


def top(d, s, k=10):
    d = d.sort_values(["u", s, "c"], ascending=[True, False, True])
    return d.assign(rank=d.groupby("u").cumcount() + 1).query("rank <= @k")[["u", "c", "rank"]].rename(columns={"c": "i"})


def popular(deg, us, seen, k=10):
    b, s = np.argsort(-deg, kind="stable"), seen.groupby("u").i.agg(set)
    return pd.DataFrame([(u, i, j + 1) for u in us for j, i in enumerate(islice((i for i in b if i not in s[u]), k))],
                        columns=["u", "i", "rank"])


def metrics(rec, t, us, k=10):
    w = 1 / np.log2(np.arange(2, k + 2))
    h = rec[rec["rank"] <= k].merge(t, on=["u", "i"])
    dcg = pd.Series(w[h["rank"].values - 1], index=h.u.values).groupby(level=0).sum().reindex(us).fillna(0).values
    hit = h.groupby("u").size().reindex(us).fillna(0).values
    n = t.groupby("u").size().reindex(us).fillna(0).values
    idcg = np.array([w[:int(min(x, k))].sum() for x in n])
    return pd.DataFrame({"u": us, "ndcg": np.divide(dcg, idcg, out=np.zeros(len(us)), where=idcg > 0),
                         "recall": np.divide(hit, n, out=np.zeros(len(us)), where=n > 0)})


def group_ndcg(d, s, k=10):
    w = 1 / np.log2(np.arange(2, k + 2))
    d = d.sort_values(["g", s, "c"], ascending=[True, False, True])
    r = d.groupby("g").cumcount().values
    dcg = pd.Series(d.y.values * np.where(r < k, w[np.minimum(r, k - 1)], 0), index=d.g.values).groupby(level=0).sum()
    idcg = d.groupby("g").y.sum().apply(lambda x: w[:int(min(x, k))].sum())
    return dcg / idcg
