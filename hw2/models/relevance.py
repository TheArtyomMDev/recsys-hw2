import numpy as np
from catboost import CatBoostClassifier

from .lists import sdot

F = ["title_cos", "lex_svd_cos", "title_jaccard", "same_title", "als_cos", "cf_cos", "log_n_co",
     "min_title_len", "max_title_len", "min_text_len", "max_text_len", "min_log_deg", "max_log_deg"]


def label(d, x, lh=0.10, dh=0.80, ll=0.04, dl=0.75):
    d = d.assign(lex=sdot(x, d.a.values, d.c.values))
    return d.assign(y=np.select([(d.lex >= lh) & (d.dense_cos >= dh), (d.lex < ll) & (d.dense_cos < dl)], [1, 0], -1))


def split(d, seed=42):
    a = np.random.default_rng(seed).permutation(np.sort(d.a.unique()))
    n = len(a)
    s = dict(zip(a, ["train"] * int(n * 0.6) + ["val"] * int(n * 0.2) + ["test"] * (n - int(n * 0.6) - int(n * 0.2))))
    return d.assign(split=d.a.map(s))


def fit(d, seed=42):
    t, v = d[d.split == "train"], d[d.split == "val"]
    m = CatBoostClassifier(iterations=2000, learning_rate=0.05, depth=6, eval_metric="AUC", random_seed=seed,
                           od_type="Iter", od_wait=100, thread_count=16, verbose=False)
    return m.fit(t[F], t.y, eval_set=(v[F], v.y), use_best_model=True)


def threshold(y, s, p=0.9):
    o = np.argsort(-s, kind="stable")
    q = np.cumsum(y[o]) / np.arange(1, len(y) + 1)
    return float(s[o][np.flatnonzero(q >= p).max()])

