import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

H, A, V = 0, 1, 2


def read(raw):
    for c in pd.read_csv(f"{raw}/user_ratings.gz", chunksize=20000):
        for u, a, b in zip(c.userId, c.trainRatings, c.testRatings):
            yield int(u), json.loads(a.replace("'", '"')), json.loads(b.replace("'", '"'))


def users(raw):
    return pd.DataFrame([(u, len(a), sum(a.values()), len(b), sum(b.values())) for u, a, b in read(raw)],
                        columns=["user_id", "n_train", "pos_train", "n_test", "pos_test"])


def ratings(raw, keep):
    keep, r = set(keep), []
    for u, a, b in read(raw):
        if u in keep:
            r += [(u, int(i), v, 0) for i, v in a.items()] + [(u, int(i), v, 1) for i, v in b.items()]
    return pd.DataFrame(r, columns=["user_id", "item_id", "rating", "test"])


def items(raw, n=3000):
    m = pd.read_csv(f"{raw}/item_meta.gz", usecols=["itemId", "title", "content"]).rename(columns={"itemId": "item_id"})
    m["title"] = m.title.fillna("").astype(str).str.strip()
    m["content"] = m.content.fillna("").astype(str).str.split().str.join(" ").str.slice(0, n)
    return m.sort_values("item_id").reset_index(drop=True)


def encode(r, it):
    u = pd.Series(np.arange(r.user_id.nunique()), index=np.sort(r.user_id.unique()))
    i = pd.Series(np.arange(len(it)), index=it.item_id.values)
    return r.assign(u=u[r.user_id].values, i=i[r.item_id].values)


def split(t, f=(0.7, 0.85), seed=42):
    t = t.assign(z=np.random.default_rng(seed).random(len(t))).sort_values(["u", "rating", "z"])
    g = t.groupby(["u", "rating"])
    q = ((g.cumcount() + 0.5) / g.z.transform("size")).values
    return t.assign(part=np.select([q < f[0], q < f[1]], [H, A], V)).drop(columns="z")


def csr(d, n, m):
    x = sp.csr_matrix((np.ones(len(d), np.float32), (d.u.values, d.i.values)), shape=(n, m))
    x.sum_duplicates()
    return x
