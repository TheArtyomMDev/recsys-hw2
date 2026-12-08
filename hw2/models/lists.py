import re

import faiss
import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.cpu.als import AlternatingLeastSquares
from sklearn.feature_extraction.text import CountVectorizer
from threadpoolctl import threadpool_limits

from .text import W, norm

SRC = ("dense", "lexical", "als", "ppr")


def als(x, f=128, reg=1.0, alpha=40.0, it=15, seed=42):
    c = x.copy()
    c.data = 1 + alpha * c.data
    m = AlternatingLeastSquares(factors=f, regularization=reg, alpha=1.0, iterations=it, random_state=seed)
    m.fit(c, show_progress=False)
    return np.asarray(m.user_factors), np.asarray(m.item_factors)


def fold_in(y, x, alpha=40.0, reg=1.0):
    y = y.astype(np.float64)
    g, k = y.T @ y, y.shape[1]
    o = np.zeros((x.shape[0], k), np.float32)
    with threadpool_limits(1):
        for u in range(x.shape[0]):
            j = x.indices[x.indptr[u]:x.indptr[u + 1]]
            if len(j):
                o[u] = np.linalg.solve(g + alpha * y[j].T @ y[j] + reg * np.eye(k), (1 + alpha) * y[j].sum(0))
    return o


def knn(e, q, k, name):
    e = norm(e)
    v = np.flatnonzero(np.abs(e).sum(1) > 0)
    ix = faiss.IndexHNSWFlat(e.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    ix.hnsw.efConstruction = 100
    ix.add(e[v])
    ix.hnsw.efSearch = 128
    s, j = ix.search(e[q], k + 1)
    c = np.where(j >= 0, v[np.maximum(j, 0)], -1)
    a = np.repeat(q, k + 1).reshape(len(q), -1)
    ok = (c >= 0) & (c != a) & np.isin(q, v)[:, None]
    d = pd.DataFrame({"a": a[ok], "c": c[ok], f"score_{name}": s[ok]})
    d[f"rank_{name}"] = d.groupby("a").cumcount() + 1
    return d[d[f"rank_{name}"] <= k]


def graph(x, r, q, known, k=30, restart=0.15, beta=0.5, b=512):
    x = x.astype(np.float32).tocsr()
    xt, rt, xc = x.T.tocsr(), r.astype(np.float32).T.tocsr(), x.tocsc()
    di, du = np.asarray(x.sum(0)).ravel(), np.asarray(x.sum(1)).ravel()
    iu = sp.diags(np.where(du > 0, 1 / np.maximum(du, 1), 0).astype(np.float32))
    ii = np.where(di > 0, 1 / np.maximum(di, 1), 0).astype(np.float32)
    pen = np.where(di > 0, np.maximum(di, 1) ** -beta, 0).astype(np.float32)
    kn = {a: g.c.values for a, g in known.groupby("a")}
    P, F = [], []
    for s in range(0, len(q), b):
        a = q[s:s + b]
        u = xc[:, a]
        co, sh = (xt @ u).toarray(), (rt @ u).toarray()
        y = (xt @ (iu @ (u @ sp.diags(ii[a])))).toarray()
        p = y + np.float32(1 - restart) * np.asarray(xt @ (iu @ (x @ (y * ii[:, None]))), np.float32)
        z = p * pen[:, None]
        z[a, np.arange(len(a))] = -1
        t = np.argpartition(-z, k, axis=0)[:k]
        for j, aa in enumerate(a):
            c = t[:, j][z[t[:, j], j] > 0]
            c = c[np.argsort(-z[c, j])]
            P.append((np.full(len(c), aa), c, np.arange(1, len(c) + 1), z[c, j]))
            c = np.union1d(kn.get(aa, np.empty(0, int)), c).astype(np.int64)
            F.append((np.full(len(c), aa), c, p[c, j], np.maximum(z[c, j], 0), co[c, j], sh[c, j]))
    P = pd.DataFrame({k: np.concatenate([t[i] for t in P]) for i, k in enumerate(["a", "c", "rank_ppr", "score_ppr"])})
    F = pd.DataFrame({k: np.concatenate([t[i] for t in F]) for i, k in enumerate(["a", "c", "ppr", "rp3", "n_co", "n_shown"])})
    return P, F


def union(fr, g, k):
    d = fr[0]
    for f in fr[1:]:
        d = d.merge(f, on=["a", "c"], how="outer")
    for s in SRC:
        d[f"rank_{s}"] = d[f"rank_{s}"].fillna(k + 1).astype(np.int16)
    d["n_sources"] = sum((d[f"rank_{s}"] <= k).astype(np.int8) for s in SRC)
    d = d[d.a != d.c].merge(g, on=["a", "c"], how="left")
    d[["ppr", "rp3", "n_co", "n_shown"]] = d[["ppr", "rp3", "n_co", "n_shown"]].fillna(0)
    return d.sort_values(["a", "c"]).reset_index(drop=True)


def stats(h, n, w=20.0):
    p = np.bincount(h.i[h.rating == 1], minlength=n).astype(np.float32)
    s = np.bincount(h.i, minlength=n).astype(np.float32)
    return pd.DataFrame({"deg": p, "shows": s, "ctr": (p + w * p.sum() / s.sum()) / (s + w)})


def dot(e, a, c, b=200000):
    return np.concatenate([np.einsum("ij,ij->i", e[a[s:s + b]], e[c[s:s + b]]) for s in range(0, len(a), b)])


def sdot(x, a, c, b=100000):
    return np.concatenate([np.asarray(x[a[s:s + b]].multiply(x[c[s:s + b]]).sum(1)).ravel()
                           for s in range(0, len(a), b)])


def features(d, it, dense, title, lex, al, st):
    a, c = d.a.values, d.c.values
    tb = CountVectorizer(binary=True, token_pattern=W, dtype=np.float32).fit_transform(it.title).tocsr()
    n = np.asarray(tb.sum(1)).ravel()
    nt = np.array([re.sub(r"\W+", " ", t.lower()).strip() for t in it.title], dtype=object)
    code = pd.factorize(nt)[0].astype(np.int64)
    code[nt == ""] = -1 - np.arange((nt == "").sum())
    tl = it.title.str.split().str.len().values.astype(np.float32)
    xl = np.log1p(it.content.str.len().values).astype(np.float32)
    ld, ctr = np.log1p(st.deg.values), st.ctr.values
    co, sh = d.n_co.values, d.n_shown.values
    q = np.sqrt(st.deg.values[a] * st.deg.values[c])
    j = sdot(tb, a, c)
    u = n[a] + n[c] - j
    return d.assign(
        dense_cos=dot(dense, a, c), title_cos=dot(title, a, c), lex_svd_cos=dot(lex, a, c), als_cos=dot(norm(al), a, c),
        title_jaccard=np.divide(j, u, out=np.zeros_like(j), where=u > 0), same_title=(code[a] == code[c]).astype(np.int8),
        min_title_len=np.minimum(tl[a], tl[c]), max_title_len=np.maximum(tl[a], tl[c]),
        min_text_len=np.minimum(xl[a], xl[c]), max_text_len=np.maximum(xl[a], xl[c]),
        min_log_deg=np.minimum(ld[a], ld[c]), max_log_deg=np.maximum(ld[a], ld[c]), log_deg_a=ld[a], log_deg_c=ld[c],
        log_shows_c=np.log1p(st.shows.values[c]), ctr_a=ctr[a], ctr_c=ctr[c],
        cf_cos=np.divide(co, q, out=np.zeros_like(co), where=q > 0) * co / (co + 5), log_n_co=np.log1p(co),
        log_n_shown=np.log1p(sh), cond_rate=(co + 5 * ctr[c]) / (sh + 5))
