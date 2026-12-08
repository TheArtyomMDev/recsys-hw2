import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

W = r"(?u)\b[^\W\d_]{2,}\b"


def norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, n, out=np.zeros(x.shape, np.float32), where=n > 1e-12).astype(np.float32)


def texts(it):
    return (it.title + ". " + it.content).tolist()


def tfidf(t):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.3, max_features=200000, sublinear_tf=True,
                           dtype=np.float32, token_pattern=W).fit_transform(t).tocsr()


def svd(x, d=128, seed=42):
    return norm(TruncatedSVD(d, n_iter=5, random_state=seed).fit_transform(x))


def encode(t, n=256, b=64, name="cointegrated/rubert-tiny2"):
    tok, m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    o, e = np.argsort([len(s) for s in t]), np.zeros((len(t), m.config.hidden_size), np.float32)
    with torch.inference_mode():
        for s in range(0, len(t), b):
            j = o[s:s + b]
            x = tok([t[k] for k in j], padding=True, truncation=True, max_length=n, return_tensors="pt")
            e[j] = m(**x).last_hidden_state[:, 0].numpy()
    return norm(e)
