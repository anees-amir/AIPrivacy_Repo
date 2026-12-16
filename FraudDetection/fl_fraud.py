"""Federated fraud detection demo: 3 simulated banks, non-IID fraud types, FedAvg vs local vs centralised."""
import json, sys
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

S = sys.argv[1]; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 7
rng = np.random.default_rng(SEED)
df = pd.read_parquet(f"{S}/data/creditcard.parquet")
X = df.drop(columns="Class").astype(float).to_numpy(copy=True)
X[:, -1] = np.log1p(X[:, -1])
y = df["Class"].astype(int).values

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

# Assign fraud "types" (clusters) mostly to one bank each; legit split by bank size
sizes = np.array([0.55, 0.30, 0.15])
bank = rng.choice(3, size=len(ytr), p=sizes)
fi = np.where(ytr == 1)[0]
cl = KMeans(3, n_init=10, random_state=SEED).fit_predict(Xtr[fi])
for i, c in zip(fi, cl):
    p = np.full(3, 0.1); p[c] = 0.8
    bank[i] = rng.choice(3, p=p)
banks = [(Xtr[bank == b], ytr[bank == b]) for b in range(3)]

def init(d, h=32):
    r = np.random.default_rng(0)
    return [r.normal(0, np.sqrt(2 / d), (d, h)), np.zeros(h), r.normal(0, np.sqrt(1 / h), (h, 1)), np.zeros(1)]

def fwd(w, X):
    a = np.maximum(0, X @ w[0] + w[1]); return a, 1 / (1 + np.exp(-(a @ w[2] + w[3]).ravel()))

def train(w, X, y, epochs=1, lr=0.05, bs=512, pos_w=20.0, seed=0):
    w = [p.copy() for p in w]; r = np.random.default_rng(seed)
    for _ in range(epochs):
        idx = r.permutation(len(y))
        for s in range(0, len(y), bs):
            b = idx[s:s + bs]; xb, yb = X[b], y[b]
            a, p = fwd(w, xb)
            g = (p - yb) * np.where(yb == 1, pos_w, 1.0) / len(b)
            gW2 = a.T @ g[:, None]; gb2 = g.sum(keepdims=True)
            da = (g[:, None] @ w[2].T) * (a > 0)
            for k, gr in enumerate([xb.T @ da, da.sum(0), gW2, gb2]):
                w[k] -= lr * gr
    return w

def evaluate(w):
    p = fwd(w, Xte)[1]
    fpr, tpr, _ = roc_curve(yte, p)
    return {"pr_auc": float(average_precision_score(yte, p)),
            "recall_at_0.1pct_fpr": float(np.interp(0.001, fpr, tpr))}

d = X.shape[1]; R = 40; E = int(sys.argv[2]) if len(sys.argv) > 2 else 1
res = {"banks": [{"n": int(len(yb)), "fraud": int(yb.sum())} for _, yb in banks],
       "test": {"n": int(len(yte)), "fraud": int(yte.sum())}}
res["local"] = [evaluate(train(init(d), Xb, yb, epochs=R * E, seed=b)) for b, (Xb, yb) in enumerate(banks)]
res["central"] = evaluate(train(init(d), Xtr, ytr, epochs=R * E))

w = init(d); curve = []
n = np.array([len(yb) for _, yb in banks], float)
for r in range(R):
    upd = [train(w, Xb, yb, epochs=E, seed=100 * r + b) for b, (Xb, yb) in enumerate(banks)]
    w = [sum(n[b] / n.sum() * upd[b][k] for b in range(3)) for k in range(4)]
    curve.append(evaluate(w))
res["federated"] = curve[-1]; res["fed_curve"] = curve
json.dump(res, open(f"{S}/out/results_E{E}_s{SEED}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "fed_curve"}, indent=1))
