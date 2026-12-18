"""Check of negative subsampling: LineRank trained with a quarter of the negative lines (as in run.py) and with all of
them, on the same duplicate-aware folds of a random subset of contracts. Reports localisation measures and the
per-contract rank agreement (Kendall's tau). Writes results/subsampling_check.json."""
import json, os, sys
import numpy as np
from scipy.stats import kendalltau
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lineloc import data, features as F, model as Mdl, metrics as Mt

N_SUB, K, SEED = int(os.environ.get("N_SUB", 600)), 5, 0
contracts, labels, _, _ = data.load()
rng = np.random.default_rng(SEED)
ids = sorted(rng.choice(contracts.index, N_SUB, replace=False))
CL = data.CLASSES + ["any"]
T = {k: [] for k in ("tok", "win", "head")}; D, cid, Y = [], [], []
for ci, k in enumerate(ids):
    for r in F.contract_lines(contracts.loc[k, "code"]):
        if r["dense"][F.DENSE.index("is_blank")] or r["dense"][F.DENSE.index("is_comment")]:
            continue
        cls = labels[k].get(r["line"], set())
        for key in T:
            T[key].append(r[key])
        D.append(r["dense"]); cid.append(ci); Y.append([int(c in cls) for c in data.CLASSES] + [int(bool(cls))])
D, cid, Y = np.array(D), np.array(cid), np.array(Y)

import re
norm = [re.sub(r"\s+", " ", re.sub(r"//[^\n]*|/\*.*?\*/", " ", contracts.loc[k, "code"], flags=re.S).lower()).strip() for k in ids]
toks = [set(re.findall(r"[A-Za-z_]\w*", s)) for s in norm]
par = list(range(len(ids)))
def find(x):
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
for i in range(len(ids)):
    for j in range(i + 1, len(ids)):
        a, b = toks[i], toks[j]
        if (min(len(a), len(b)) >= 20 and len(a & b) / len(a | b) >= 0.8) or norm[i] == norm[j]:
            par[find(i)] = find(j)
G = np.array([find(i) for i in range(len(ids))]); ug = np.unique(G); rng.shuffle(ug)
fold = np.array([{g: i % K for i, g in enumerate(ug)}[g] for g in G])

P = {0.25: np.zeros(Y.shape), 1.0: np.zeros(Y.shape)}
use = Mdl.VARIANTS["LineRank"]
for f in range(K):
    tr = fold[cid] != f; te = np.where(~tr)[0]
    vec = Mdl.Vectors(T, np.where(tr)[0]); Xte = vec.X(T, te, use)
    for j in range(len(CL)):
        r_ = np.random.default_rng(f)
        u = r_.random(len(cid))
        for rate in P:
            keep = np.where(tr & ((Y[:, j] == 1) | (u < rate)))[0]
            P[rate][te, j] = Mdl.fit_predict(vec.X(T, keep, use), D[keep], Y[keep, j], Xte, D[te], use, SEED)
    print("fold", f, "done", flush=True)

out = {"contracts": N_SUB, "lines": int(len(cid))}
for scope, cols in (("any vulnerability", [len(CL) - 1]), ("eight classes", list(range(len(CL) - 1)))):
    m = {rate: {"top1": [], "top5": [], "rr": []} for rate in P}; taus = []
    for j in cols:
        for ci in np.unique(cid):
            idx = np.where(cid == ci)[0]; y = Y[idx, j]
            if y.sum() == 0:
                continue
            for rate in P:
                r = Mt.per_contract(P[rate][idx, j], y, np.random.default_rng(ci))
                for k in m[rate]:
                    m[rate][k].append(r[k])
            if len(idx) > 1:
                taus.append(kendalltau(P[0.25][idx, j], P[1.0][idx, j]).statistic)
    out[scope] = {f"rate_{rate}": {k: float(np.mean(v)) for k, v in m[rate].items()} for rate in P}
    out[scope]["pairs"] = len(m[0.25]["rr"]); out[scope]["median_kendall_tau"] = float(np.nanmedian(taus))
json.dump(out, open(os.path.join(HERE, "results", "subsampling_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
