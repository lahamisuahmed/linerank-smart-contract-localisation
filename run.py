"""Line-level localisation of smart contract vulnerabilities on CPU: LineRank, ablations, keyword rules, random
ranking and GPT-4o, against manual line labels. Data are streamed into memory; only results are written."""
import json, os, re, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lineloc import data, features as F, model as Mdl, metrics as Mt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); os.makedirs(OUT, exist_ok=True)
SEEDS, K, NEG_RATE, B = [0, 1, 2], 5, 0.25, 2000
CL = data.CLASSES + ["any"]
t0 = time.time()
log = lambda *a: (print(f"[{time.time()-t0:6.0f}s]", *a), sys.stdout.flush())

contracts, labels, gpt, unresolved = data.load()
if os.environ.get("SMOKE"):
    contracts = contracts.iloc[:250]; SEEDS = [0]; B = 50; OUT = OUT + "_smoke"; os.makedirs(OUT, exist_ok=True)
ids = list(contracts.index)
log("contracts", len(ids), "| GPT-4o contracts", len(gpt), "| GPT lines not locatable", unresolved)

# ------------------------------------------------------------------ line table
rows = Parallel(n_jobs=4)(delayed(F.contract_lines)(c) for c in contracts.code)
T = {k: [] for k in ("tok", "win", "head", "text")}; D, cid, lno, Y = [], [], [], []
lost = 0
for ci, (k, recs) in enumerate(zip(ids, rows)):
    lab = labels[k]
    for r in recs:
        cand = r["dense"][F.DENSE.index("is_blank")] == 0 and r["dense"][F.DENSE.index("is_comment")] == 0
        cls = lab.get(r["line"], set())
        if not cand:
            lost += len(cls) > 0; continue
        for key in ("tok", "win", "head", "text"):
            T[key].append(r[key])
        D.append(r["dense"]); cid.append(ci); lno.append(r["line"])
        Y.append([int(c in cls) for c in data.CLASSES] + [int(bool(cls))])
D = np.array(D); cid = np.array(cid); lno = np.array(lno); Y = np.array(Y)
n_lab = sum(len(labels[k]) for k in ids)
log(f"candidate lines {len(cid):,} | labelled lines {n_lab:,} | on blank/comment lines (excluded) {lost}")


# ------------------------------------------------------------------ duplicate-aware groups and folds
def groups(codes, jaccard=0.8, min_tokens=20):
    from scipy import sparse as sp
    norm = [re.sub(r"\s+", " ", re.sub(r"//[^\n]*|/\*.*?\*/", " ", c, flags=re.S).lower()).strip() for c in codes]
    toks = [set(re.findall(r"[A-Za-z_]\w*", s)) for s in norm]
    voc, r_, c_ = {}, [], []
    for i, t in enumerate(toks):
        for w in t:
            r_.append(i); c_.append(voc.setdefault(w, len(voc)))
    M = sp.csr_matrix((np.ones(len(r_)), (r_, c_)), shape=(len(codes), len(voc)))
    inter = (M @ M.T).tocoo(); size = np.asarray(M.sum(1)).ravel(); par = list(range(len(codes)))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for i, j, v in zip(inter.row, inter.col, inter.data):
        if i < j and min(size[i], size[j]) >= min_tokens and v / (size[i] + size[j] - v) >= jaccard:
            par[f(i)] = f(j)
    first = {}
    for i, s in enumerate(norm):
        if s in first:
            par[f(i)] = f(first[s])
        else:
            first[s] = i
    return np.array([f(i) for i in range(len(codes))])


G = groups(list(contracts.code)); log("duplicate groups", len(np.unique(G)))


def folds(seed):
    rng = np.random.default_rng(seed); ug = np.unique(G); rng.shuffle(ug)
    m = {g: i % K for i, g in enumerate(ug)}
    return np.array([m[g] for g in G])


# ------------------------------------------------------------------ cross-fitted scores
def run_fold(seed, f, fold_of_contract, variant):
    use = Mdl.VARIANTS[variant]
    tr_c = fold_of_contract[cid] != f; te = np.where(~tr_c)[0]
    rng = np.random.default_rng(1000 * seed + f)
    vec = Mdl.Vectors(T, np.where(tr_c)[0])
    Xte = vec.X(T, te, use)
    out = np.zeros((len(te), len(CL)))
    for j, c in enumerate(CL):
        y_all = Y[:, j]
        keep = np.where(tr_c & ((y_all == 1) | (rng.random(len(y_all)) < NEG_RATE)))[0]   # negative subsampling
        out[:, j] = Mdl.fit_predict(vec.X(T, keep, use), D[keep], y_all[keep], Xte, D[te], use, seed)
    return te, out


SC = {}
for v in Mdl.VARIANTS:
    seeds = SEEDS
    for s in seeds:
        ck = os.path.join(OUT, f"ck_{re.sub(r'[^a-z]+', '_', v.lower())}_s{s}.npy")
        if os.path.exists(ck):
            SC[(v, s)] = np.load(ck); log("loaded", v, s); continue
        fo = folds(s)
        res = Parallel(n_jobs=int(os.environ.get("NJOBS", 4)))(delayed(run_fold)(s, f, fo, v) for f in range(K))
        P = np.zeros((len(cid), len(CL)))
        for te, out in res:
            P[te] = out
        np.save(ck, P); SC[(v, s)] = P; log("done", v, "seed", s)
ENS = {v: np.mean([SC[(v, s)] for s in SEEDS], 0) for v in Mdl.VARIANTS}   # average over fold assignments
LR = ENS["LineRank"]
KWS = np.zeros((len(cid), len(CL)))
for j, c in enumerate(data.CLASSES):
    for ci in np.unique(cid):
        idx = np.where(cid == ci)[0]
        KWS[idx, j] = Mdl.keyword_scores([T["text"][i] for i in idx], c)
for ci in np.unique(cid):
    idx = np.where(cid == ci)[0]
    KWS[idx, -1] = KWS[idx, :-1].max(1)
log("keyword baseline done")

# ------------------------------------------------------------------ evaluation per (contract, class)
by_c = {ci: np.where(cid == ci)[0] for ci in np.unique(cid)}
methods = {"LineRank": LR, "Keyword rules": KWS, **{v: ENS[v] for v in Mdl.VARIANTS if v != "LineRank"},
           **{f"{v} (seed {s})": SC[(v, s)] for v in Mdl.VARIANTS for s in SEEDS}}
rows, rand_rows, pairs = [], [], {}
for j, c in enumerate(CL):
    for ci, idx in by_c.items():
        y = Y[idx, j]
        if y.sum() == 0:
            continue
        rand_rows.append(dict(cls=c, contract=ci, **Mt.random_expectation(len(idx), int(y.sum()))))
        for m, P in methods.items():
            r = Mt.per_contract(P[idx, j], y, np.random.default_rng(ci))
            rows.append(dict(method=m, cls=c, contract=ci, n_lines=len(idx), n_pos=int(y.sum()), **r))
R = pd.DataFrame(rows); RR = pd.DataFrame(rand_rows); RR["method"] = "Random ranking"
ALL = pd.concat([R, RR], ignore_index=True)
meas = [f"top{k}" for k in Mt.KS] + ["rr", "ifa", "recall5"]
summary = ALL.groupby(["cls", "method"])[meas].mean().reset_index()
counts = R[R.method == "LineRank"].groupby("cls").agg(contracts=("contract", "size"), pos_lines=("n_pos", "sum"),
                                                       lines=("n_lines", "sum")).reset_index()
summary = summary.merge(counts, on="cls")
eff = []
for j, c in enumerate(CL):
    sel = [by_c[ci] for ci in by_c if Y[by_c[ci], j].sum() > 0]
    if not sel:
        continue
    idx = np.concatenate(sel)
    for m, P in [("LineRank", LR), ("Keyword rules", KWS)] + [(v, ENS[v]) for v in Mdl.VARIANTS if v != "LineRank"]:
        sc_ = P[idx, j] + (np.random.default_rng(0).random(len(idx)) * 1e-12 if m == "Keyword rules" else 0)
        eff.append(dict(cls=c, method=m, effort20=Mt.effort_at_recall(sc_, Y[idx, j], 0.2),
                        effort50=Mt.effort_at_recall(sc_, Y[idx, j], 0.5)))
EFF = pd.DataFrame(eff)


# paired contract-level bootstrap: LineRank against each comparator, on Top-5 and reciprocal rank, pooled over classes
def boot(a, b, key, cls_filter):
    A = ALL[(ALL.method == a) & ALL.cls.isin(cls_filter)].set_index(["cls", "contract"])[key]
    Bv = ALL[(ALL.method == b) & ALL.cls.isin(cls_filter)].set_index(["cls", "contract"])[key].loc[A.index]
    d = (A.values - Bv.values); rng = np.random.default_rng(0); n = len(d)
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


tests = []
for b in ["Keyword rules", "Random ranking"] + [v for v in Mdl.VARIANTS if v != "LineRank"]:
    for key in ("top5", "rr"):
        for scope, cf in (("eight classes", data.CLASSES), ("any vulnerability", ["any"])):
            if not ALL[(ALL.method == b) & ALL.cls.isin(cf)].shape[0]:
                continue
            d, lo, hi = boot("LineRank", b, key, cf)
            tests.append(dict(comparison=f"LineRank vs {b}", measure=key, scope=scope, diff=d, lo=lo, hi=hi,
                              established=bool(lo > 0 or hi < 0)))
TS = pd.DataFrame(tests)

# ------------------------------------------------------------------ GPT-4o, budget-matched
gk = {k: i for i, k in enumerate(ids)}
g_rows = []
for k, pred in gpt.items():
    ci = gk.get(k)
    if ci is None or ci not in by_c:
        continue
    idx = by_c[ci]; lines_here = lno[idx]
    for j, c in enumerate(CL):
        gold = set(lines_here[Y[idx, j] == 1])
        if c == "any":
            gl = {ln for ln, cs in pred.items()}
        else:
            gl = {ln for ln, cs in pred.items() if c in cs}
        if not gold and not gl:
            continue
        kb = len(gl)
        order = idx[np.argsort(-LR[idx, j], kind="stable")]
        ours = set(lno[order[:kb]]) if kb else set()
        kw_order = idx[np.argsort(-KWS[idx, j], kind="stable")]
        kw = set(lno[kw_order[:kb]]) if kb else set()
        for m, S in (("GPT-4o", gl), ("LineRank (same budget)", ours), ("Keyword rules (same budget)", kw)):
            g_rows.append(dict(method=m, cls=c, contract=ci, tp=len(S & gold), pred=len(S), gold=len(gold)))
GR = pd.DataFrame(g_rows)


def prf(df):
    tp, p, g = df.tp.sum(), df.pred.sum(), df.gold.sum()
    pr = tp / max(p, 1); rc = tp / max(g, 1)
    return dict(precision=pr, recall=rc, f1=2 * pr * rc / max(pr + rc, 1e-9), tp=int(tp), pred=int(p), gold=int(g),
                pairs=len(df), contracts=df.contract.nunique())


GS = pd.DataFrame([dict(scope=sc_, method=m, **prf(GR[(GR.method == m) & (GR.cls.isin(cf))]))
                   for sc_, cf in (("any vulnerability", ["any"]), ("class-matched", data.CLASSES))
                   for m in GR.method.unique()])


def boot_gpt(a, b, cf):
    A = GR[(GR.method == a) & GR.cls.isin(cf)].reset_index(drop=True); Bv = GR[(GR.method == b) & GR.cls.isin(cf)].reset_index(drop=True)
    rng = np.random.default_rng(0); n = len(A); out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        fa = prf(A.iloc[i])["f1"]; fb = prf(Bv.iloc[i])["f1"]; out.append(fa - fb)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


for sc_, cf in (("any vulnerability", ["any"]), ("class-matched", data.CLASSES)):
    lo, hi = boot_gpt("LineRank (same budget)", "GPT-4o", cf)
    tests.append(dict(comparison="LineRank (same budget) vs GPT-4o", measure="line F1", scope=sc_,
                      diff=float(GS[(GS.scope == sc_) & (GS.method == "LineRank (same budget)")].f1.iloc[0]
                                 - GS[(GS.scope == sc_) & (GS.method == "GPT-4o")].f1.iloc[0]), lo=lo, hi=hi,
                      established=bool(lo > 0 or hi < 0)))
TS = pd.DataFrame(tests)

# ------------------------------------------------------------------ feature importance (LineRank LR, all data, "any")
summary.to_csv(f"{OUT}/summary.csv", index=False); EFF.to_csv(f"{OUT}/effort.csv", index=False)
TS.to_csv(f"{OUT}/paired_tests.csv", index=False); GS.to_csv(f"{OUT}/gpt.csv", index=False)
ALL.to_csv(f"{OUT}/per_contract.csv", index=False)
json.dump(dict(contracts=len(ids), groups=int(len(np.unique(G))), candidate_lines=int(len(cid)), labelled_lines=n_lab,
               labelled_on_blank_or_comment=lost, gpt_contracts=len(gpt), gpt_unlocatable=unresolved,
               positives_per_class={c: int(Y[:, j].sum()) for j, c in enumerate(CL)}, seconds=time.time() - t0,
               seeds=SEEDS, folds=K, neg_rate=NEG_RATE), open(f"{OUT}/run_info.json", "w"), indent=1)
log("results written")

# feature importance: LineRank's logistic regression refitted on all contracts, with the training subsampling
del SC, ENS, methods
vec = Mdl.Vectors(T, np.arange(len(cid)))
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy import sparse
sc = StandardScaler().fit(D)
names = [f"{k}:{w}" for k in ("tok", "win", "head") for w in vec.v[k].get_feature_names_out()] + [f"struct:{d}" for d in F.DENSE]
imp, rng_i = [], np.random.default_rng(0)
for j, c in enumerate(CL):
    if Y[:, j].sum() == 0:
        continue
    keep = np.where((Y[:, j] == 1) | (rng_i.random(len(cid)) < NEG_RATE))[0]
    X = sparse.hstack([vec.X(T, keep, Mdl.VARIANTS["LineRank"]), sparse.csr_matrix(sc.transform(D[keep]))]).tocsr()
    lr = LogisticRegression(C=2.0, max_iter=2000, solver="liblinear").fit(X, Y[keep, j]); del X
    top = np.argsort(-lr.coef_[0])[:8]
    imp.append(dict(cls=c, top_features="; ".join(f"{names[t]} ({lr.coef_[0][t]:+.2f})" for t in top)))
pd.DataFrame(imp).to_csv(f"{OUT}/top_features.csv", index=False)
pd.set_option("display.width", 250)
log("\n" + summary[summary.method.isin(["LineRank", "Keyword rules", "Random ranking"])].round(3).to_string())
log("\n" + EFF.round(3).to_string()); log("\n" + TS.round(3).to_string()); log("\n" + GS.round(3).to_string())
log("TOTAL")
