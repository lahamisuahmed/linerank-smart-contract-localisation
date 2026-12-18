"""CPU line ranker and the keyword-rule baseline."""
import re
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

VARIANTS = {                       # which inputs each model sees
    "LineRank": dict(tok=True, win=True, head=True, dense=True),
    "w/o structural features": dict(tok=True, win=True, head=True, dense=False),
    "w/o context (window, function header)": dict(tok=True, win=False, head=False, dense=True),
    "line tokens only": dict(tok=True, win=False, head=False, dense=False),
}


class Vectors:
    """TF-IDF vocabularies fitted on training lines only."""

    def __init__(self, T, train_idx):
        mk = lambda: TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=3, max_features=30000,
                                     sublinear_tf=True, lowercase=False)
        self.v = {k: mk().fit([T[k][i] for i in train_idx]) for k in ("tok", "win", "head")}

    def X(self, T, idx, use):
        parts = [self.v[k].transform([T[k][i] for i in idx]) for k in ("tok", "win", "head") if use[k]]
        return sparse.hstack(parts).tocsr()


def fit_predict(Xs_tr, D_tr, y, Xs_te, D_te, use, seed=0):
    """Logistic regression on sparse tokens (+ scaled structural features); when structural features are used, blended
    with gradient-boosted trees on them. Returns scores for the test lines."""
    if y.sum() == 0:
        return np.zeros(Xs_te.shape[0])
    if use["dense"]:
        sc = StandardScaler().fit(D_tr)
        A_tr = sparse.hstack([Xs_tr, sparse.csr_matrix(sc.transform(D_tr))]).tocsr()
        A_te = sparse.hstack([Xs_te, sparse.csr_matrix(sc.transform(D_te))]).tocsr()
    else:
        A_tr, A_te = Xs_tr, Xs_te
    lr = LogisticRegression(C=2.0, max_iter=2000, solver="liblinear").fit(A_tr, y)
    p = lr.predict_proba(A_te)[:, 1]
    if use["dense"]:
        gb = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0,
                                            random_state=seed).fit(D_tr, y)
        p = 0.5 * p + 0.5 * gb.predict_proba(D_te)[:, 1]
    return p


# ------------------------------------------------------------------ keyword-rule baseline
RULES = {
    "reentrancy": r"\.call\.value\s*\(|\.call\{\s*value|\.call\s*\(",
    "unchecked_low_calls": r"\.(call|send|delegatecall|callcode)\s*[\({]|\.call\.value",
    "arithmetic": r"(?<![+\-*/=<>!])[+\-*](?![+\-*/=])|\+=|-=|\*=",
    "time_manipulation": r"\bnow\b|block\.timestamp|block\.number",
    "bad_randomness": r"block\.(blockhash|difficulty|timestamp|number|coinbase)|blockhash\s*\(|\bnow\b|keccak256|sha3",
    "access_control": r"tx\.origin|selfdestruct|suicide|delegatecall|\bowner\s*=",
    "denial_service": r"\b(for|while)\s*\(|\.length|\.(send|transfer)\s*\(",
    "front_running": r"\bapprove\s*\(|transferFrom|keccak256|sha3",
}


def keyword_scores(texts, cls):
    """1 for lines matching the class's lexical signature, else 0; ties are later broken by line order (an auditor
    reading top-down), implemented as a tiny decreasing offset."""
    pat = re.compile(RULES[cls])
    n = len(texts)
    return np.array([float(bool(pat.search(t))) for t in texts]) - np.arange(n) * 1e-9
