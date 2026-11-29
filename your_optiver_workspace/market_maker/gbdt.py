"""
gbdt -- small gradient-boosted regression trees in pure numpy (no sklearn/lightgbm needed).

Histogram algorithm: features are quantile-binned once (<= 32 bins), each tree is grown
depth-wise with squared loss, row subsampling and L2 leaf shrinkage. Trees are stored as
flat arrays so live prediction is a few hundred comparisons per stock.

    m = GBDT(n_trees=150, depth=3, lr=0.08).fit(X, y)
    p = m.predict(X)            # batch
    p = m.predict_one(x)        # live, one row (fast path)
    d = m.to_dict(); m2 = GBDT.from_dict(d)
"""

import numpy as np


class GBDT:
    def __init__(self, n_trees=150, depth=3, lr=0.08, n_bins=32, min_leaf=300, l2=50.0,
                 subsample=0.5, seed=0):
        self.n_trees, self.depth, self.lr, self.n_bins = n_trees, depth, lr, n_bins
        self.min_leaf, self.l2, self.subsample, self.seed = min_leaf, l2, subsample, seed
        self.edges, self.trees, self.base = None, [], 0.0

    # ------------------------------------------------------------ training
    def _bin(self, X):
        B = np.empty(X.shape, dtype=np.uint8)
        for j, e in enumerate(self.edges):
            B[:, j] = np.searchsorted(e, X[:, j], side="right")
        return B

    def fit(self, X, y, verbose=False):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, k = X.shape
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, j], qs)) for j in range(k)]
        B = self._bin(X)
        nb = self.n_bins
        rng = np.random.default_rng(self.seed)
        self.base = 0.0                      # no intercept: drift does not generalise
        pred = np.zeros(n)
        self.trees = []
        for t in range(self.n_trees):
            g = y - pred
            rows = np.flatnonzero(rng.random(n) < self.subsample)
            # flat tree: feature, threshold-bin, value per node (heap layout)
            n_nodes = 2 ** (self.depth + 1) - 1
            feat = np.full(n_nodes, -1, np.int32)
            thr = np.zeros(n_nodes, np.int32)
            val = np.zeros(n_nodes)
            node_rows = {0: rows}
            for node in range(2 ** self.depth - 1):
                r = node_rows.pop(node, None)
                if r is None or len(r) < 2 * self.min_leaf:
                    if r is not None:
                        node_rows[node] = r      # stays a leaf
                    continue
                gr = g[r]
                G, N = gr.sum(), len(r)
                best = (0.0, -1, 0)
                for j in range(k):
                    hs = np.bincount(B[r, j], weights=gr, minlength=nb + 1)
                    hc = np.bincount(B[r, j], minlength=nb + 1)
                    cs, cc = np.cumsum(hs)[:-1], np.cumsum(hc)[:-1]
                    ok = (cc >= self.min_leaf) & (N - cc >= self.min_leaf)
                    if not ok.any():
                        continue
                    gain = cs ** 2 / (cc + self.l2) + (G - cs) ** 2 / (N - cc + self.l2) - G ** 2 / (N + self.l2)
                    gain[~ok] = -np.inf
                    b = int(np.argmax(gain))
                    if gain[b] > best[0]:
                        best = (gain[b], j, b)
                if best[1] < 0:
                    node_rows[node] = r
                    continue
                _, j, b = best
                feat[node], thr[node] = j, b
                left = B[r, j] <= b
                node_rows[2 * node + 1], node_rows[2 * node + 2] = r[left], r[~left]
            for node, r in node_rows.items():
                val[node] = self.lr * g[r].sum() / (len(r) + self.l2)
            self.trees.append((feat, thr, val))
            pred += self._predict_tree(B, feat, thr, val)
            if verbose and (t + 1) % 50 == 0:
                print(f"    tree {t + 1}: train mse {np.mean((y - pred) ** 2):.4f}")
        return self

    @staticmethod
    def _predict_tree(B, feat, thr, val):
        node = np.zeros(len(B), np.int64)
        while True:
            f = feat[node]
            inner = f >= 0
            if not inner.any():
                return val[node]
            idx = np.flatnonzero(inner)
            go_left = B[idx, f[idx]] <= thr[node[idx]]
            node[idx] = np.where(go_left, 2 * node[idx] + 1, 2 * node[idx] + 2)

    # ------------------------------------------------------------ prediction
    def predict(self, X):
        B = self._bin(np.asarray(X, float))
        p = np.full(len(B), self.base)
        for feat, thr, val in self.trees:
            p += self._predict_tree(B, feat, thr, val)
        return p

    def predict_one(self, x):
        b = [int(np.searchsorted(e, v, side="right")) for e, v in zip(self.edges, x)]
        s = self.base
        for feat, thr, val in self._flat:
            node = 0
            while feat[node] >= 0:
                node = 2 * node + 1 if b[feat[node]] <= thr[node] else 2 * node + 2
            s += val[node]
        return s

    @property
    def _flat(self):
        if getattr(self, "_cache", None) is None:
            self._cache = [(f.tolist(), t.tolist(), v.tolist()) for f, t, v in self.trees]
        return self._cache

    # ------------------------------------------------------------ persistence
    def to_dict(self):
        return {"edges": [e.tolist() for e in self.edges], "base": self.base, "lr": self.lr,
                "trees": [[f.tolist(), t.tolist(), v.tolist()] for f, t, v in self.trees]}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.edges = [np.asarray(e) for e in d["edges"]]
        m.base = d["base"]
        m.trees = [(np.asarray(f, np.int32), np.asarray(t, np.int32), np.asarray(v)) for f, t, v in d["trees"]]
        return m
