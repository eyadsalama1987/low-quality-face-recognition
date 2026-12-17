"""Subspace methods on top of fixed deep face features.

Every method is fitted on training identities that have features in both
domains, H (clear / gallery) and L (low quality / probe), and then exposes
transform_h() and transform_l(). Test identities are never seen in fit().

Methods
-------
Raw          : L2-normalised deep features (no adaptation).
PCAWhiten    : PCA + whitening fitted on both domains together.
JointLDA     : one LDA projection W shared by both domains.
CoupledLDA   : ours -- two projections W_H, W_L into one discriminant space.

CoupledLDA objective (generalised Rayleigh quotient on augmented features):
    x_H -> [x_H - m_H ; 0],   x_L -> [0 ; x_L - m_L]       (2p-dim)
    W = [W_H ; W_L]
    max  tr(W' S_b W) / tr(W' (S_w + r*I + g*C) W),   C = [[I, -I], [-I, I]]
The coupling term g * ||W_H - W_L||^2 interpolates between two separate
projections (g = 0) and JointLDA (g -> inf), so the Joint baseline is a
special case and g is a single, interpretable hyper-parameter.
"""
import numpy as np
from scipy.linalg import eigh


def l2n(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def _pca(X, dim):
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    dim = min(dim, Vt.shape[0])
    return mu, Vt[:dim].T, (S[:dim] ** 2) / max(len(X) - 1, 1)


def _scatter(X, y):
    """Within- and between-class scatter of X (rows) with labels y."""
    d = X.shape[1]
    mu = X.mean(0)
    Sw = np.zeros((d, d))
    Sb = np.zeros((d, d))
    for c in np.unique(y):
        Xc = X[y == c]
        mc = Xc.mean(0)
        D = Xc - mc
        Sw += D.T @ D
        dm = (mc - mu)[:, None]
        Sb += len(Xc) * (dm @ dm.T)
    return Sw, Sb


def _top_generalised(Sb, Sw, dim):
    vals, vecs = eigh(Sb, Sw)
    order = np.argsort(vals)[::-1][:dim]
    return vecs[:, order]


class Raw:
    name = "Raw"

    def fit(self, Xh, yh, Xl, yl):
        return self

    def transform_h(self, X):
        return l2n(X)

    def transform_l(self, X):
        return l2n(X)


class PCAWhiten:
    name = "PCA-Whiten"

    def __init__(self, dim=128, eps=1e-6):
        self.dim, self.eps = dim, eps

    def fit(self, Xh, yh, Xl, yl):
        X = np.vstack([l2n(Xh), l2n(Xl)])
        self.mu, self.P, var = _pca(X, self.dim)
        self.W = self.P / np.sqrt(var + self.eps)
        return self

    def _t(self, X):
        return l2n((l2n(X) - self.mu) @ self.W)

    transform_h = _t
    transform_l = _t


class JointLDA:
    name = "Joint-LDA"

    def __init__(self, pca_dim=200, out_dim=None, reg=1e-3):
        self.pca_dim, self.out_dim, self.reg = pca_dim, out_dim, reg

    def fit(self, Xh, yh, Xl, yl):
        X = np.vstack([l2n(Xh), l2n(Xl)])
        y = np.concatenate([yh, yl])
        self.mu, self.P, _ = _pca(X, self.pca_dim)
        Z = (X - self.mu) @ self.P
        Sw, Sb = _scatter(Z, y)
        Sw += self.reg * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
        dim = self.out_dim or (len(np.unique(y)) - 1)
        self.W = self.P @ _top_generalised(Sb, Sw, dim)
        return self

    def _t(self, X):
        return l2n((l2n(X) - self.mu) @ self.W)

    transform_h = _t
    transform_l = _t


class CoupledLDA:
    name = "Coupled-LDA (ours)"

    def __init__(self, pca_dim=200, out_dim=None, reg=1e-3, coupling=1.0):
        self.pca_dim, self.out_dim = pca_dim, out_dim
        self.reg, self.coupling = reg, coupling

    def fit(self, Xh, yh, Xl, yl):
        Xh, Xl = l2n(Xh), l2n(Xl)
        # shared PCA basis: the H domain can be tiny (one mugshot per person)
        self.mu, self.P, _ = _pca(np.vstack([Xh, Xl]), self.pca_dim)
        Zh, Zl = (Xh - self.mu) @ self.P, (Xl - self.mu) @ self.P
        self.mh, self.ml = Zh.mean(0), Zl.mean(0)
        p = Zh.shape[1]
        A = np.vstack([
            np.hstack([Zh - self.mh, np.zeros((len(Zh), p))]),
            np.hstack([np.zeros((len(Zl), p)), Zl - self.ml]),
        ])
        y = np.concatenate([yh, yl])
        Sw, Sb = _scatter(A, y)
        scale = np.trace(Sw) / len(Sw)
        I = np.eye(p)
        C = np.block([[I, -I], [-I, I]])
        M = Sw + self.reg * scale * np.eye(2 * p) + self.coupling * scale * C
        dim = self.out_dim or (len(np.unique(y)) - 1)
        W = _top_generalised(Sb, M, dim)
        self.Wh, self.Wl = W[:p], W[p:]
        return self

    def transform_h(self, X):
        return l2n(((l2n(X) - self.mu) @ self.P - self.mh) @ self.Wh)

    def transform_l(self, X):
        return l2n(((l2n(X) - self.mu) @ self.P - self.ml) @ self.Wl)


class CoupledDiscriminant:
    """Proposed: coupled discriminant projections that keep the full space.

        P_H(x) = S^(-1/2) (x - m_H)        gallery (high quality)
        P_L(x) = S^(-1/2) (x - m_L)        probe   (low quality)

    m_H, m_L : domain means of the L2-normalised training features (coupling:
               each domain gets its own affine part).
    S        : shrunk cross-domain within-class scatter,
               S = (1 - a) * d * S_w / tr(S_w) + a * I,
               S_w = mean over training probes of (z_L - mu_H(c))(z_L - mu_H(c))'
               where mu_H(c) is the centred gallery mean of the probe's identity.
    S^(-1/2) shrinks the directions along which a person's surveillance
    features scatter around his gallery feature (the denominator of Fisher's
    criterion) while no dimension is discarded, so it remains usable with
    only 50 training identities. a is chosen by inner cross-validation over
    training subjects (see fit_cv); a = 1 reduces to domain centering only.
    """
    name = "Coupled discriminant (ours)"

    def __init__(self, alpha=0.9, center=True):
        self.alpha, self.center = alpha, center

    def fit(self, Xh, yh, Xl, yl):
        Xh, Xl = l2n(Xh), l2n(Xl)
        d = Xh.shape[1]
        self.mh = Xh.mean(0) if self.center else np.zeros(d)
        self.ml = Xl.mean(0) if self.center else np.zeros(d)
        Zh, Zl = Xh - self.mh, Xl - self.ml
        cs = np.unique(yh)
        M = np.stack([Zh[yh == c].mean(0) for c in cs])
        D = Zl - M[np.searchsorted(cs, yl)]
        Sw = D.T @ D / len(D)
        S = (1 - self.alpha) * d * Sw / np.trace(Sw) + self.alpha * np.eye(d)
        w, V = np.linalg.eigh(S)
        self.W = V @ np.diag(w ** -0.5) @ V.T
        return self

    def transform_h(self, X):
        return l2n((l2n(X) - self.mh) @ self.W)

    def transform_l(self, X):
        return l2n((l2n(X) - self.ml) @ self.W)


def fit_cv(make, grid, Xh, yh, Xl, yl, folds=5, seed=0):
    """Pick the hyper-parameter from `grid` by k-fold cross-validation over
    the training subjects (score = rank-1 - EER on held-out subjects), then
    refit on all training subjects. Returns (fitted model, chosen value)."""
    from .evaluate import evaluate
    subjects = np.unique(yh)
    parts = np.array_split(np.random.default_rng(seed).permutation(subjects), folds)
    best, best_s = grid[0], -np.inf
    for g in grid:
        s = 0.0
        for va in parts:
            th, tl = np.isin(yh, va), np.isin(yl, va)
            m = make(g).fit(Xh[~th], yh[~th], Xl[~tl], yl[~tl])
            r = evaluate(m.transform_h(Xh[th]), yh[th], m.transform_l(Xl[tl]), yl[tl])
            s += r["rank1"] - r["eer"]
        if s > best_s:
            best, best_s = g, s
    return make(best).fit(Xh, yh, Xl, yl), best


class WCCN:
    """Within-class covariance normalisation (Hatch et al., 2006) as a direct
    baseline: ONE global mean, the within-class scatter of all training features
    of both domains pooled (each sample around its own class mean), shrunk like
    the proposed method, W = S^(-1/2); the same map for gallery and probes."""
    name = "WCCN"

    def __init__(self, alpha=0.9):
        self.alpha = alpha

    def fit(self, Xh, yh, Xl, yl):
        X = l2n(np.vstack([Xh, Xl])); y = np.concatenate([yh, yl])
        d = X.shape[1]
        self.m = X.mean(0)
        Z = X - self.m
        cs = np.unique(y)
        M = np.stack([Z[y == c].mean(0) for c in cs])
        D = Z - M[np.searchsorted(cs, y)]
        Sw = D.T @ D / len(D)
        S = (1 - self.alpha) * d * Sw / np.trace(Sw) + self.alpha * np.eye(d)
        w, V = np.linalg.eigh(S)
        self.W = V @ np.diag(w ** -0.5) @ V.T
        return self

    def transform_h(self, X):
        return l2n((l2n(X) - self.m) @ self.W)

    transform_l = transform_h

