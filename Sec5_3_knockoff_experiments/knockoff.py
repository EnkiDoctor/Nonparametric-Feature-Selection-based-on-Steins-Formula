"""Gaussian Model-X knockoffs and Stein feature statistics for Section 5.3."""

import numpy as np


def build_sigma(p: int, rho: float) -> np.ndarray:
    """Return the identity or AR(1) correlation matrix for the Gaussian design."""
    if rho == 0.0:
        return np.eye(p, dtype=np.float64)
    idx = np.arange(p)
    return (rho ** np.abs(idx[:, None] - idx[None, :])).astype(np.float64)


def solve_cso(Sigma: np.ndarray) -> np.ndarray:
    """Closed-form CSO knockoff diagonal S = lambda_min(Sigma) * I_p."""
    lam_min = float(np.linalg.eigvalsh(Sigma)[0])
    return np.full(Sigma.shape[0], lam_min, dtype=np.float64)


def solve_sdp_admm(
    Sigma: np.ndarray,
    max_iter: int = 800,
    rho_admm: float = 1.0,
    tol: float = 1e-6,
) -> np.ndarray:
    """SDP knockoff (Barber & Candes, 2015): max sum(s) s.t. 0 <= s <= diag(Sigma), 2*Sigma - diag(s) >= 0."""
    p = Sigma.shape[0]
    if np.allclose(Sigma, np.eye(p)):
        return np.ones(p, dtype=np.float64)
    diag_S = np.diag(Sigma).copy()
    lam_min = float(np.linalg.eigvalsh(Sigma)[0])
    s = np.minimum(diag_S, 2.0 * lam_min * 0.99)
    twoSig = 2.0 * Sigma
    Z = twoSig - np.diag(s)
    U = np.zeros((p, p), dtype=np.float64)
    for _ in range(max_iter):
        rhs = np.diag(twoSig - Z - U) + 1.0 / rho_admm
        s_new = np.clip(rhs, 0.0, diag_S)
        M = twoSig - np.diag(s_new) - U
        M = 0.5 * (M + M.T)
        ev, V = np.linalg.eigh(M)
        Z_new = (V * np.maximum(ev, 0.0)) @ V.T
        R = Z_new + np.diag(s_new) - twoSig
        U = U + R
        r_norm = np.linalg.norm(R, "fro")
        d_norm = rho_admm * np.linalg.norm(Z_new - Z, "fro")
        s, Z = s_new, Z_new
        if r_norm < tol and d_norm < tol:
            break
    # Strictly feasible backoff so Sigma^ext is invertible
    ev_min = float(np.linalg.eigvalsh(twoSig - np.diag(s))[0])
    if ev_min < 1e-4:
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if np.linalg.eigvalsh(twoSig - mid * np.diag(s))[0] >= 1e-4:
                lo = mid
            else:
                hi = mid
        s = lo * s
    return s


def solve_mvr(Sigma: np.ndarray, max_iter: int = 150, tol: float = 1e-8) -> np.ndarray:
    """MVR knockoff (Spector & Janson, 2022): min tr((2*Sigma - diag(s))^{-1}) + sum(1/s_j)."""
    p = Sigma.shape[0]
    if np.allclose(Sigma, np.eye(p)):
        return np.ones(p, dtype=np.float64)
    lam_min = float(np.linalg.eigvalsh(Sigma)[0])
    s = np.full(p, min(lam_min, 0.99 * float(np.min(np.diag(Sigma)))), dtype=np.float64)
    twoSig = 2.0 * Sigma
    for _ in range(max_iter):
        A = twoSig - np.diag(s)
        Ainv = np.linalg.inv(A)
        Ainv2 = Ainv @ Ainv
        grad = np.diag(Ainv2) - 1.0 / (s * s)
        if np.max(np.abs(grad)) < tol:
            break
        H = 2.0 * (Ainv * Ainv2) + np.diag(2.0 / (s ** 3))
        step = -np.linalg.solve(H, grad)
        f0 = float(np.trace(Ainv) + np.sum(1.0 / s))
        alpha = 1.0
        while alpha > 1e-10:
            s_try = s + alpha * step
            if np.all(s_try > 1e-8):
                ev = np.linalg.eigvalsh(twoSig - np.diag(s_try))
                if ev[0] > 1e-8:
                    f_try = float(np.sum(1.0 / ev) + np.sum(1.0 / s_try))
                    if f_try <= f0 + 1e-4 * alpha * float(np.dot(grad, step)):
                        s = s_try
                        break
            alpha *= 0.5
        if alpha <= 1e-10:
            break
    return s


def precompute_knockoff_factors(Sigma: np.ndarray, s_vec: np.ndarray):
    """Return the conditional mean factor, noise factor, and joint precision matrix."""
    if Sigma.ndim != 2 or Sigma.shape[0] != Sigma.shape[1] or s_vec.shape != (Sigma.shape[0],):
        raise ValueError("Expected a square covariance and one diagonal entry per feature.")
    if not np.allclose(Sigma, Sigma.T) or not np.all(s_vec > 0):
        raise ValueError("Expected a symmetric covariance and positive knockoff diagonal.")
    S = np.diag(s_vec)
    # The Stein statistic requires an invertible joint covariance.
    np.linalg.cholesky(2.0 * Sigma - S)
    Sinv_S = np.linalg.solve(Sigma, S)
    Sig_k = 2.0 * S - S @ Sinv_S
    Sig_k = 0.5 * (Sig_k + Sig_k.T)
    ev, V = np.linalg.eigh(Sig_k)
    Lk = V * np.sqrt(np.maximum(ev, 0.0))
    Sig_ext = np.block([[Sigma, Sigma - S], [Sigma - S, Sigma]])
    Sig_ext_inv = np.linalg.inv(Sig_ext)
    return Sinv_S, Lk, Sig_ext_inv


def sample_knockoff_fast(
    X: np.ndarray,
    Sinv_S: np.ndarray,
    Lk: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw Gaussian knockoffs conditional on the observed rows of X."""
    mu_k = X - X @ Sinv_S
    return mu_k + rng.standard_normal(X.shape) @ Lk.T


def stat_stein_ext(
    X: np.ndarray,
    Xk: np.ndarray,
    y: np.ndarray,
    Sig_ext_inv: np.ndarray,
    k1: int = 5,
):
    """Return fixed-rank and peak-rank signed statistics and the estimated rank."""
    n, p = X.shape
    if not 1 <= k1 <= p or p < 2:
        raise ValueError("The peak estimator requires p >= 2 and 1 <= k1 <= p.")
    y = np.asarray(y).reshape(-1)
    if Xk.shape != X.shape or y.size != n or Sig_ext_inv.shape != (2 * p, 2 * p) or n == 0:
        raise ValueError("Incompatible data, response or joint precision dimensions.")
    if np.all(y == y[0]):
        return np.zeros(p), np.zeros(p), 1
    X_ext = np.hstack([X, Xk])
    # Use the same response normalization for all knockoff constructions and ranks.
    yc = (y - y.mean()) / (y.std() + 1e-12)
    Xt = X_ext @ Sig_ext_inv
    M = (Xt.T * yc) @ Xt / n
    M = 0.5 * (M + M.T)
    ev, U = np.linalg.eigh(M)
    order = np.argsort(np.abs(ev))[::-1]
    sv = np.abs(ev[order])
    U = U[:, order]

    # Row norms of the leading fixed-rank eigenspace.
    b_o = np.linalg.norm(U[:, :k1], axis=1)
    om_o = b_o[:p] - b_o[p:]

    # Estimate the rank from successive changes in knockoff-coordinate mass.
    kn = np.sum(U[p:, :p] ** 2, axis=0)
    rho_sc = (sv[: p - 1] / (1.0 + sv[: p - 1])) * np.abs(kn[1:] - kn[:-1])
    k1_hat = int(np.argmax(rho_sc)) + 1
    b_p = np.linalg.norm(U[:, :k1_hat], axis=1)
    om_p = b_p[:p] - b_p[p:]
    return om_o, om_p, k1_hat


def stat_ols(X: np.ndarray, Xk: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return absolute OLS coefficient differences for the original and knockoff features."""
    p = X.shape[1]
    X_ext = np.hstack([X, Xk])
    Xc = X_ext - X_ext.mean(0, keepdims=True)
    y = np.asarray(y).reshape(-1)
    yc = y - y.mean()
    b, _, _, _ = np.linalg.lstsq(Xc, yc, rcond=None)
    ab = np.abs(b)
    return ab[:p] - ab[p:]


def knockoff_plus_select(W: np.ndarray, q: float = 0.2) -> np.ndarray:
    """Return zero-based feature indices selected by the knockoff+ threshold."""
    W = np.asarray(W)
    if not 0 < q < 1 or W.ndim != 1 or not np.all(np.isfinite(W)):
        raise ValueError("Expected a finite vector of statistics and 0 < q < 1.")
    absW = np.abs(W)
    ts = np.sort(np.unique(absW[absW > 0]))
    for t in ts:
        if (1 + np.sum(W <= -t)) / max(1, np.sum(W >= t)) <= q:
            return np.where(W >= t)[0]
    return np.array([], dtype=int)


def eval_selection(selected: np.ndarray, act_idx: np.ndarray):
    """Compute power and false discovery proportion for one simulated data set."""
    active = set(act_idx)
    discoveries = set(selected)
    power = len(discoveries & active) / len(active)
    fdp = len(discoveries - active) / max(len(discoveries), 1)
    return power, fdp
