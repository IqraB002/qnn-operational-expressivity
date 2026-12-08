"""
expressivity_metrics.py
=======================

Reference implementation for the algebra-to-operational hierarchy

    C_N(F_C)  <~  rank F_C  <=  rank F_Q  <=  dim O_x  <=  dim g

for parameterised quantum circuits built from Pauli generators.

Everything here is exact (no sampling approximations) except the Monte-Carlo
integration over the parameter manifold Theta used for the effective
dimension, which is what Eq. (effdim) actually requires and what the
single-point Caveat in the manuscript does *not* do.

Authors: I. Bashir, B. K. Behera, M. Ibrahim, G. Sergioli, R. Giuntini
Licence: MIT
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# 1. Pauli-string algebra (symplectic representation)
# --------------------------------------------------------------------------
# A Pauli string on n qubits is stored as a pair of bit vectors (x, z) with
#   P = i^{delta} * prod_k X_k^{x_k} Z_k^{z_k}
# Global phases are irrelevant for the Lie-algebra closure, so we track only
# (x, z) and work modulo phase.  This makes the DLA computation exact and
# cheap: for Pauli generators the Lie closure is spanned by Pauli strings,
# because [P, Q] = 0 if P, Q commute and [P, Q] = 2PQ otherwise.

PAULI = {
    "I": np.array([[1, 0], [0, 1]], dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def label_to_xz(label: str) -> tuple[int, int]:
    """Encode a Pauli string label (e.g. 'XZIY') as a packed (x, z) integer pair."""
    x = z = 0
    for k, ch in enumerate(label):
        if ch in ("X", "Y"):
            x |= 1 << k
        if ch in ("Z", "Y"):
            z |= 1 << k
    return x, z


def xz_to_label(x: int, z: int, n: int) -> str:
    out = []
    for k in range(n):
        xb, zb = (x >> k) & 1, (z >> k) & 1
        out.append({(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}[(xb, zb)])
    return "".join(out)


def _popcount(v: int) -> int:
    return bin(v).count("1")


def commutes(p: tuple[int, int], q: tuple[int, int]) -> bool:
    """Symplectic form: P and Q commute iff <x_p,z_q> + <x_q,z_p> = 0 mod 2."""
    return (_popcount(p[0] & q[1]) + _popcount(q[0] & p[1])) % 2 == 0


def pauli_product(p: tuple[int, int], q: tuple[int, int]) -> tuple[int, int]:
    """Product of two Pauli strings, modulo phase."""
    return (p[0] ^ q[0], p[1] ^ q[1])


def dla_closure(generators: list[str], n: int, max_dim: int = 20000) -> list[tuple[int, int]]:
    """
    Exact dynamical Lie algebra for Pauli generators.

    Returns the list of Pauli strings (as (x,z) pairs) spanning g.  Because
    [iP, iQ] is proportional to iPQ whenever P and Q anticommute, the Lie
    closure of a set of Pauli strings is again spanned by Pauli strings, and
    the closure is obtained by repeatedly multiplying anticommuting pairs.
    The identity is excluded (g is a subalgebra of su(2^n)).
    """
    basis = {label_to_xz(g) for g in generators}
    basis.discard((0, 0))
    frontier = set(basis)

    while frontier:
        new = set()
        for p in frontier:
            for q in basis:
                if commutes(p, q):
                    continue
                r = pauli_product(p, q)
                if r != (0, 0) and r not in basis:
                    new.add(r)
        if not new:
            break
        basis |= new
        frontier = new
        if len(basis) > max_dim:
            raise MemoryError(f"DLA exceeded max_dim={max_dim}; use fewer qubits.")

    return sorted(basis)


def pauli_matrix(p: tuple[int, int], n: int) -> np.ndarray:
    """Dense matrix of a Pauli string.  Only for small n."""
    label = xz_to_label(p[0], p[1], n)
    m = np.array([[1.0 + 0j]])
    for ch in label:
        m = np.kron(m, PAULI[ch])
    return m


# --------------------------------------------------------------------------
# 2. Circuit, state manifold, and Fisher matrices
# --------------------------------------------------------------------------


@dataclass
class Ansatz:
    """A layered ansatz U(theta) = G_p(theta_p) ... G_1(theta_1)."""

    name: str
    n: int
    generator_labels: list[str]      # the DLA-generating set (defines g)
    sequence: list[str]              # the actual ordered gate sequence (defines p)
    _mats: list[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self):
        self._mats = [pauli_matrix(label_to_xz(s), self.n) for s in self.sequence]

    @property
    def p(self) -> int:
        return len(self.sequence)

    @property
    def dim(self) -> int:
        return 2 ** self.n

    def dla(self) -> list[tuple[int, int]]:
        return dla_closure(self.generator_labels, self.n)

    def state_and_derivatives(self, theta: np.ndarray, psi0: np.ndarray):
        """
        Return psi(theta) and the list of d psi / d theta_j.

        Gate j is exp(-i theta_j P_j) = cos(theta_j) I - i sin(theta_j) P_j,
        using P_j^2 = I.  The derivative inserts -i P_j at position j.
        """
        p = self.p
        # forward partial products applied to psi0
        prefix = [psi0.copy()]
        for j in range(p):
            v = prefix[-1]
            c, s = np.cos(theta[j]), np.sin(theta[j])
            prefix.append(c * v - 1j * s * (self._mats[j] @ v))
        psi = prefix[-1]

        derivs = []
        for j in range(p):
            # apply -i P_j to the state just before gate j, then gate j, then the rest
            v = -1j * (self._mats[j] @ prefix[j])
            c, s = np.cos(theta[j]), np.sin(theta[j])
            v = c * v - 1j * s * (self._mats[j] @ v)
            for k in range(j + 1, p):
                c, s = np.cos(theta[k]), np.sin(theta[k])
                v = c * v - 1j * s * (self._mats[k] @ v)
            derivs.append(v)
        return psi, derivs


def orbit_dimension(dla_basis: list[tuple[int, int]], rho: np.ndarray, n: int,
                    tol: float = 1e-9) -> int:
    """
    dim O_x = dim g - dim g_rho, computed as the rank of the linear map
    A -> [A, rho] restricted to g.  This is exactly Eq. (orbit_dimension).
    """
    cols = []
    for pxz in dla_basis:
        P = pauli_matrix(pxz, n)
        comm = P @ rho - rho @ P
        cols.append(comm.reshape(-1))
    M = np.array(cols).T
    return int(np.linalg.matrix_rank(M, tol=tol))


def qfim_pure(psi: np.ndarray, derivs: list[np.ndarray]) -> np.ndarray:
    """F_Q = 4 Re[<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>]  (Eq. pure_qfim)."""
    D = np.array(derivs)                       # (p, dim)
    G = D.conj() @ D.T                         # <d_i|d_j>
    a = D.conj() @ psi                         # <d_i|psi>
    F = 4.0 * np.real(G - np.outer(a, a.conj()))
    return 0.5 * (F + F.T)


def cfim_computational(psi: np.ndarray, derivs: list[np.ndarray],
                       eps: float = 1e-12) -> np.ndarray:
    """
    Classical FIM for a computational-basis measurement,
    F_C[ij] = sum_y (d_i p_y)(d_j p_y)/p_y  (Eq. cfim_definition).
    """
    prob = np.abs(psi) ** 2
    D = np.array(derivs)
    dp = 2.0 * np.real(np.conj(psi)[None, :] * D)      # (p, dim)
    keep = prob > eps
    w = dp[:, keep] / np.sqrt(prob[keep])
    F = w @ w.T
    return 0.5 * (F + F.T)


def cfim_local_z(psi: np.ndarray, derivs: list[np.ndarray], n: int,
                 eps: float = 1e-12) -> np.ndarray:
    """
    Classical FIM for the *coarse-grained* measurement of Z on qubit 0 only.
    Included to exhibit the rank(F_C) << rank(F_Q) contraction explicitly.
    """
    dim = 2 ** n
    idx = np.arange(dim)
    bit = (idx >> (n - 1)) & 1                          # qubit 0 = most significant
    prob = np.abs(psi) ** 2
    D = np.array(derivs)
    dp_full = 2.0 * np.real(np.conj(psi)[None, :] * D)
    p_out = np.array([prob[bit == b].sum() for b in (0, 1)])
    dp_out = np.array([dp_full[:, bit == b].sum(axis=1) for b in (0, 1)]).T  # (p,2)
    keep = p_out > eps
    w = dp_out[:, keep] / np.sqrt(p_out[keep])
    F = w @ w.T
    return 0.5 * (F + F.T)


# --------------------------------------------------------------------------
# 3. Spectral rank surrogates and effective dimension
# --------------------------------------------------------------------------


def spectral_ranks(F: np.ndarray, tol: float = 1e-10) -> dict:
    """rank, stable rank, entropy rank, condition number (Eqs. 40-42, 74)."""
    lam = np.linalg.eigvalsh(F)
    lam = np.clip(lam, 0.0, None)
    # Relative threshold, exactly as in Eq. (numerical_rank) of the manuscript:
    #   rank_tau(F) = #{ lambda_i > tau * max_j lambda_j }.
    # (An earlier version used tau * max(lambda_max, 1); the two coincide for
    #  every Fisher matrix in the study, since lambda_max >= 4 throughout.)
    nz = lam[lam > tol * lam.max()] if lam.max() > 0 else lam[:0]
    out = {"rank": int(nz.size)}
    if nz.size == 0:
        return {**out, "stable_rank": 0.0, "entropy_rank": 0.0, "cond": np.inf}
    q = nz / nz.sum()
    out["stable_rank"] = float((lam ** 2).sum() / lam.max() ** 2)
    out["entropy_rank"] = float(np.exp(-(q * np.log(q)).sum()))
    out["cond"] = float(nz.max() / nz.min())
    return out


def effective_dimension(fisher_samples: list[np.ndarray], N: int, gamma: float = 1.0,
                        p: int | None = None) -> float:
    """
    Manifold-integrated effective dimension, Eq. (effdim), with the integral over
    Theta estimated by Monte Carlo over `fisher_samples` (i.i.d. uniform theta).

    This is the quantity the manuscript's Caveat says is *not* computed by the
    single-point construction.  Here it is computed properly:

        Fbar = p * V / int tr F  * F        (normalisation, Eq. normfim)
        d    = 2 log( (1/V) int sqrt(det(I + kappa Fbar)) ) / log kappa
    """
    if p is None:
        p = fisher_samples[0].shape[0]
    kappa = gamma * N / (2.0 * np.pi * np.log(N))
    if kappa <= 1.0:
        raise ValueError(f"kappa={kappa:.3f} <= 1; increase N (need N > ~2pi log N/gamma).")

    mean_trace = np.mean([np.trace(F) for F in fisher_samples])
    if mean_trace <= 0:
        return 0.0
    scale = p / mean_trace                      # enforces manifold-average tr(Fbar) = p

    # z(theta) = 1/2 sum_i log(1 + kappa lambda_i)   (Eq. zdecomp, numerically stable)
    zs = []
    for F in fisher_samples:
        lam = np.clip(np.linalg.eigvalsh(scale * F), 0.0, None)
        zs.append(0.5 * np.sum(np.log1p(kappa * lam)))
    zs = np.array(zs)

    # log-mean-exp for (1/V) int exp(z)
    zmax = zs.max()
    log_mean_exp = zmax + np.log(np.mean(np.exp(zs - zmax)))
    return float(2.0 * log_mean_exp / np.log(kappa))


def effective_dimension_bootstrap_se(fisher_samples, N, gamma=1.0, p=None,
                                    n_boot=500, seed=0):
    """
    Monte Carlo standard error of effective_dimension(), estimated by a
    non-parametric bootstrap over the parameter samples (resampling theta
    with replacement and recomputing both the normalisation and the
    log-mean-exp integral).
    """
    rng = np.random.default_rng(seed)
    m = len(fisher_samples)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, m, size=m)
        vals.append(effective_dimension([fisher_samples[i] for i in idx],
                                        N, gamma, p=p))
    return float(np.std(vals, ddof=1))


# --------------------------------------------------------------------------
# 4. Ansatz families
# --------------------------------------------------------------------------


def snap_ties(x, rtol: float = 1e-8) -> np.ndarray:
    """
    Merge values that agree to relative tolerance `rtol` into exact ties.

    Several spectral surrogates are mathematically equal across configurations
    (e.g. stable rank = 4 exactly for every product-family depth), but are
    stored with ~1e-16 round-off whose sign varies between NumPy/BLAS builds.
    A rank statistic would order that noise as if it were signal. Values are
    sorted and grouped whenever consecutive entries differ by at most
    rtol * max(|a|, |b|); each group is replaced by its smallest member.
    """
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    out = x.copy()
    rep = x[order[0]]
    for prev, cur in zip(order[:-1], order[1:]):
        if abs(x[cur] - x[prev]) > rtol * max(abs(x[cur]), abs(x[prev])):
            rep = x[cur]
        out[cur] = rep
    return out


def spearman_tie_aware(x, y, rtol: float = 1e-8) -> float:
    """Spearman rho after snap_ties on both arguments (platform independent)."""
    from scipy.stats import spearmanr
    return float(spearmanr(snap_ties(x, rtol), snap_ties(y, rtol)).statistic)


def _pauli_on(n: int, positions: dict[int, str]) -> str:
    s = ["I"] * n
    for k, v in positions.items():
        s[k] = v
    return "".join(s)


def product_ansatz(n: int, layers: int) -> Ansatz:
    """Product family: independent single-qubit Y rotations.  dim g = n."""
    gens = [_pauli_on(n, {k: "Y"}) for k in range(n)]
    seq = [g for _ in range(layers) for g in gens]
    return Ansatz(f"product(n={n},L={layers})", n, gens, seq)


def tfim_ansatz(n: int, layers: int) -> Ansatz:
    """TFIM-chain family: transverse-field Ising chain generators; polynomial dim g."""
    gens = ([_pauli_on(n, {k: "X"}) for k in range(n)]
            + [_pauli_on(n, {k: "Z", k + 1: "Z"}) for k in range(n - 1)])
    seq = [g for _ in range(layers) for g in gens]
    return Ansatz(f"tfim(n={n},L={layers})", n, gens, seq)


def hea_ansatz(n: int, layers: int) -> Ansatz:
    """Hardware-efficient family: generates su(2^n), exponential dim g."""
    gens = ([_pauli_on(n, {k: "Y"}) for k in range(n)]
            + [_pauli_on(n, {k: "Z"}) for k in range(n)]
            + [_pauli_on(n, {k: "Z", k + 1: "Z"}) for k in range(n - 1)])
    seq = [g for _ in range(layers) for g in gens]
    return Ansatz(f"hea(n={n},L={layers})", n, gens, seq)


FAMILIES = {"product": product_ansatz, "tfim": tfim_ansatz, "hea": hea_ansatz}


# --------------------------------------------------------------------------
# 5. Full hierarchy evaluation
# --------------------------------------------------------------------------


def evaluate(ansatz: Ansatz, n_theta: int = 40, seed: int = 0,
             measurement: str = "computational", psi0: np.ndarray | None = None) -> dict:
    """Evaluate every rung of the hierarchy for one ansatz."""
    rng = np.random.default_rng(seed)
    dim = ansatz.dim
    if psi0 is None:
        psi0 = np.zeros(dim, dtype=complex)
        psi0[0] = 1.0

    g = ansatz.dla()
    dim_g = len(g)
    rho0 = np.outer(psi0, psi0.conj())
    dim_orbit = orbit_dimension(g, rho0, ansatz.n)

    fq_samples, fc_samples = [], []
    rq, rc = [], []
    for _ in range(n_theta):
        theta = rng.uniform(0.0, 2.0 * np.pi, ansatz.p)
        psi, derivs = ansatz.state_and_derivatives(theta, psi0)
        FQ = qfim_pure(psi, derivs)
        FC = (cfim_computational(psi, derivs) if measurement == "computational"
              else cfim_local_z(psi, derivs, ansatz.n))
        fq_samples.append(FQ)
        fc_samples.append(FC)
        rq.append(spectral_ranks(FQ))
        rc.append(spectral_ranks(FC))

    agg = lambda rs, key: float(np.mean([r[key] for r in rs]))
    return {
        "name": ansatz.name,
        "n": ansatz.n,
        "p": ansatz.p,
        "dim_g": dim_g,
        "dim_orbit": dim_orbit,
        "rank_FQ": max(r["rank"] for r in rq),
        "rank_FC": max(r["rank"] for r in rc),
        "stable_rank_FQ": agg(rq, "stable_rank"),
        "entropy_rank_FQ": agg(rq, "entropy_rank"),
        "stable_rank_FC": agg(rc, "stable_rank"),
        "entropy_rank_FC": agg(rc, "entropy_rank"),
        "_fq": fq_samples,
        "_fc": fc_samples,
    }


def check_hierarchy(res: dict) -> bool:
    """Assert the chain rank F_C <= rank F_Q <= dim O <= dim g."""
    return res["rank_FC"] <= res["rank_FQ"] <= res["dim_orbit"] <= res["dim_g"]


if __name__ == "__main__":
    print(f"{'ansatz':<22}{'p':>5}{'dim g':>8}{'dim O':>8}{'rk FQ':>8}"
          f"{'rk FC':>8}{'sr FQ':>9}{'er FQ':>9}  chain")
    print("-" * 88)
    for n in (3, 4):
        for fam in ("product", "tfim", "hea"):
            for L in (1, 2, 4):
                a = FAMILIES[fam](n, L)
                r = evaluate(a, n_theta=25, seed=1)
                ok = "OK" if check_hierarchy(r) else "VIOLATED"
                print(f"{r['name']:<22}{r['p']:>5}{r['dim_g']:>8}{r['dim_orbit']:>8}"
                      f"{r['rank_FQ']:>8}{r['rank_FC']:>8}"
                      f"{r['stable_rank_FQ']:>9.2f}{r['entropy_rank_FQ']:>9.2f}  {ok}")
