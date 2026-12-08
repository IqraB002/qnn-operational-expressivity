"""
finite_n_table.py
=================
Reproduces Table "finiteN" of the manuscript (Sec. 4.1): the local
effective-dimension contribution d^loc_{N,gamma}(theta*) for the isotropic
circuit A and the heavy-tailed circuit B at a single representative point.

This is a closed-form, pointwise evaluation of Eq. (zdecomp),

    d^loc = sum_i log(1 + kappa * lambda_i) / log(kappa),
    kappa = gamma * N / (2 pi log N),

with the stipulated normalized spectra (both satisfy sum_i lambda_i = p):

    A:  lambda_i = 1                                   (i = 1..p)
    B:  lambda_1 = p - (p - 1) eps,  lambda_{2..p} = eps

No approximation in kappa*eps is made. It is NOT the manifold-integrated
effective dimension (see Caveat 1 of the manuscript).

Usage:  python finite_n_table.py
"""

import numpy as np

P = 20          # number of parameters
GAMMA = 1.0     # effective-dimension gamma
EPS = 1e-3      # suppressed eigenvalue of circuit B
N_VALUES = [100, 500, 2000, 5000]


def kappa(N, gamma=GAMMA):
    return gamma * N / (2.0 * np.pi * np.log(N))


def d_loc(spectrum, N, gamma=GAMMA):
    k = kappa(N, gamma)
    return float(np.sum(np.log1p(k * np.asarray(spectrum))) / np.log(k))


def main():
    spec_a = np.ones(P)
    spec_b = np.full(P, EPS)
    spec_b[0] = P - (P - 1) * EPS
    assert np.isclose(spec_a.sum(), P) and np.isclose(spec_b.sum(), P)

    print(f"p={P}, gamma={GAMMA}, eps={EPS}")
    print(f"{'N':>7} {'kappa':>8} {'d_A^loc':>9} {'d_B^loc':>9} {'kappa*eps':>10}")
    for N in N_VALUES:
        print(f"{N:>7} {kappa(N):>8.1f} {d_loc(spec_a, N):>9.1f} "
              f"{d_loc(spec_b, N):>9.1f} {kappa(N) * EPS:>10.3f}")


if __name__ == "__main__":
    main()
