"""
verify_reproduction.py
======================
Compare a freshly generated figure4_data.json against the archived one.

Integer quantities (p, dim g, dim O_x, rank F_Q, rank F_C) must match exactly.
Floating-point quantities (stable/entropy ranks, d_{N,gamma}, bootstrap SE)
are compared with a relative tolerance, because results can differ at the
level of floating-point round-off across NumPy/SciPy/BLAS versions.

Usage:
    python verify_reproduction.py ARCHIVED.json FRESH.json [--rtol 1e-8]
Exit status 0 if everything agrees, 1 otherwise.
"""

import argparse
import json
import sys

INT_KEYS = ("p", "dim_g", "dim_orbit", "rank_FQ", "rank_FC", "n", "L", "n_mc")
FLOAT_KEYS = ("stable_rank_FC", "entropy_rank_FC")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archived")
    ap.add_argument("fresh")
    ap.add_argument("--rtol", type=float, default=1e-8)
    ap.add_argument("--atol", type=float, default=1e-12)
    a = ap.parse_args()

    ref = json.load(open(a.archived))
    new = json.load(open(a.fresh))
    if len(ref) != len(new):
        print(f"FAIL: {len(ref)} archived rows vs {len(new)} fresh rows")
        return 1

    n_int_bad, worst_rel, worst_where = 0, 0.0, None

    def cmp_float(x, y, where):
        nonlocal worst_rel, worst_where
        diff = abs(x - y)
        rel = diff / max(abs(x), a.atol)
        if diff > a.atol and rel > worst_rel:
            worst_rel, worst_where = rel, where

    for r, s in zip(ref, new):
        tag = f"{r['family']} L={r['L']}"
        if r["family"] != s["family"]:
            print(f"FAIL: row order differs at {tag}")
            return 1
        for k in INT_KEYS:
            if r[k] != s[k]:
                n_int_bad += 1
                print(f"INT MISMATCH {tag} {k}: {r[k]} vs {s[k]}")
        for k in FLOAT_KEYS:
            cmp_float(r[k], s[k], f"{tag} {k}")
        # Bootstrap SE is ~1e-15 for the product family; compare absolutely.
        if abs(r["d_N1000_bootstrap_se"] - s["d_N1000_bootstrap_se"]) > 1e-6:
            cmp_float(r["d_N1000_bootstrap_se"], s["d_N1000_bootstrap_se"],
                      f"{tag} d_N1000_bootstrap_se")
        for N, v in r["d_N"].items():
            cmp_float(v, s["d_N"][N], f"{tag} d_N[{N}]")

    print(f"rows compared:            {len(ref)}")
    print(f"integer mismatches:       {n_int_bad}")
    print(f"worst relative deviation: {worst_rel:.3e}"
          + (f"  ({worst_where})" if worst_where else ""))
    ok = n_int_bad == 0 and worst_rel <= a.rtol
    print("RESULT:", "AGREE" if ok else "DISAGREE",
          f"(rtol={a.rtol:g})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
