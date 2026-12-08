"""
robustness_checks.py
====================
Reproduces the numerical robustness checks reported in Sec. 6.3 (Scope),
paragraph "Numerical robustness", of the manuscript.

  1. Fisher-rank stability across tau = 1e-9, 1e-10 (nominal), 1e-11.
  2. Effective-dimension convergence in the number of Monte Carlo parameter
     samples, N_MC in {60, 120, 240, 480}.  The sample sets are NESTED: the
     N_MC-sample estimate uses the first N_MC parameter vectors of the same
     seeded stream (seed = 7).  Hence the N_MC = 480 column equals the
     d_{N,gamma} column of Table 3 / figure4_data.json, and the N_MC = 60
     column equals the values reported in earlier drafts.
  3. Bootstrap Monte Carlo standard error of d_{N,gamma} at N_MC = 480.
  4. Spearman correlations of Sec. 6.2 evaluated with all quantities at
     N_MC = 60 and at N_MC = 480, the within-family depth ordering at both,
     and whether the integer ranks agree between N_MC = 60 and 480.

Usage:
    python robustness_checks.py
Requires expressivity_metrics.py in the same directory.
Output: prints each table and writes robustness_results.txt.
"""

import numpy as np

from expressivity_metrics import (FAMILIES, effective_dimension,
                                  effective_dimension_bootstrap_se,
                                  evaluate, spearman_tie_aware, spectral_ranks)

NQ    = 4          # number of qubits
SEED  = 7          # random seed (matches make_figure4.py)
GAMMA = 1.0        # effective-dimension gamma parameter
N_ED  = 1000       # data-sample budget N for the table
TAUS  = [1e-9, 1e-10, 1e-11]
N_MCS = [60, 120, 240, 480]
GRID  = [1, 2, 3, 4, 6, 8]
FAMS  = ("product", "tfim", "hea")
configs = [(f, L) for f in FAMS for L in GRID]

lines = []
def pr(s=""):
    print(s)
    lines.append(s)

pr("=" * 78)
pr(f"Pre-computing {max(N_MCS)} parameter samples per configuration (seed={SEED})")
pr("=" * 78)
cache = {(f, L): evaluate(FAMILIES[f](NQ, L), n_theta=max(N_MCS), seed=SEED)
         for f, L in configs}
pr("Done.\n")

# ---- CHECK 1 ---------------------------------------------------------
pr("=" * 78)
pr("CHECK 1  Fisher-rank sensitivity to tau  (max over 480 samples)")
pr("  rank_tau(F) = #{lambda_i > tau * max_j lambda_j}")
pr("=" * 78)
pr(f"{'family':10}{'L':>3}{'p':>5}{'FQ: 1e-9':>10}{'1e-10':>7}{'1e-11':>7}"
   f"{'FC: 1e-9':>10}{'1e-10':>7}{'1e-11':>7}  stable?")
any_changed = False
for f, L in configs:
    r = cache[(f, L)]
    rq = [max(spectral_ranks(F, tol=t)["rank"] for F in r["_fq"]) for t in TAUS]
    rc = [max(spectral_ranks(F, tol=t)["rank"] for F in r["_fc"]) for t in TAUS]
    ch = len(set(rq)) > 1 or len(set(rc)) > 1
    any_changed |= ch
    pr(f"{f:10}{L:>3}{r['p']:>5}{rq[0]:>10}{rq[1]:>7}{rq[2]:>7}"
       f"{rc[0]:>10}{rc[1]:>7}{rc[2]:>7}  {'CHANGED' if ch else 'stable'}")
pr()
pr("WARNING: a rank changed — inspect above." if any_changed else
   "All 18 configurations: rank F_Q and rank F_C identical at all three tau.")

# ---- CHECK 2 ---------------------------------------------------------
pr()
pr("=" * 78)
pr(f"CHECK 2  d_(N,gamma) convergence in N_MC (nested prefixes), N={N_ED}, gamma={GAMMA}")
pr("=" * 78)
pr(f"{'family':10}{'L':>3}" + "".join(f"{'N_MC='+str(m):>11}" for m in N_MCS)
   + f"{'|60-480|':>10}{'max step':>10}")
dev60, steps, d_at = {}, {}, {}
for f, L in configs:
    r = cache[(f, L)]
    ds = {m: effective_dimension(r["_fc"][:m], N_ED, GAMMA, p=r["p"]) for m in N_MCS}
    d_at[(f, L)] = ds
    dev60[(f, L)] = abs(ds[60] - ds[480])
    steps[(f, L)] = max(abs(ds[N_MCS[i]] - ds[N_MCS[i+1]]) for i in range(len(N_MCS)-1))
    pr(f"{f:10}{L:>3}" + "".join(f"{ds[m]:>11.2f}" for m in N_MCS)
       + f"{dev60[(f, L)]:>10.2f}{steps[(f, L)]:>10.2f}")
w = max(dev60, key=dev60.get)
pr()
pr(f"Largest |d(60) - d(480)|        : {dev60[w]:.3f}  ({w[0]}, L={w[1]}; "
   f"{100*dev60[w]/d_at[w][480]:.1f}% of the N_MC=480 value)")
pr(f"Mean    |d(60) - d(480)|        : {np.mean(list(dev60.values())):.3f}")
ws = max(steps, key=steps.get)
pr(f"Largest step between successive N_MC: {steps[ws]:.3f}  ({ws[0]}, L={ws[1]})")

# ---- CHECK 3 ---------------------------------------------------------
pr()
pr("=" * 78)
pr(f"CHECK 3  Bootstrap Monte Carlo standard error of d_(N,gamma) at N_MC=480, N={N_ED}")
pr("=" * 78)
se = {}
for f, L in configs:
    r = cache[(f, L)]
    se[(f, L)] = effective_dimension_bootstrap_se(r["_fc"], N_ED, GAMMA,
                                                  p=r["p"], seed=SEED)
    pr(f"{f:10}{L:>3}   d = {d_at[(f, L)][480]:6.2f}  +/- {se[(f, L)]:.2f}")
wse = max(se, key=se.get)
pr(f"\nLargest bootstrap SE: {se[wse]:.3f}  ({wse[0]}, L={wse[1]})")

# ---- CHECK 4 ---------------------------------------------------------
pr()
pr("=" * 78)
pr("CHECK 4  Spearman correlations with d_(N,gamma) over the 18 configurations")
pr("  predictors and d both evaluated from the first N_MC samples;")
pr("  values equal to relative 1e-8 are treated as ties (round-off-independent)")
pr("=" * 78)
pr(f"{'N_MC':>6}{'N':>8}{'entropy rk':>12}{'rank F_C':>11}{'stable rk':>11}")
for m in (60, 480):
    pred = {}
    for f, L in configs:
        fc = cache[(f, L)]["_fc"][:m]
        sr = [spectral_ranks(F) for F in fc]
        pred[(f, L)] = (np.mean([x["entropy_rank"] for x in sr]),
                        max(x["rank"] for x in sr),
                        np.mean([x["stable_rank"] for x in sr]))
    for N in (500, 5000, 50000):
        d = [effective_dimension(cache[c]["_fc"][:m], N, GAMMA, p=cache[c]["p"])
             for c in configs]
        rho = [spearman_tie_aware([pred[c][k] for c in configs], d) for k in range(3)]
        pr(f"{m:>6}{N:>8}{rho[0]:>+12.3f}{rho[1]:>+11.3f}{rho[2]:>+11.3f}")
mono = all(np.all(np.diff([d_at[(f, L)][480] for L in GRID]) > 0) for f in FAMS)
pr(f"\nd_(N,gamma)(N={N_ED}, N_MC=480) increases with L in every family: {mono}")
mono60 = all(np.all(np.diff([d_at[(f, L)][60] for L in GRID]) > 0) for f in FAMS)
pr(f"d_(N,gamma)(N={N_ED}, N_MC=60)  increases with L in every family: {mono60}")

# Integer Fisher ranks (nominal tau) from the first 60 vs all 480 samples.
rank_diff = []
for f, L in configs:
    r = cache[(f, L)]
    for key, lab in (("_fq", "rank F_Q"), ("_fc", "rank F_C")):
        r60 = max(spectral_ranks(F)["rank"] for F in r[key][:60])
        r480 = max(spectral_ranks(F)["rank"] for F in r[key])
        if r60 != r480:
            rank_diff.append(f"{f} L={L} {lab}: {r60} (60) vs {r480} (480)")
pr("Integer ranks rank F_Q, rank F_C identical at N_MC=60 and 480 in all "
   f"18 configurations: {not rank_diff}")
for line in rank_diff:
    pr("  differs: " + line)

with open("robustness_results.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\nResults also written to robustness_results.txt")
