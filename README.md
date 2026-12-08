# QNN operational expressivity: numerical companion code

Code and data accompanying the Perspective

> I. Bashir, B. K. Behera, M. Ibrahim, G. Sergioli, R. Giuntini,
> *Perspective: From Geometric Capacity to Operational Capability — Rethinking
> Expressivity Metrics for Quantum Neural Networks* (2026, manuscript in
> preparation; not yet submitted).

Repository: <https://github.com/IqraB002/qnn-operational-expressivity>

The scripts reproduce every numerical result in the manuscript: Table 1
(closed form), Table 3 and Fig. 4 (Sec. 6), and the robustness checks of
Sec. 6.3. All computations are exact state-vector calculations with analytic
parameter derivatives on n = 4 qubits. There is no shot noise and no hardware.

## What is computed

For three ansatz families (product, TFIM chain, hardware-efficient) at depths
L ∈ {1, 2, 3, 4, 6, 8}, each level of the hierarchy

    rank F_C ≤ rank F_Q ≤ dim O_x ≤ dim g

is evaluated, together with the finite-sample effective dimension
d_{N,γ}. The effective dimension is a separate, scale-dependent statistic, not
a level of the hierarchy, and it can exceed rank F_C at finite N.

| Quantity | How it is computed (`expressivity_metrics.py`) |
|---|---|
| dim g | Closure of the Pauli generators under commutation (`dla_closure`) |
| dim O_x | Rank of the map g → T_ρ O, for ρ = \|0⟩⟨0\|^⊗4 (`orbit_dimension`, tol 1e-9) |
| F_Q | Pure-state QFIM, 4 Re[⟨∂ᵢψ\|∂ⱼψ⟩ − ⟨∂ᵢψ\|ψ⟩⟨ψ\|∂ⱼψ⟩] (`qfim_pure`) |
| F_C | Classical Fisher information of a computational-basis measurement (`cfim_computational`) |
| rank F | #{λᵢ > τ·λ_max}, τ = 1e-10 relative (`spectral_ranks`); the reported rank is the maximum over sampled θ |
| d_{N,γ} | Manifold-integrated effective dimension, Monte Carlo over N_MC = 480 θ ~ U[0, 2π)^p, γ = 1 (`effective_dimension`) |

Fixed settings: n = 4, input |0000⟩, seed 7, N_MC = 480, γ = 1, sample budgets
N ∈ {50, …, 10⁵} (11 values).

## Files and what they reproduce

| File | Reproduces | Output |
|---|---|---|
| `expressivity_metrics.py` | Library: ansatz families, DLA, orbit dimension, QFIM/CFIM, ranks, effective dimension | (imported) |
| `make_figure4.py` | Table 3, Fig. 4, Spearman predictor comparison (Sec. 6.2), measurement-bound check | `figure4_data.json`, `fig4_phase_diagram.pdf/.png` |
| `robustness_checks.py` | Sec. 6.3 (paragraph "Numerical robustness"): τ-stability of ranks, N_MC convergence, bootstrap SE, Spearman correlations and integer ranks at N_MC = 60 vs 480 | `robustness_results.txt` |
| `finite_n_table.py` | Table 1 (Sec. 4.1): closed-form local effective dimension of the stipulated spectra A and B | stdout |
| `results/` | Archived outputs used in the manuscript (must be present for `--plot-only` and `verify_reproduction.py`) | — |

`finite_n_table.py` evaluates two **stipulated** Fisher spectra at a single
representative point (an isotropic one and a heavy-tailed one). It does not
simulate a circuit. Circuits A and B there are unrelated to the three ansatz
families above.

## Reproducing

```bash
git clone https://github.com/IqraB002/qnn-operational-expressivity.git
cd qnn-operational-expressivity
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt

python finite_n_table.py          # Table 1, < 1 s
python make_figure4.py            # Table 3 + Fig. 4, full sweep
python robustness_checks.py       # Sec. 6.3
```

To redraw Fig. 4 without recomputing (seconds instead of minutes):

```bash
python make_figure4.py --plot-only                         # works in a fresh clone
python make_figure4.py --plot-only --data path/to/figure4_data.json
```

Without `--data`, `--plot-only` reads `./figure4_data.json` if a full run has
produced one in the current directory, and otherwise the archived
`results/figure4_data.json`. It prints which file it loaded. Only the plot is
regenerated; the numbers come unchanged from the data file.

Scripts write their outputs to the current directory. To compare a fresh run
against the archived results:

```bash
python verify_reproduction.py results/figure4_data.json figure4_data.json
```

Measured runtimes on a 2-core cloud VM, no GPU, both scripts running at once:
`make_figure4.py` ≈ 5 min, `robustness_checks.py` ≈ 5 min,
`finite_n_table.py` < 1 s.

## Reproducibility status

Checked on 8 Dec 2026 from a fresh download of this repository (unpacked into
an empty folder, new virtual environment built from `requirements.txt`):

- `make_figure4.py` (full sweep, about 5 min): `verify_reproduction.py` reports
  agreement with `results/figure4_data.json` in all 18 configurations. Integer
  quantities match exactly, and floats agree to within round-off: the largest
  difference is about 1e-15, in the stable ranks. All 18 rows of Table 3, and
  every value quoted in the Fig. 4 caption, match.
- `robustness_checks.py` (about 5 min): the output is identical under NumPy
  2.5.5 and NumPy 2.5.3, matches `results/robustness_results.txt` exactly, and
  matches every number quoted in Sec. 6.2, Sec. 6.3 and the Table 3 caption.
- `make_figure4.py --plot-only` (seconds, Matplotlib 3.10.9): the redrawn
  Fig. 4 is pixel-identical to the figure in the manuscript.
- `finite_n_table.py`: reproduces all four rows of Table 1.

**Rank correlations and ties.** Several configurations have exactly the same
stable rank (for example, 4 for every product-family depth). In floating point
these values differ by about 1e-16, and the sign of that difference depends on
the NumPy/BLAS build. A plain Spearman correlation would rank that noise and
shift the stable-rank correlation by up to 0.04 between machines. Both scripts
therefore treat values equal to relative precision 1e-8 as ties
(`spearman_tie_aware` in `expressivity_metrics.py`). The result does not change
for any tolerance between 1e-9 and 1e-4, and it is identical across the NumPy
versions tested (2.2.6, 2.5.3, 2.5.5).

`verify_reproduction.py` checks integer quantities exactly and floats to
`rtol = 1e-8`.

## Requirements

Python ≥ 3.10, NumPy, SciPy, Matplotlib (see `requirements.txt`). Tested
versions are listed in `requirements.txt`.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT; see `LICENSE`.
