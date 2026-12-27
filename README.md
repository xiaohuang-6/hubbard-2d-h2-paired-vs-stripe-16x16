# 2D Hubbard Model (`PC-4354`) — Block H2: Exact Normal-State Ceilings, Revised Superposition Analysis, Certified 2×4 Bounds & Equal-Effort 16×16 VMC Ladder

This repository is a **partial result** for OpenRSI Physics Commons problem **PC-4354**, block **H2** (*"Can a paired state match the stripe on 16×16?"*, periodic $16\times 16$ square lattice, $t = 1, t' = 0, U = 8, N_\uparrow = N_\downarrow = 112, n = 7/8$). It does **not** construct a wave function satisfying $E + 3\sigma < -0.7601$ and $Q_{16} - 3\sigma \ge 0.001$; block **H2** remains open.

## Certified Highlights

1. **Theorem 1 — Exact $16\times 16$ pair-order geometry & normal-state ceilings (90-dps Arb, `src/exact_theorems.py`).**
   - Minimum-image averaging set for $|r|_{\mathrm{PBC}} \ge 4\sqrt{2}$ ($d^2 \ge 32$): $\mathcal{M} = 159$ vectors ($\mathcal{M}/N = 159/256$).
   - **Slater-determinant null theorem:** $Q_{16}(|\Phi\rangle) \equiv 0$ identically for every $S_z$-conserving Slater determinant.
   - **3-line Ky Fan / Loewner normal-state ceiling:** $P_{16}^{\mathrm{norm}}(G^\uparrow, G^\downarrow) = \frac{1}{8N^2}\operatorname{Tr}(G^\uparrow D (G^\downarrow)^\top D) \le 0.0017422487$ for *every* 224-electron state (even correlated), attained by inversion-closed `SD-Pmax` (16-fold tie at orbit `{(1,4)}`).
   - **Free Fermi sea (`FS`):** 109 strictly occupied modes + 3 electrons in the 4-fold open shell `{(0, ±7π/8), (±7π/8, 0)}`; $E_{\mathrm{kin}}/N = -1.60969452$, $P_{16} = 0.00071352$ (shell-avg), $\mathcal{N}_{16} = +9.845\times 10^{-5}$, and antipodal peak $\mathcal{N}_0(8,8) = +1.298\times 10^{-3} > 0.001$ (proving background subtraction is essential!).
   - **Energy-free density ceilings:** fixed-$N$ $P_{16} \le 7/32 = 0.21875$ (Cauchy–Schwarz) / $0.21408100$ (KKT, $t = 33/50$); 1-RDM anomalous amplitude $A \le 0.565066$ at $n_k = 7/16$ ($0.569533$ max on $16\times 16$).
2. **Theorem 2 — Grand-canonical BCS factorization & elementary pairing-cost accounting.** Exact factorization $C_p(x,y) = \langle \Delta_x^\dagger\rangle\langle\Delta_y\rangle$ (verified to $1.4\times 10^{-17}$ on exact $2\times 2$ Fock space). In our own data, unprojected `BCS-GC` at $Q_{16} = 0.001300$ ($E/N = -0.077404$) costs only **`+0.001041 t/site`** (purely kinetic) relative to the free Fermi sea ($E/N = -0.078445$); both share the uncorrelated $U d = 1.53125\,t/\text{site}$, so the `+0.510 t/site` gap to `UHF-Stripe-8-16-bond` (`-0.587631`) is the mean-field gap to the Hartree–Fock stripe, **not** a cost of pairing.
3. **Theorem 3 (Revised) — Nonlinearity of $Q_{16}$ in superpositions & conditional zero-cross-term barrier (90-dps Arb).** Because the subtracted background $\mathcal{N}_{16}(G)$ is **quadratic** in the 1-RDM $G$, $Q_{16}(\alpha|\psi_S\rangle + \beta|\psi_P\rangle)$ picks up $+w_S w_P \mathcal{N}_{16}(G_S - G_P)$ even when $\langle\psi_S|\psi_P\rangle = 0$, $h = 0$, $G_{SP} = 0$, and $p_{SP} = 0$ (verified on exact $2\times 2$ Fock space with $\mathcal{N} = +0.25$ and an explicit $16\times 16$ orthogonal pair with $Q_S = 0 < Q_P$ and $\mathcal{N}_{16}(G_S - G_P) = +0.00253430$), plus one-body cross terms when $G_{SP} \neq 0$. All original uncorrected numbers (`0.000153`, `0.001113`, `0.2849t`, `0.000822`, and `q = sqrt(Q_S Q_P)` values `0.000511`, `0.000334`) are **withdrawn**. In 90-dps Arb we certify the universal bound $|\mathcal{N}_{16}(G_S - G_P)| \le B_* = (3\sqrt{14}+8)/5088 < 0.0037784930$. Conditionally *if* $\langle\psi_S|\psi_P\rangle = 0$, $G_{SP} = 0$, and $p_{SP} = 0$ (for Chen et al. `arXiv:2610.30321v3`, **orthogonality, cross terms, and 1-RDMs are NOT known**):
   - $h = 0$: $w_P \le 0.011236$, $Q_{16} \le 0.000195$ (nominal); $w_P \le 0.036697$, $Q_{16} \le 0.000379$ ($3\sigma$ energy + conservative $Q_S = 0.00020, Q_P = 0.00145$).
   - $h \neq 0$ (only Hubbard density-density coupling survives when $G_{SP} = 0$): $|h| \ge 0.000322\,t/\text{site}$ ($0.0824\,t$ total, nominal); $|h| \ge 0.000249\,t/\text{site}$ ($0.0637\,t$ total, $3\sigma$ + conservative $Q$).
4. **Theorem 4 — Certified $2\times 4$ Anderson lower bounds (`data/cluster_lb.json`).** Exact $D_2$-block + particle-hole + `float64` Cholesky + Higham Theorem 10.3 certified lower bounds across $U \in \{6, 7, 7.5, 8, 8.5, 9, 10, 12\}$:
   - At $U = 8$: $e_0(16\times 16, 112, 112) \ge -1.06604509$ (`bwd <= 2.44e-8`, `safety = 5e-6`), far below $-0.7601$ (and below OpenRSI's infinite-lattice Lean bound $-0.813065$).
   - **No new $(d, k)$ constraints beyond elementary facts:** $d \le 0.106199$ is identically $(-0.7601 + 1.60969452)/8$ from the free-fermion kinetic floor and $d \ge 0$ (giving $k \in [-1.609695, -0.760100]$). The $2\times 4$ cluster-only brackets ($d \in [0, 0.216804]$, $k \in [-2.494531, -0.760100]$) are strictly weaker and are not presented as new constraints on `H2`.
   - Exploratory $3\times 3$ $C_{4v}$-split run at $U = 8$ gave $e_0 \ge -1.01663763$ (`0.0494t` tighter; not part of `verify.sh` JSON suite — see `proof.md`).
5. **Exact $16\times 16$ HF/BCS & unified fixed-weight C++17+OpenMP VMC ladder (`src/vmc_hubbard16.cpp`).**
   - Exact UHF reproduces Zaanen–Gunnarsson ordering at $U=8$: diagonal stripe (`-0.601490`) < Néel AFM (`-0.597162`) < bond-centered vertical filled stripe (`-0.587631`) < site-centered (`-0.587091`) < half-filled stripe (`-0.574647`) < PM (`-0.077613`).
   - Zero-bias VMC check (`UHF-Stripe-Check`): $E/N = -0.587499(643)$ (`+0.20σ`), `var/N = 0.63907` (`+0.81σ`), $P_{16} = 0.000764(19)$, $Q_{16} = +0.000000(0)$, $M_{\mathrm{str}}^{2*} = 0.03749$ (exact `0.03754`).
   - Equal-effort, two-level, fixed-weight fresh-seed `16×16` comparison (same 3-mode basis `[f_stripe, f_dBCS, f_coex]` & 75 parameters at `L2`):

| Level / Method | State | $E/N$ (SE) | $\sigma^2/N$ | $P_{16}$ | $Q_{16}$ (SE) | $M_{\mathrm{str}}^{2*}$ | $N(\pi/4,0)$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Exact UHF | Filled stripe (bond) | `-0.587631` | `0.63017` | `0.000750` | `0.000000` | `0.03754` | `2.68` |
| Exact GC-BCS | `Q_16 = 0.0013` match | `-0.077404` | — | `0.001992` | `0.001300` | — | — |
| VMC `L1` (6p) | `dBCS` | `-0.686873(491)` | `0.49502` | `0.009197` | `+0.008430(87)` | `0.00692` | `0.12` |
| VMC `L1` (6p) | `Stripe` | `-0.674899(445)` | `0.23257` | `0.000718` | `+0.000000(0)` | `0.03128` | `2.12` |
| VMC `L1` (6p) | `Coex` | `-0.673512(500)` | `0.29369` | `0.008634` | `+0.007954(94)` | `0.02481` | `0.28` |
| VMC `L2` (75p) | `dBCS` | `-0.698063(499)` | `0.42899` | `0.005576` | `+0.004658(68)` | `0.00691` | `0.09` |
| VMC `L2` (75p) | `Coex` | `-0.690870(467)` | `0.28384` | `0.006017` | `+0.005126(78)` | `0.02154` | `0.29` |
| VMC `L2` (75p) | `Stripe` | `-0.679753(779)` | `0.26922` | `0.000734` | `+0.000001(4)` | `0.02946` | `1.77` |
| Published `16×16` | `NN-GPEPS (Nv=4)` (`2610.30321v3`) | `-0.760115(11)` | `0.01287` | — | `~0.00014` | — | — |
| Published `16×16` | `BCS backflow` (`2610.30321v3`) | `-0.75878(2)` | `0.0255` | — | `~0.0013` | — | — |
| Published `16×16` | `VPQMC` (`2612.03996`) | `-0.75939(11)` | — | — | — | — | — |
| Published `16×16` | `MR-nVAFQMC` (`2611.16430`) | `-0.7589(19)` | — | — | — | — | — |

At low variational expressivity (`L1`/`L2` `G+J+DH+SzSz`), `dBCS` beats `Stripe` by `0.0120t` (`L1`) and `0.0183t` (`L2`), yet `Stripe` already shows the `1.6–2.1×` lower variance seen in `NN-GPEPS` vs. `BCS backflow` (`2.0×`). All three `L2` branches ended with small displacements of the pairing-basis weights (`|Δθ_b| <= 0.0054`: max `0.00260` for `dBCS`, `0.00540` for `Stripe`, `0.00307` for `Coex`), which under regularized, step-limited local SR (`shift >= 0.02`, `lr = 0.06`, `max_step = 0.08`) with unit-norm anchoring does **not** confirm separate energy basins or the conditional regime of Theorem 3.

## Reproducibility

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
python3 tests/test_tamper.py
python3 tests/check_hygiene.py
```

Requires Python 3 (`numpy`, `scipy`, `python-flint`) and `g++` with C++17 and OpenMP. Two consecutive runs of `verify.sh` and a fresh remote clean-clone replay are byte-identical to `check_output.txt`. `TAMPER_TESTS_REJECTED=17/17`, `PYC_COUNT=0`, `LEAK_HITS=0`, `UNBALANCED_MD=0`.

## Files

- `proof.md` — Self-contained derivations of Theorems 1–4 and finite-size `N_0(r)` notes
- `log.md` — Chronological log of all 18 caught issues (including revision-1 fixes) and verification checks
- `src/exact_theorems.py` — 90-dps Arb verifier for Theorem 1, Theorem 2 notes, and revised conditional Theorem 3
- `src/verify_identities.py` — Exact Fock-space Wick, variance, nonlinear $Q_{16}$ identity & counterexamples, majorization, tiling, PH, and conditional mixing checks
- `src/cluster_lower_bound.py` — Certified $2\times 4$ $D_2$+Cholesky+Higham Anderson lower bound
- `src/cluster_3x3_lb.py` — Exploratory $3\times 3$ $C_{4v}$+Cholesky+Higham script
- `src/exact_hf_bcs.py` — Exact $16\times 16$ FS, `SD-Pmax`, UHF, and grand-canonical BCS/BdG baselines
- `src/vmc_hubbard16.cpp` — Self-contained C++17+OpenMP fixed-$N$ VMC + SR solver (`-ffp-contract=off`)
- `src/prepare_vmc_inputs.py`, `src/analyze_benchmarks.py`, `src/verify.py`, `src/make_manifest.py`
- `data/` — Certified JSONs, fixed VMC weights (`data/weights/`), fresh-seed sample JSONs (`data/samples/`), and model files (`data/models/`)
- `tests/test_tamper.py` (17 tamper tests), `tests/check_hygiene.py` (leak/pyc/LaTeX check)
- `trace/events.jsonl` — Chronological agent trajectory summary
- `manifest.json`, `check_output.txt`, `verify.sh`, `LICENSE`
