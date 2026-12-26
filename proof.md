# Proof Notes: Exact Bounds, Mixing Barriers, and Certified Cluster Brackets for 2D Hubbard Block H2 (Periodic 16×16)

**Problem:** PC-4354 (*Thermodynamic d-wave pairing and stripe order in the pure square-lattice Hubbard model*), block **H2** (*"Can a paired state match the stripe on 16×16?"*).

**Model:** Periodic square lattice $\Lambda = \mathbb{Z}_{16}^2$ ($L = 16$, $N = L^2 = 256$ sites), nearest-neighbor hopping $t = 1$, $t' = 0$, on-site repulsion $U = 8$, fixed particle numbers $N_\uparrow = N_\downarrow = 112$ ($N_e = 224$, density $n = 7/8$, hole doping $\delta = 1/8$):
$$H = -t \sum_{\langle x, y \rangle, \sigma \in \{\uparrow,\downarrow\}} \left(c_{x\sigma}^\dagger c_{y\sigma} + c_{y\sigma}^\dagger c_{x\sigma}\right) + U \sum_{x \in \Lambda} n_{x\uparrow} n_{x\downarrow}.$$

**Pair-order observables:**
$$\Delta_x = \frac{1}{4\sqrt{2}} \sum_{e \in \{\pm\hat{x},\pm\hat{y}\}} \eta_e \left(c_{x\uparrow} c_{x+e,\downarrow} - c_{x\downarrow} c_{x+e,\uparrow}\right), \qquad \eta_{\pm\hat{x}} = +1, \; \eta_{\pm\hat{y}} = -1,$$
$$P_{16} = \frac{1}{N^2} \sum_{x,y \in \Lambda} \langle \Delta_x^\dagger \Delta_y \rangle, \qquad C_p(r) = \frac{1}{N} \sum_{x \in \Lambda} \left(\langle \Delta_x^\dagger \Delta_{x+r} \rangle - \mathcal{N}_{x,x+r}\right), \qquad Q_{16} = \frac{1}{\mathcal{M}} \sum_{|r|_{\mathrm{PBC}} \ge 4\sqrt{2}} C_p(r),$$
where $\mathcal{N}_{x,y}$ is the disconnected normal-state Wick contraction built exclusively from the one-body reduced density matrices $G_{ij}^\sigma = \langle c_{i\sigma}^\dagger c_{j\sigma} \rangle$:
$$\mathcal{N}_{x,y} = \frac{1}{32} \sum_{e, e'} \eta_e \eta_{e'} \left( G^\uparrow_{x,y} G^\downarrow_{x+e,y+e'} + G^\downarrow_{x,y} G^\uparrow_{x+e,y+e'} + G^\uparrow_{x,y+e'} G^\downarrow_{x+e,y} + G^\downarrow_{x,y+e'} G^\uparrow_{x+e,y} \right).$$
Notice that the sign in the two cross terms is $+1$ and there are no Kronecker-delta contact corrections even at $x = y$, because operators of opposite spin anticommute past one another only in pairs (verified numerically to $< 10^{-13}$ on the full 256-dimensional Fock space of the $2\times 2$ lattice in `src/verify_identities.py`).

**Honest scope:** This work is a **partial result** for `H2`. It does **not** construct a wave function on periodic $16\times 16$ with $E + 3\sigma < -0.7601$ and $Q_{16} - 3\sigma \ge 0.001$; block `H2` remains open.

---

## Theorem 1 — Exact Periodic 16×16 Pair-Order Geometry, Disconnected Background, and Sharp Unpaired Slater-Determinant Bounds

1. **Exact averaging set.** On $\mathbb{Z}_{16}^2$ with minimum-image distance $d(r, 0)^2 = \min(r_x, 16-r_x)^2 + \min(r_y, 16-r_y)^2$, the maximum distance is $\sqrt{8^2 + 8^2} = 8\sqrt{2}$ ($d^2 = 128$), so $r_{\max} = \frac{1}{2} \cdot 8\sqrt{2} = 4\sqrt{2}$ corresponds to $d^2 \ge 32$. Exact enumeration (`src/exact_theorems.py`) certifies
   $$\mathcal{M} = \bigl|\{r \in \mathbb{Z}_{16}^2 : d(r, 0)^2 \ge 32\}\bigr| = 159, \qquad \frac{\mathcal{M}}{N} = \frac{159}{256}.$$

2. **Slater-determinant null theorem for $Q_{16}$.** For every $S_z$-conserving Slater determinant $|\Phi\rangle$ in the $(N_\uparrow, N_\downarrow) = (112, 112)$ sector (including arbitrarily symmetry-breaking striped or inhomogeneous Hartree–Fock states), Wick's theorem holds identically with zero anomalous contractions ($\langle c_{i\uparrow} c_{j\downarrow}\rangle = 0$). Hence $\langle \Phi | \Delta_x^\dagger \Delta_y | \Phi \rangle = \mathcal{N}_{x,y}(\Phi)$ pointwise for all $(x,y) \in \Lambda^2$, and therefore
   $$Q_{16}(|\Phi\rangle) \equiv 0.$$

3. **Sharp Slater-determinant (and correlated normal-state) ceiling on $P_{16}$.** Let $D_{x, x+e} = \eta_e$ ($D = D^\top$ real symmetric, diagonalized by Fourier modes with eigenvalue $f(k) = 2(\cos k_x - \cos k_y)$). For any state with Hermitian one-body RDMs $0 \le G^\uparrow, G^\downarrow \le I$ and $\operatorname{Tr} G^\uparrow = \operatorname{Tr} G^\downarrow = 112$, all four terms in $\sum_{x,y}\mathcal{N}_{x,y}$ collapse by trace transposition and $D^\top = D$ to the single trace $\operatorname{Tr}\bigl(G^\uparrow D (G^\downarrow)^\top D\bigr)$:
   $$P_{16}^{\mathrm{norm}}(G^\uparrow, G^\downarrow) := \frac{1}{N^2}\sum_{x,y}\mathcal{N}_{x,y} = \frac{1}{8 N^2}\operatorname{Tr}\bigl(G^\uparrow D (G^\downarrow)^\top D\bigr).$$
   Since $0 \le (G^\downarrow)^\top \le I$ and $D = D^\top$, Loewner positivity gives $0 \le D (G^\downarrow)^\top D \le D^2$. Because $G^\uparrow \ge 0$, Ky Fan's eigenvalue inequality yields
   $$P_{16}^{\mathrm{norm}}(G^\uparrow, G^\downarrow) \le \frac{1}{8 N^2}\operatorname{Tr}\bigl(G^\uparrow D^2\bigr) \le \frac{1}{8 N^2}\sum_{k \in S_{112}^{\max}} f(k)^2 = \frac{1}{2 L^4} \sum_{k \in S_{112}^{\max}} (\cos k_x - \cos k_y)^2.$$
   Equality is attained when $G^\uparrow = G^\downarrow = \sum_{k \in S_{112}^{\max}} |k\rangle\langle k|$ (note $S_{112}^{\max}$ is closed under $k \mapsto -k$ since $f(-k)^2 = f(k)^2$; the 112th value has a 16-fold tie at symmetry orbit $\{(1,4)\}$ with 14 modes included and 2 excluded, which we verify explicitly keeps the real-space projector real and inversion-closed). Certified in 90-dps Arb (`python-flint`):
   $$P_{16}^{\mathrm{norm}} \le 0.0017422487\ldots \quad (\text{strict UB } 0.0017422487).$$
   This 3-line proof covers **both** every $S_z$-conserving Slater determinant **and** the disconnected background average of every correlated 224-electron state! (Checked numerically on 100 random non-translation-invariant $4\times 4$ Slater determinants with $G^\uparrow \neq G^\downarrow$ in `src/verify_identities.py`.)

4. **Pointwise bound on $|\mathcal{N}_{x,y}|$.** Since $\|G^\sigma\|_{\mathrm{op}} \le 1$ and $\|D e_x\|_2 = \sqrt{\sum_e \eta_e^2} = 2$, Cauchy–Schwarz gives $|(D G^\sigma D^\top)_{x,y}| \le 4$ and $|(G^\sigma D^\top)_{x,y}|, |(D G^\sigma)_{x,y}| \le 2$. Hence $|\mathcal{N}_{x,y}| \le (4 + 4 + 4 + 4)/32 = 1/2$ for every state and every pair $(x,y) \in \Lambda^2$.

5. **Free Fermi sea on periodic $16\times 16$.** With $N_\uparrow = N_\downarrow = 112$, the dispersion $\varepsilon_k = -2(\cos k_x + \cos k_y)$ has 109 strictly occupied momenta below the Fermi energy $e_F = -2(1 + \cos\frac{7\pi}{8}) \approx -0.152241$, and a 4-fold degenerate open shell at $k \in \{(0, \pm 7\pi/8), (\pm 7\pi/8, 0)\}$ requiring 3 electrons per spin. Certified 90-dps Arb values:
   - $E_{\mathrm{kin}}^{\mathrm{FS}}/N = -1.60969452$, $E^{\mathrm{FS}}(U=8)/N = -0.07844452$.
   - $P_{16}^{\mathrm{FS}} = 0.00070646$ (identical 3 shell modes for $\uparrow,\downarrow$), $0.00073470$ (opposite unpaired mode), $0.00071352$ (equal-weight independent shell average).

6. **Energy-free density-only ceilings.** Writing $D_{\mathrm{tot}} = \sum_x \Delta_x = \frac{1}{\sqrt{2}}\sum_k (\cos k_x - \cos k_y) c_{k\uparrow} c_{-k,\downarrow}$ and $p_k = \|c_{k\uparrow} c_{-k,\downarrow}\psi\| = \sqrt{\langle n_{k\uparrow} n_{-k,\downarrow}\rangle} \in [0, 1]$ with $\sum_k p_k^2 \le 112$, Cauchy–Schwarz gives $P_{16} \le \frac{1}{2L^4}(\sum_k f_k^2)(\sum_k p_k^2) = 7/32 = 0.21875$, and Fenchel-dual KKT optimization (`t = 33/50`) sharpens this to $P_{16} \le 0.21408100$ ($A = 2\sqrt{P_{16}} \le 0.925378$). For the 1-RDM anomalous order amplitude $A = 2|\langle \Delta_0\rangle| \le \frac{\sqrt{2}}{N}\sum_k |\cos k_x - \cos k_y|\sqrt{n_k(1-n_k)}$, uniform $n_k = 7/16$ gives $0.565066$ (and unconstrained $n_k = 1/2$ gives $0.569533$ on $16\times 16$, approaching the continuum value $\frac{8}{\sqrt{2}\pi^2} \approx 0.57315$).

---

## Theorem 2 — Exact Grand-Canonical BCS Factorization and Non-Eigenstate Energy Bounds

For any grand-canonical BCS or BdG state $|\Psi_{\mathrm{BdG}}\rangle$, Wick's theorem gives the exact identity
$$C_p(x, y) = \langle \Delta_x^\dagger \Delta_y \rangle - \mathcal{N}_{x,y} = \langle \Delta_x^\dagger \rangle \langle \Delta_y \rangle$$
(verified to $< 10^{-13}$ on exact $2\times 2$ Fock space in `src/verify_identities.py`). In particular, for translation-invariant unprojected $d$-wave BCS, $C_p(r) = |\langle \Delta_0\rangle|^2$ is strictly constant for all $r$, whereas double occupancy stays near $n^2/4 = (7/16)^2 = 0.19140625$, incurring a huge $U = 8$ energy penalty ($E/N \approx 0$ at $U=8$).

For arbitrary **non-eigenstate** fixed-$N$ trial states $|\psi\rangle$ on $16\times 16$ satisfying $E(\psi) \le E_* = -0.7601$, we combine the exact variational bound $E(\psi) = k(\psi) + U d(\psi) \le E_*$ with our certified Anderson lower bounds $e_{\mathrm{LB}}(U)$ from Theorem 4:
- For any $U_{\mathrm{lo}} < 8$: $k(\psi) + U_{\mathrm{lo}} d(\psi) \ge e_{\mathrm{LB}}(U_{\mathrm{lo}})$, which together with $k(\psi) + 8 d(\psi) \le E_*$ implies
  $$d(\psi) \le \frac{E_* - e_{\mathrm{LB}}(U_{\mathrm{lo}})}{8 - U_{\mathrm{lo}}}, \qquad k(\psi) \ge \frac{8\, e_{\mathrm{LB}}(U_{\mathrm{lo}}) - U_{\mathrm{lo}}\, E_*}{8 - U_{\mathrm{lo}}}.$$
- For any $U_{\mathrm{hi}} > 8$: $k(\psi) + U_{\mathrm{hi}} d(\psi) \ge e_{\mathrm{LB}}(U_{\mathrm{hi}})$ implies
  $$d(\psi) \ge \frac{e_{\mathrm{LB}}(U_{\mathrm{hi}}) - E_*}{U_{\mathrm{hi}} - 8}, \qquad k(\psi) \le E_* - 8 d_{\mathrm{lb}}.$$
These hold unconditionally for **every** normalized 224-electron state with $E(\psi) \le -0.7601$, requiring no eigenstate assumption.

---

## Theorem 3 — Exact Two-State Mixing Barrier & Minimum Tunneling Theorem for H2

Let $|\psi_S\rangle$ and $|\psi_P\rangle$ be normalized orthogonal states with energies per site $E_S < E_* < E_P$, pair orders $Q_S < Q_* < Q_P$, off-diagonal energy per site $h = \langle \psi_S | H | \psi_P \rangle / N$, and off-diagonal pair coupling $q = \langle \psi_S | \widehat{Q}_{16} | \psi_P \rangle$. Parameterize any unit superposition by $w_P = \sin^2\theta \in [0, 1]$, $w_S = \cos^2\theta = 1 - w_P$, so $2\sqrt{w_S w_P} = \sin 2\theta$.

1. **Zero-interference ceiling ($h = q = 0$).** Requiring $E = E_S + w_P(E_P - E_S) \le E_*$ forces
   $$w_P \le \frac{E_* - E_S}{E_P - E_S}, \qquad Q_{16} \le Q_S + \frac{E_* - E_S}{E_P - E_S}(Q_P - Q_S).$$
2. **Exact minimum tunneling when $q = 0$.** Reaching $Q_{16} \ge Q_*$ requires $w_P \ge w_{P,\min} = \frac{Q_* - Q_S}{Q_P - Q_S}$. Writing $a = E_S - E_* < 0$, $b = E_P - E_S > 0$, the required tunneling amplitude is $f(w) = (a + bw)/(2\sqrt{w(1-w)})$. Its log-derivative has numerator $bw + a(2w - 1)$, which is linear in $w$, positive at $w_0 = -a/b$ (value $-2a(1 - w_0) > 0$), and positive at $w = 1$ (value $b + a = E_P - E_* > 0$). Hence $f(w)$ is strictly increasing on $[w_0, 1]$, and its exact global minimum on $[w_{P,\min}, 1]$ is attained at $w = w_{P,\min}$:
   $$|h| \ge \frac{E_S + w_{P,\min}(E_P - E_S) - E_*}{2\sqrt{w_{P,\min}(1 - w_{P,\min})}}.$$
3. **General coupling $q \neq 0$.** Partitioning $\theta \in (0, \pi/2)$ into 2,000 exact Arb subintervals and taking monotone bounds $E_{\mathrm{lo}} = E_S + (E_P - E_S)\sin^2\theta_0$ and $Q_{\mathrm{hi}} = Q_S + (Q_P - Q_S)\sin^2\theta_1 + \overline{\sin 2\theta}\, q$ yields a certified lower bound on $|h_{\min}|$ for any $q$ (we certify $q = \sqrt{Q_S Q_P}$ as a conservative scale).

Applying this in 90-dps Arb to Chen et al. (`arXiv:2610.30321v3`, Table S4 and Fig. 3b: $E_S = -0.760115(11)$, $E_P = -0.75878(2)$, $Q_S \approx 0.00014$, $Q_P \approx 0.0013$):
- Energy gap: $E_P - E_S = 0.001335(23)\,t/\text{site}$ ($0.3418\,t$ total on 256 sites).
- Zero-interference ceiling: $w_P \le 0.011236$, $Q_{16} \le 0.000153 \ll 0.001$.
- Nominal minimum tunneling ($q = 0$): $|h| \ge 0.001113\,t/\text{site}$ ($N|h| \ge 0.2849\,t$ total).
- Nominal minimum tunneling ($q = \sqrt{Q_S Q_P}$): $|h| \ge 0.000511\,t/\text{site}$ ($N|h| \ge 0.1307\,t$ total).
- Worst-case $3\sigma$ energy + conservative $Q_S = 0.00020, Q_P = 0.00145$: $|h| \ge 0.000822\,t/\text{site}$ ($q = 0$, $0.2104\,t$ total) and $|h| \ge 0.000334\,t/\text{site}$ ($q = \sqrt{Q_S Q_P}$, $0.0855\,t$ total).

---

## Theorem 4 — Certified Finite-Cluster Anderson Lower Bounds on Periodic $16\times 16$

For the open $2\times 4$ (8-site) subcluster $C$ of $\mathbb{Z}_{16}^2$ with edge weights $\{w_e\}$ satisfying
$$2 w_{v,\mathrm{end}} + 2 w_{v,\mathrm{mid}} + 4 w_{h,\mathrm{end}} + 2 w_{h,\mathrm{mid}} = 16, \qquad w_e > 0,$$
and site-potential shifts $v_a = +v_c$ on the 4 corner sites and $-v_c$ on the 4 inner sites, averaging over all 256 torus translations and both orientations ($2\times 4$ and $4\times 2$) with weight $1/(2|C|) = 1/16$ satisfies the exact operator identity
$$H_{16\times 16} - \mu N = \frac{1}{16} \sum_{r \in \mathbb{Z}_{16}^2} \sum_{o \in \{2\times 4,\, 4\times 2\}} T_r H_C^{(o)}(U, w, v_c, \mu)$$
(verified explicitly on all 256 sites and 512 edges to $< 10^{-13}$ in `src/verify_identities.py`). Consequently, for every $(N_\uparrow, N_\downarrow)$ sector on $\mathbb{Z}_{16}^2$ with $n = (N_\uparrow + N_\downarrow)/256 = 7/8$:
$$e_0(16\times 16, 112, 112; U) \ge \mu \cdot \frac{7}{8} + \frac{1}{8} \min_{0 \le n_\uparrow, n_\downarrow \le 8} \lambda_0\bigl(H_C(n_\uparrow, n_\downarrow; U, w, v_c, \mu)\bigr).$$

**Exact eigenvalue certification:** Particle-hole symmetry $(n_\uparrow, n_\downarrow) \leftrightarrow (8 - n_\uparrow, 8 - n_\downarrow)$ maps $H_C(8-n_\uparrow, 8-n_\downarrow; U, w, v_c, \mu)$ unitarily to $H_C(n_\uparrow, n_\downarrow; U, w, -v_c, -\mu) + U(8 - n_\uparrow - n_\downarrow) - 16\mu$ (verified to $< 10^{-10}$ in `src/verify_identities.py`). Every remaining sector (maximum full dimension $\binom{8}{4}^2 = 4{,}900$) decomposes exactly under the 4-element reflection group $D_2$ into four orthogonal blocks of dimension $\le 1{,}250$. On each block $H_{\mathrm{blk}}$, we shift $A = H_{\mathrm{blk}} - c I$, verify strict positive definiteness via `float64` Cholesky factorization $R^\top R = A + E$, and apply Higham's Theorem 10.3 backward-error bound
$$\|E\|_2 \le \frac{\gamma_{m+1}}{1 - \gamma_{m+1}} \operatorname{Tr}(A), \qquad \gamma_{m+1} = \frac{(m+1)u}{1 - (m+1)u}, \quad u = 2^{-53},$$
plus a conservative construction and orthonormality bound $128 m \epsilon_{\mathrm{mach}}(\|H_{\mathrm{blk}}\|_F + |c|) + 16 \|P^\top P - I\|_F(\|H_{\mathrm{blk}}\|_F + |c|)$ (ensuring the safety margin exceeds $10\times$ the total error bound).

Certified results across $U \in \{6, 7, 7.5, 8, 8.5, 9, 10, 12\}$ are stored in `data/cluster_lb.json` and independently re-certified by `src/verify.py`:
- At $U = 8$: $e_0(16\times 16, 112, 112) \ge -1.06604509$ (limiting sector `[3, 3]`, max $D_2$ block dim `1252`, max backward error bound `2.44e-8`, safety margin `5e-6`).
- Non-eigenstate brackets for **every** 224-electron state with $E \le -0.7601$:
  - From the $2\times 4$ cluster curve alone: $d(\psi) \in [0, 0.216804]$ ($U_{\mathrm{lo}} = 6$) and $k(\psi) \in [-2.494531, -0.760100]$.
  - Sharpened using the exact non-interacting $16\times 16$ kinetic floor $k(\psi) \ge e_0(U=0, 16\times 16, 112, 112) = -1.60969452$ (Theorem 1(5)):
    $$d(\psi) \in [0, 0.106199], \qquad k(\psi) \in [-1.609695, -0.760100].$$
- We also ran an exploratory open $3\times 3$ (9-site, 12-edge) $C_{4v}$-split Cholesky+Higham Anderson certificate (`src/cluster_3x3_lb.py`) at $U = 8$, obtaining $e_0 \ge -1.01663763$ (`sec=[4, 4]`, `max_blk=3960`, `bwd=2.44e-7`; `0.0494t` tighter than $2\times 4$). Because the full multi-$U$ $3\times 3$ sweep exceeded its 6-minute Slurm cap before saving JSON, only the fully committed and re-verified $2\times 4$ curve (`data/cluster_lb.json`) is included in `verify.sh` and `SUMMARY_JSON`.

### Note on Far-Distance Normal-State Background and $y$-Averaging

Exact evaluation of $\mathcal{N}_{0,r}$ on periodic $16\times 16$ (`data/n0_shell_analysis.json`) reveals a sharp finite-size effect: for the free Fermi sea, $\mathcal{N}_0(8,8) = +1.298\times 10^{-3} > 0.001$ (exceeding the entire `H2` pair-order target at the antipodal separation!), even though its average over all $\mathcal{M} = 159$ vectors with $d^2 \ge 32$ is $\mathcal{N}_{16}^{\mathrm{FS}} = +9.845\times 10^{-5}$. For `SD-Pmax` (inversion-closed tie-breaking on orbit `{(1,4)}`), $P_{16} = 0.0017422487$, $\mathcal{N}_{16} = +5.981\times 10^{-5}$, and $\mathcal{N}_0(8,8) = +4.011\times 10^{-4}$.

For the filled vertical stripe (`UHF-Stripe-8-16-bond`), our VMC sampler stores the translation-averaged Green's function $G^\sigma(x_0, r)$ indexed by $x_0 \in \{0,\ldots,15\}$ (exact spin period 16) and averaged over $y$. At $r = (0,0)$, $y$-averaging washes out the $(-1)^y$ AFM stagger, yielding $\mathcal{N}_0^{\mathrm{y\text{-}avg}}(0,0) = 0.046039$ (exact from `Pup, Pdn`) vs. `0.046034` (VMC, `0.012%` match), whereas the site-resolved exact value is `0.082880`. At all long distances $|r| \ge 4\sqrt{2}$, both agree at $O(10^{-8})$ (`exact 6.26e-8` vs. `VMC 2.59e-8`, yielding $Q_{16} = +0.000000(0)$).
