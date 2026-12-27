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

## Theorem 2 — Exact Grand-Canonical BCS Factorization and Elementary vs. Cluster-Only $(d, k)$ Bounds

For any grand-canonical BCS or BdG state $|\Psi_{\mathrm{BdG}}\rangle$, Wick's theorem gives the exact identity
$$C_p(x, y) = \langle \Delta_x^\dagger \Delta_y \rangle - \mathcal{N}_{x,y} = \langle \Delta_x^\dagger \rangle \langle \Delta_y \rangle$$
(verified to $< 10^{-13}$ on exact $2\times 2$ Fock space in `src/verify_identities.py`). In particular, for translation-invariant unprojected $d$-wave BCS, $C_p(r) = |\langle \Delta_0\rangle|^2$ is strictly constant for all $r$, whereas double occupancy stays fixed at the uncorrelated value $d = n^2/4 = (7/16)^2 = 0.19140625$ ($U d = 1.53125\,t/\text{site}$). Crucially, **in our own exact data (`data/exact_hf_bcs_16x16.json`), unprojected `BCS-GC` matching $Q_{16} = 0.001300$ ($E/N = -0.077404$) costs only $+0.001041\,t/\text{site}$ (purely kinetic) relative to the free Fermi sea ($E/N = -0.078445$, which shares the exact same $U d = 1.53125\,t/\text{site}$).** The $+0.510\,t/\text{site}$ difference relative to the bond-centered filled stripe (`UHF-Stripe-8-16-bond`, $E/N = -0.587631$, $d = 0.05035$) is the **mean-field gap to the Hartree–Fock stripe** (already $+0.509\,t/\text{site}$ for the unpaired free Fermi sea), **not** a cost of pairing.

For arbitrary **non-eigenstate** fixed-$N$ trial states $|\psi\rangle$ on $16\times 16$ satisfying $E(\psi) = k(\psi) + 8 d(\psi) \le E_* = -0.7601$, elementary facts alone ($d(\psi) \ge 0$ and $k(\psi) \ge e_0(U=0, 16\times 16, 112, 112) = -1.60969452$) already give
$$d(\psi) \le \frac{-0.7601 + 1.60969452}{8} = 0.106199315\ldots \approx 0.106199, \qquad k(\psi) \in [-1.609695,\, -0.760100].$$
Combining $E(\psi) \le E_*$ with our certified $2\times 4$ Anderson lower bounds $e_{\mathrm{LB}}(U)$ from Theorem 4 gives:
- For any $U_{\mathrm{lo}} < 8$: $k(\psi) + U_{\mathrm{lo}} d(\psi) \ge e_{\mathrm{LB}}(U_{\mathrm{lo}})$ implies
  $$d(\psi) \le \frac{E_* - e_{\mathrm{LB}}(U_{\mathrm{lo}})}{8 - U_{\mathrm{lo}}}, \qquad k(\psi) \ge \frac{8\, e_{\mathrm{LB}}(U_{\mathrm{lo}}) - U_{\mathrm{lo}}\, E_*}{8 - U_{\mathrm{lo}}}.$$
- For any $U_{\mathrm{hi}} > 8$: $k(\psi) + U_{\mathrm{hi}} d(\psi) \ge e_{\mathrm{LB}}(U_{\mathrm{hi}})$ implies
  $$d(\psi) \ge \frac{e_{\mathrm{LB}}(U_{\mathrm{hi}}) - E_*}{U_{\mathrm{hi}} - 8}, \qquad k(\psi) \le E_* - 8 d_{\mathrm{lb}}.$$
**These Theorem 4 / $2\times 4$ cluster brackets do NOT constrain `H2` beyond elementary facts:** as detailed in Theorem 4, every cluster-only bound ($d \in [0, 0.216804]$, $k \in [-2.494531, -0.760100]$) is strictly weaker than the free-fermion kinetic floor plus $d \ge 0$.

---

## Theorem 3 (Revised) — Nonlinearity of $Q_{16}$ in Superpositions, Universal Difference-Background Bound, and Conditional Zero-Cross-Term Barrier

> **Revision-1 correction (withdrawing uncorrected Theorem 3 numbers):** The initial version of Theorem 3 treated $Q_{16}(\psi)$ as linear in the superposition weights when Hamiltonian and pair-order cross terms vanish. **That was wrong:** the subtracted normal-state background $\mathcal{N}_{16}(G)$ is **quadratic** in the one-body density matrix $G$, so $Q_{16}$ acquires an extra $+w_S w_P \mathcal{N}_{16}(G_S - G_P)$ term even when $\langle\psi_S|\psi_P\rangle = 0$, $h = 0$, $G_{SP} = 0$, and $p_{SP} = 0$, as well as one-body cross terms whenever $G_{SP} \neq 0$. We **withdraw** all uncorrected numbers from the original Theorem 3: $Q_{16} \le 0.000153$, $|h| \ge 0.001113\,t/\text{site}$ ($0.2849\,t$ total, nominal $q=0$), $|h| \ge 0.000822\,t/\text{site}$ ($3\sigma$, $q=0$), $|h| \ge 0.000511\,t/\text{site}$ (nominal $q = \sqrt{Q_S Q_P}$), and $|h| \ge 0.000334\,t/\text{site}$ ($3\sigma$, $q = \sqrt{Q_S Q_P}$). Below we prove the **exact** identity, bound $|\mathcal{N}_{16}(G_S - G_P)|$ unconditionally, verify explicit counterexamples breaking the naive linear ceiling (including $Q_S < Q_P$), and state the corrected **conditional** bounds.

Let $|\psi_S\rangle$ and $|\psi_P\rangle$ be normalized **orthogonal** 224-electron states ($\langle\psi_S|\psi_P\rangle = 0$) and let $|\psi\rangle = \alpha|\psi_S\rangle + \beta|\psi_P\rangle$ with $w_S = |\alpha|^2$, $w_P = |\beta|^2$, $w_S + w_P = 1$. Define the symmetrized bilinear form associated with $\mathcal{N}_{x,y}(G)$ and its far-distance average over $\mathcal{F} = \{(x,y) \in \Lambda^2 : d(x,y)^2 \ge 32\}$ ($|\mathcal{F}| = N\mathcal{M} = 256 \times 159$):
$$\mathcal{B}_{x,y}(A, B) = \frac{1}{32}\sum_{e,e'}\eta_e\eta_{e'}\bigl(A^\uparrow_{x,y} B^\downarrow_{x+e,y+e'} + A^\downarrow_{x,y} B^\uparrow_{x+e,y+e'} + A^\uparrow_{x,y+e'} B^\downarrow_{x+e,y} + A^\downarrow_{x,y+e'} B^\uparrow_{x+e,y}\bigr),$$
$$\overline{\mathcal{N}}(A, B) = \frac{1}{2 N \mathcal{M}}\sum_{(x,y)\in\mathcal{F}}\bigl(\mathcal{B}_{x,y}(A, B) + \mathcal{B}_{x,y}(B, A)\bigr), \qquad \mathcal{N}_{16}(G) = \overline{\mathcal{N}}(G, G).$$
Write $G(\psi) = G_{\mathrm{diag}} + G_{\mathrm{cross}}$, where $G_{\mathrm{diag}} = w_S G_S + w_P G_P$, $G_{\mathrm{cross}} = \alpha^*\beta G_{SP} + \beta^*\alpha G_{SP}^\dagger$, and $(G_{SP}^\sigma)_{ij} = \langle\psi_S|c_{i\sigma}^\dagger c_{j\sigma}|\psi_P\rangle$. Using $w_S^2 = w_S - w_S w_P$ and $w_P^2 = w_P - w_S w_P$, we have $\mathcal{N}_{16}(G_{\mathrm{diag}}) = w_S \mathcal{N}_{16}(G_S) + w_P \mathcal{N}_{16}(G_P) - w_S w_P \mathcal{N}_{16}(G_S - G_P)$. Subtracting $\mathcal{N}_{16}(G(\psi))$ from the far-distance pair correlation $P_{\mathrm{far}}(\psi) = w_S P_{\mathrm{far},S} + w_P P_{\mathrm{far},P} + 2\operatorname{Re}(\alpha^*\beta\, p_{SP})$ yields the **exact identity**:
$$Q_{16}(\psi) = w_S Q_S + w_P Q_P + w_S w_P\,\mathcal{N}_{16}(G_S - G_P) + 2\operatorname{Re}(\alpha^*\beta\, p_{SP}) - 2\overline{\mathcal{N}}(G_{\mathrm{diag}}, G_{\mathrm{cross}}) - \mathcal{N}_{16}(G_{\mathrm{cross}}),$$
where $p_{SP} = \frac{1}{N\mathcal{M}}\sum_{(x,y)\in\mathcal{F}}\langle\psi_S|\Delta_x^\dagger \Delta_y|\psi_P\rangle$ (verified to $< 10^{-13}$ on exact 256-dim $2\times 2$ Fock space in `src/verify_identities.py`, both for generic complex orthogonal states and for the zero-cross-term pair below).

1. **Concrete counterexamples breaking the naive linear ceiling (even with $h = G_{SP} = p_{SP} = 0$).**
   - On exact $2\times 2$ periodic Fock space (`src/verify_identities.py`), two orthogonal $(2,2)$ antipodal Slater determinants $|\psi_S\rangle, |\psi_P\rangle$ satisfy $Q_S = Q_P = 0$, $h = 0$, $G_{SP} = 0$, $p_{SP} = 0$, yet $\mathcal{N}(G_S - G_P) = +0.25$, giving $Q(\sqrt{w_S}|\psi_S\rangle + \sqrt{w_P}|\psi_P\rangle) = +0.25\,w_S w_P > 0$ (`+0.0225` at $w_P = 0.1$).
   - On periodic $16\times 16$ (`src/verify_identities.py`), partitioning $\mathbb{Z}_{16}^2$ into 128 antipodal pairs $\{x, x+(8,8)\}$ and occupying 112 symmetric combinations $(|x\rangle+|x+(8,8)\rangle)/\sqrt{2}$ in $|\psi_S\rangle$ ($Q_S = 0$) and 110 antisymmetric spectator pairs plus a 2-pair entangled state $(|w_0,w_0\rangle - |w_1,w_1\rangle)/\sqrt{2}$ in $|\psi_P\rangle$ ($Q_P = 2.30\times 10^{-6} > Q_S$) guarantees $\langle\psi_S|\psi_P\rangle = 0$, $h = 0$, $G_{SP} = 0$, and $p_{SP} = 0$ identically (every ket differs on all 224 spin-orbitals), yet $\mathcal{N}_{16}(G_S - G_P) = +0.00253430 > 0$, strictly violating $Q_S + w_P(Q_P - Q_S)$ for every $w_P \in (0, 1)$ (by $+2.82\times 10^{-5}$ at $w_P = 0.011236$).

2. **Unconditional closed-form bound on $|\mathcal{N}_{16}(G_S - G_P)|$ (90-dps Arb).** For *every* pair of 224-electron states on $\mathbb{Z}_{16}^2$, $A^\sigma = G_S^\sigma - G_P^\sigma$ is Hermitian with $-I \le A^\sigma \le I$ (so $0 \le (A^\sigma)^2 \le I$) and
   $$\|A^\sigma\|_F^2 = \operatorname{Tr}\bigl((G_S^\sigma)^2\bigr) + \operatorname{Tr}\bigl((G_P^\sigma)^2\bigr) - 2\operatorname{Tr}(G_S^\sigma G_P^\sigma) \le 112 + 112 - 0 = 224.$$
   Since $D = D^\top$ has eigenvalues $f(k) = 2(\cos k_x - \cos k_y)$ satisfying $\operatorname{Tr}(D^2) = 1024$ and $\operatorname{Tr}(D^4) = 9216 = 96^2$ (verified in 90-dps Arb), we obtain:
   $$\|A^\sigma D\|_F^2 = \operatorname{Tr}\bigl((A^\sigma)^2 D^2\bigr) \le \operatorname{Tr}(D^2) = 1024 \implies \|A^\sigma D\|_F \le 32,$$
   $$\|D A^\sigma D\|_F^2 = \operatorname{Tr}(A^\sigma D^2 A^\sigma D^2) \le \operatorname{Tr}\bigl((A^\sigma)^2 D^4\bigr) \le \operatorname{Tr}(D^4) = 9216 \implies \|D A^\sigma D\|_F \le 96.$$
   Applying Cauchy–Schwarz to each of the four terms in $\mathcal{N}_{x,y}(A)$ (enlarging the sum from $\mathcal{F}$ to all $\Lambda^2$):
   $$|\mathcal{N}_{16}(G_S - G_P)| \le \frac{2\sqrt{224}\cdot 96 + 2\cdot 1024}{32 \cdot 256 \cdot 159} = \frac{3\sqrt{14} + 8}{5088} =: B_* < 0.0037784930.$$
   (Valid for all 224-electron states, including correlated, complex, spin-asymmetric, and symmetry-breaking states; checked against the $16\times 16$ counterexample `0.00253430 <= 0.00377849` and 10 random non-TI complex pairs.)

3. **Corrected conditional bounds when $\langle\psi_S|\psi_P\rangle = 0$, $G_{SP} = 0$, and $p_{SP} = 0$.** Under this explicit hypothesis, $w_S Q_S + w_P Q_P - w_S w_P B_* \le Q_{16}(\psi) \le w_S Q_S + w_P Q_P + w_S w_P B_*$.
   - *Case A ($h = 0, G_{SP} = 0, p_{SP} = 0$):* For $E_S < E_* < E_P$, $Q_S < Q_P$, and $w_{P,\max} = (E_* - E_S)/(E_P - E_S) \le 1/2$, the upper bound is strictly increasing on $[0, w_{P,\max}]$, yielding
     $$w_P \le w_{P,\max}, \qquad Q_{16}(\psi) \le Q_S + w_{P,\max}(Q_P - Q_S) + w_{P,\max}(1 - w_{P,\max})\,B_*.$$
   - *Case B ($h \neq 0$, still $G_{SP} = 0, p_{SP} = 0$):* Note $G_{SP} = 0$ forces the kinetic part of $h = \langle\psi_S|H|\psi_P\rangle/N$ to vanish, though on-site Hubbard density-density coupling $U\sum_x \langle\psi_S|n_{x\uparrow}n_{x\downarrow}|\psi_P\rangle/N$ can still be nonzero. Partitioning $[0, \pi/2]$ completely into 2,000 exact 90-dps Arb subintervals with $w_P(1 - w_P) = \frac{1}{4}\sin^2(2\theta) \le \frac{1}{4}s_{2,\mathrm{hi}}^2$ yields a certified lower bound on $|h|$.
   - *If $G_{SP} \neq 0$, $p_{SP} \neq 0$, or $\langle\psi_S|\psi_P\rangle \neq 0$:* The omitted cross terms are **not** bounded by $B_*$, and Case A/B do **not** apply without bounding those terms directly.

4. **Illustrative evaluation at Chen et al. (`arXiv:2610.30321v3`) parameters — caveat on unknown cross terms.** Using Table S4 and Fig. 3b ($E_S = -0.760115(11)$, $E_P = -0.75878(2)$, $Q_S \approx 0.00014$, $Q_P \approx 0.0013$; gap $E_P - E_S = 0.001335(23)\,t/\text{site}$, $0.3418\,t$ total), **the orthogonality $\langle\psi_S|\psi_P\rangle$, Hamiltonian coupling $h$, one-body transition density matrix $G_{SP}$, pair-order cross term $p_{SP}$, and individual 1-RDMs $G_S, G_P$ of the published `NN-GPEPS` and `BCS backflow` states are NOT known.** Conditionally *if* $\langle\psi_S|\psi_P\rangle = 0$, $G_{SP} = 0$, and $p_{SP} = 0$:
   - Nominal, $h = 0$: $w_P \le 0.011236$, $Q_{16} \le 0.000195$ (replaces withdrawn `0.000153`).
   - Worst-case $3\sigma$ energy + conservative $Q_S = 0.00020, Q_P = 0.00145$, $h = 0$: $w_P \le 0.036697$, $Q_{16} \le 0.000379$.
   - Nominal, $h \neq 0$ (still $G_{SP} = p_{SP} = 0$): $|h| \ge 0.000322\,t/\text{site}$ ($N|h| \ge 0.0824\,t$ total; replaces withdrawn `0.001113` and `0.000511`).
   - Worst-case $3\sigma$ + conservative $Q$, $h \neq 0$ (still $G_{SP} = p_{SP} = 0$): $|h| \ge 0.000249\,t/\text{site}$ ($N|h| \ge 0.0637\,t$ total; replaces withdrawn `0.000822` and `0.000334`).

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
- At $U = 8$: $e_0(16\times 16, 112, 112) \ge -1.06604509$ (limiting sector `[3, 3]`, max $D_2$ block dim `1252`, max backward error bound `2.44e-8`, safety margin `5e-6`). This is a valid certified lower bound on the finite $16\times 16$ torus, but far below $-0.7601$ (and below the OpenRSI `hubbard-2d-lean` infinite-lattice bound $-0.813065$).
- **No new constraints on $(d, k)$ beyond elementary facts:**
  - The bracket $d(\psi) \le 0.106199$ is **identically** $(-0.7601 + 1.60969452)/8$, coming purely from the elementary non-interacting kinetic-energy floor $k(\psi) \ge -1.60969452$ (Theorem 1(5)) and $d(\psi) \ge 0$, which together give $d(\psi) \in [0, 0.106199]$ and $k(\psi) \in [-1.609695, -0.760100]$.
  - The $2\times 4$ cluster-only brackets — $d(\psi) \in [0, 0.216804]$ (from $U_{\mathrm{lo}} = 6$; $U_{\mathrm{hi}} = 12$ yields $(-0.897652 + 0.7601)/4 = -0.0344 < 0$, weaker than $d \ge 0$) and $k(\psi) \in [-2.494531, -0.760100]$ — are **strictly weaker** than those elementary bounds and are **not** new constraints on `H2`.
- We also ran an exploratory open $3\times 3$ (9-site, 12-edge) $C_{4v}$-split Cholesky+Higham Anderson certificate (`src/cluster_3x3_lb.py`) at $U = 8$, obtaining $e_0 \ge -1.01663763$ (`sec=[4, 4]`, `max_blk=3960`, `bwd=2.44e-7`; `0.0494t` tighter than $2\times 4$, still far below $-0.7601$). Because the full multi-$U$ $3\times 3$ sweep exceeded its 6-minute Slurm cap before saving JSON, only the fully committed and re-verified $2\times 4$ curve (`data/cluster_lb.json`) is included in `verify.sh` and `SUMMARY_JSON`.

### Note on Far-Distance Normal-State Background and $y$-Averaging

Exact evaluation of $\mathcal{N}_{0,r}$ on periodic $16\times 16$ (`data/n0_shell_analysis.json`) reveals a sharp finite-size effect: for the free Fermi sea, $\mathcal{N}_0(8,8) = +1.298\times 10^{-3} > 0.001$ (exceeding the entire `H2` pair-order target at the antipodal separation!), even though its average over all $\mathcal{M} = 159$ vectors with $d^2 \ge 32$ is $\mathcal{N}_{16}^{\mathrm{FS}} = +9.845\times 10^{-5}$. For `SD-Pmax` (inversion-closed tie-breaking on orbit `{(1,4)}`), $P_{16} = 0.0017422487$, $\mathcal{N}_{16} = +5.981\times 10^{-5}$, and $\mathcal{N}_0(8,8) = +4.011\times 10^{-4}$.

For the filled vertical stripe (`UHF-Stripe-8-16-bond`), our VMC sampler stores the translation-averaged Green's function $G^\sigma(x_0, r)$ indexed by $x_0 \in \{0,\ldots,15\}$ (exact spin period 16) and averaged over $y$. At $r = (0,0)$, $y$-averaging washes out the $(-1)^y$ AFM stagger, yielding $\mathcal{N}_0^{\mathrm{y\text{-}avg}}(0,0) = 0.046039$ (exact from `Pup, Pdn`) vs. `0.046034` (VMC, `0.012%` match), whereas the site-resolved exact value is `0.082880`. At all long distances $|r| \ge 4\sqrt{2}$, both agree at $O(10^{-8})$ (`exact 6.26e-8` vs. `VMC 2.59e-8`, yielding $Q_{16} = +0.000000(0)$).
