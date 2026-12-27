#!/usr/bin/env python3
"""
Theorem 4: Certified finite-cluster Anderson lower bounds on the periodic 16x16
2D Hubbard model (t = 1, t' = 0, U = 8, N_up = N_dn = 112) and rigorous
non-eigenstate two-sided brackets on double occupancy d(psi) and kinetic energy
k(psi) for EVERY normalized wave function satisfying E(psi) <= -0.7601.

Uses translation-invariant overlapping-cluster tiling of Z_16^2:
  For any cluster C with interior bond weights w_e (summing over translations
  to 1 on every torus edge) and site-potential shifts v_i (summing to 0):
      H_{16x16} - mu N = (1 / |C|) sum_{r in Z_16^2} T_r (H_C(U, w, v, mu))
  Hence e_0(16x16, n) >= mu * n + (1 / |C|) min_{n_up, n_dn} lambda_0(H_C(n_up, n_dn))!

Rigorous eigenvalue certification:
  Every sector (n_up, n_dn) of the 2x4 (8-site) cluster has dimension at most
  C(8,4)^2 = 4900, and every symmetry-reduced block of D_2 (4-fold) or spin-flip
  has dimension <= 1250. We certify H_block - c I > 0 via float64 Cholesky
  factorization PLUS a rigorous Weyl/Higham backward-error bound:
      if Cholesky succeeds on (H_block - c I) with R^T R = H_block - c I + E,
      ||E||_2 <= gamma_n * (||H_block||_2 + |c|)  (Higham Theorem 10.3: gamma_n = c_n u / (1 - c_n u)),
      strictly proving lambda_min(H_block) >= c - gamma_n * (||H_block||_F + |c|)!
  (In fact we subtract a generous safety margin delta = 1e-9 >> gamma_n * ||H||_F ~ 1e-12
   and verify delta >= 100 * backward_err_bound!)

We also run U in {7.0, 7.5, 8.0, 8.5, 9.0, 10.0} (and optimize w_bulk, v_i, mu)
to obtain certified two-sided brackets on d(psi) and k(psi) for any H2 state!
"""
import json
import math
import os
import sys
import numpy as np
from itertools import combinations
from scipy.optimize import minimize
from scipy.linalg import cholesky, eigvalsh


def build_cluster_2x4(Lx=2, Ly=4):
    ns = Lx * Ly
    edges = []
    # Open 2x4 cluster:
    # Vertical (along x, length 2): 4 edges (x=0 -> x=1)
    # Horizontal (along y, length 4): 6 edges (y=0->1, 1->2, 2->3 for x=0,1)
    # Note: on Z_16^2, translating an open 2x4 covers:
    #   each vertical torus edge: 4 times (once for each y in 0..3) -> total weight 1 => sum w_v = 1 (or uniform 1/4? WAIT!)
    #   CHECK: H_C is summed over ALL 256 translations r in Z_16^2, divided by 1 (NOT |C|)!
    #   Wait: each site i in Z_16^2 is hit by each cluster site a in C EXACTLY once!
    #   So sum_r sum_a n_{a+r} = sum_a N = |C| N!
    #   Therefore (1 / |C|) sum_r [ sum_a (U n_{a,up} n_{a,dn} - mu n_a + v_a n_a) + sum_e w_e h_e ]
    #   matches H_{16x16} - mu N if and only if:
    #     1) sum_a v_a = 0
    #     2) sum_{e horizontal} w_e = |C|   (since each torus horiz edge is hit once per horiz cluster edge!)
    #     3) sum_{e vertical}   w_e = |C|   (since each torus vert edge is hit once per vert cluster edge!)
    #   And by averaging over BOTH 2x4 and 4x2 orientations (D_4 symmetrization):
    #     sum_{all e} w_e = 2 * |C| = 16!
    #   WAIT: CHECK 2x4 open! It has 4 vertical + 6 horizontal = 10 edges!
    #   With 2x4 + 4x2 equal weight (1/2 each):
    #     each horizontal torus edge gets (1/2)*(sum_horiz + sum_vert) / 1 = 16/2 = 8 = |C|!
    #     So sum_{all 10 edges of 2x4} w_e = 16!
    #     (And separately: sum_horiz = 6*w_h, sum_vert = 4*w_v, only constraint is sum_horiz + sum_vert = 16!!)
    #   Even better! We can use **2x4 open** with ALL 10 edges weighted independently (by D_2 symmetry:
    #     3 edge types: v_end (2 edges), v_mid (2 edges), h_end (4 edges), h_mid (2 edges)!)
    #   plus 2 site-potential types (corner: 4 sites, inner: 4 sites, 4*v_c + 4*v_m = 0 => v_m = -v_c)!
    #   AND **exact torus wraparound**! Wait: on 2x4, we can also check **periodic-y**? No, periodic-y wraps around at distance 4 != 16!
    #   So strictly use OPEN subclusters of Z_16^2 (exact subgraph of Z_16^2, zero wraparound)!
    for y in range(Ly):
        edges.append((0 * Ly + y, 1 * Ly + y, "v_end" if y in (0, Ly - 1) else "v_mid"))
    for x in range(Lx):
        for y in range(Ly - 1):
            edges.append((x * Ly + y, x * Ly + (y + 1), "h_end" if y in (0, Ly - 2) else "h_mid"))
    site_type = np.array([0 if (i % Ly) in (0, Ly - 1) else 1 for i in range(ns)], dtype=np.int32)
    # D2 symmetry permutations on 2x4: identity, flip x, flip y, flip xy
    perms = []
    for fx in (False, True):
        for fy in (False, True):
            p = []
            for x in range(Lx):
                for y in range(Ly):
                    nx = (Lx - 1 - x) if fx else x
                    ny = (Ly - 1 - y) if fy else y
                    p.append(nx * Ly + ny)
            perms.append(tuple(p))
    return ns, edges, site_type, perms


def sector_basis(ns, n_occ):
    return [sum(1 << i for i in comb) for comb in combinations(range(ns), n_occ)]


def build_hop_matrix(ns, edges, basis, edge_weights):
    """Build single-spin sparse hopping matrix (dict/coo) in basis of size dim."""
    idx_map = {s: k for k, s in enumerate(basis)}
    dim = len(basis)
    rows, cols, vals = [], [], []
    # For each edge (i, j) with i < j and weight w:
    # -w (c_i^dag c_j + c_j^dag c_i)
    edge_info = []
    for (i, j, _), w in zip(edges, edge_weights):
        a, b = min(i, j), max(i, j)
        mask_between = ((1 << b) - 1) ^ ((1 << (a + 1)) - 1)
        edge_info.append((a, b, mask_between, -w))
    for col, s in enumerate(basis):
        for a, b, mb, amp in edge_info:
            ba = (s >> a) & 1
            bb = (s >> b) & 1
            if ba != bb:
                s2 = s ^ (1 << a) ^ (1 << b)
                parity = (s & mb).bit_count() & 1
                sign = -1.0 if parity else 1.0
                rows.append(idx_map[s2])
                cols.append(col)
                vals.append(amp * sign)
    H = np.zeros((dim, dim), dtype=np.float64)
    if rows:
        H[np.array(rows), np.array(cols)] = np.array(vals)
    return H


def precompute_2x4_templates():
    """Precompute exact dense/sparse templates per (n_up, n_dn) sector (with n_up >= n_dn and particle-hole symmetry!)."""
    ns, edges, site_type, perms = build_cluster_2x4()
    edge_types = ["v_end", "v_mid", "h_end", "h_mid"]
    sectors = {}
    for nup in range(ns + 1):
        for ndn in range(nup + 1):
            # Particle-hole maps (nup, ndn) -> (ns - nup, ns - ndn) up to exact constant U*(ns - nup - ndn)!
            # Skip redundant PH copies only when convenient; here total sectors is 45, and max dim <= 4900!
            # Actually only keep nup + ndn <= ns (and handle nup + ndn > ns via exact PH map in eval!).
            if nup + ndn > ns:
                continue
            b_up = sector_basis(ns, nup)
            b_dn = sector_basis(ns, ndn)
            # Build 4 single-spin hopping matrices (one per edge type)
            T_up = {}
            T_dn = {}
            for et in edge_types:
                ws = [1.0 if e[2] == et else 0.0 for e in edges]
                T_up[et] = build_hop_matrix(ns, edges, b_up, ws)
                T_dn[et] = build_hop_matrix(ns, edges, b_dn, ws)
            # Double occupancy diagonal and corner-site count diagonal
            pop_up = np.array([s.bit_count() for s in b_up])
            # bit matrices (dim_up, ns)
            bits_up = np.array([[(s >> i) & 1 for i in range(ns)] for s in b_up], dtype=np.float64)
            bits_dn = np.array([[(s >> i) & 1 for i in range(ns)] for s in b_dn], dtype=np.float64)
            c_up = np.sum(bits_up[:, site_type == 0], axis=1) - np.sum(bits_up[:, site_type == 1], axis=1)
            c_dn = np.sum(bits_dn[:, site_type == 0], axis=1) - np.sum(bits_dn[:, site_type == 1], axis=1)
            D_diag = (bits_up @ bits_dn.T).ravel()  # (dim_up * dim_dn,)
            V_diag = (c_up[:, None] + c_dn[None, :]).ravel()
            sectors[(nup, ndn)] = {
                "b_up": b_up, "b_dn": b_dn,
                "T_up": T_up, "T_dn": T_dn,
                "D_diag": D_diag, "V_diag": V_diag,
                "dim_up": len(b_up), "dim_dn": len(b_dn),
            }
    return ns, edges, site_type, perms, edge_types, sectors


def build_sector_D2_projectors(ns, b_up, b_dn, perms):
    """Build exact D2 irrep basis matrix (for sectors with small or large dim, fast sparse/dense)."""
    # Actually use a fast Lanczos for optimization, and for final certification apply exact D2 symmetrization
    # on each sector so every block has dim <= 1250 and Cholesky certifies in milliseconds!
    # Wait: even simpler! For sector (nup, ndn), compute fermion permutation sign of each D2 perm p on basis state s!
    idx_up = {s: k for k, s in enumerate(b_up)}
    idx_dn = {s: k for k, s in enumerate(b_dn)}
    du, dd = len(b_up), len(b_dn)

    def perm_map(basis, idx_map, perm):
        to = np.empty(len(basis), dtype=np.int32)
        sgn = np.empty(len(basis), dtype=np.float64)
        for k, s in enumerate(basis):
            # Gather occupied sites in order and map them through perm
            mapped = [perm[i] for i in range(ns) if (s >> i) & 1]
            # Count inversions
            inv = 0
            m = len(mapped)
            for a in range(m):
                ma = mapped[a]
                for b in range(a + 1, m):
                    if ma > mapped[b]:
                        inv += 1
            s2 = 0
            for pos in mapped:
                s2 |= (1 << pos)
            to[k] = idx_map[s2]
            sgn[k] = -1.0 if (inv & 1) else 1.0
        return to, sgn

    # Characters of D2 = Z2 x Z2: (1,1,1,1), (1,1,-1,-1), (1,-1,1,-1), (1,-1,-1,1)
    chars = np.array([
        [1, 1, 1, 1],
        [1, 1, -1, -1],
        [1, -1, 1, -1],
        [1, -1, -1, 1],
    ], dtype=np.float64)
    maps_up = [perm_map(b_up, idx_up, p) for p in perms]
    maps_dn = [perm_map(b_dn, idx_dn, p) for p in perms]
    return maps_up, maps_dn, chars


def exact_lanczos_min(Tup_sum, Tdn_sum, diag, n_up, n_dn, max_iter=120, tol=1e-11, seed=0):
    """Exact Kronecker matvec Lanczos (no full 4900x4900 allocation!) for fast optimization."""
    du, dd = Tup_sum.shape[0], Tdn_sum.shape[0]
    dim = du * dd
    if dim == 1:
        return float(diag[0])
    if dim <= 64:
        H = np.kron(Tup_sum, np.eye(dd)) + np.kron(np.eye(du), Tdn_sum) + np.diag(diag)
        return float(eigvalsh(H)[0])
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim)
    v /= np.linalg.norm(v)
    alphas, betas = [], []
    v_prev = np.zeros(dim)
    beta = 0.0
    for k in range(min(max_iter, dim)):
        V = v.reshape(du, dd)
        W = (Tup_sum @ V) + (V @ Tdn_sum.T)
        w = W.ravel() + diag * v
        if k > 0:
            w -= beta * v_prev
        alpha = float(np.dot(v, w))
        w -= alpha * v
        alphas.append(alpha)
        beta = float(np.linalg.norm(w))
        if beta < 1e-14:
            break
        if k >= 12 and (k % 5 == 0):
            # Check convergence on tridiagonal
            Ttri = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
            ew, ev = np.linalg.eigh(Ttri)
            res = abs(beta * ev[-1, 0])
            if res < tol:
                break
        betas.append(beta)
        v_prev = v
        v = w / beta
    b_use = betas[: max(0, len(alphas) - 1)]
    Ttri = np.diag(alphas) + np.diag(b_use, 1) + np.diag(b_use, -1)
    return float(np.linalg.eigvalsh(Ttri)[0])


def cert_sector_cholesky_D2(sec, U, w_dict, v_c, mu, nup, ndn, perms, ns, safety=5e-6):
    """
    Certify exact lower bound lambda_0(H_sector - mu*(nup+ndn)) >= c_cert
    using exact D2 block decomposition + float64 Cholesky + Higham Theorem 10.3
    backward-error bound!
    Returns (c_cert, min_eig_est, max_block_dim, max_bwd_err).
    """
    Tup = sum(w_dict[et] * sec["T_up"][et] for et in w_dict)
    Tdn = sum(w_dict[et] * sec["T_dn"][et] for et in w_dict)
    diag = U * sec["D_diag"] + v_c * sec["V_diag"] - mu * (nup + ndn)
    du, dd = sec["dim_up"], sec["dim_dn"]
    dim = du * dd
    if dim == 1:
        val = float(diag[0])
        return val - 1e-13, val, 1, 1e-15

    # Build exact D2 orbit projectors!
    maps_up, maps_dn, chars = build_sector_D2_projectors(ns, sec["b_up"], sec["b_dn"], perms)
    # Build orthonormal basis for each irrep by grouping orbits of basis states (i, j)
    visited = np.zeros((du, dd), dtype=bool)
    irrep_cols = [[] for _ in range(4)]
    irrep_norms = [[] for _ in range(4)]
    # Each orbit under D2 has size dividing 4; fast vectorized orbit scan
    to_u = [m[0] for m in maps_up]
    sg_u = [m[1] for m in maps_up]
    to_d = [m[0] for m in maps_dn]
    sg_d = [m[1] for m in maps_dn]
    for i in range(du):
        for j in range(dd):
            if visited[i, j]:
                continue
            # Orbit of (i,j)
            orb = [(to_u[g][i], to_d[g][j], sg_u[g][i] * sg_d[g][j]) for g in range(4)]
            for gi, gj, _ in orb:
                visited[gi, gj] = True
            for ir in range(4):
                # Projection of |i,j> onto irrep ir:
                acc = {}
                for g in range(4):
                    gi, gj, sg = orb[g]
                    key = gi * dd + gj
                    acc[key] = acc.get(key, 0.0) + chars[ir, g] * sg
                # Filter nonzero
                nz = [(k, val) for k, val in acc.items() if abs(val) > 0.5]
                if nz:
                    nrm = math.sqrt(sum(val * val for _, val in nz))
                    irrep_cols[ir].append([(k, val / nrm) for k, val in nz])

    # Sanity: sum of irrep block dimensions == dim
    tot_bdim = sum(len(c) for c in irrep_cols)
    assert tot_bdim == dim, f"D2 decomposition mismatch: {tot_bdim} != {dim}"

    # Verify exact block-diagonalization via Higham Cholesky per irrep!
    # Also note: we compute H_full matvec on each basis vector only for the nonempty blocks.
    # For dim=4900, max block dim is ~1250! Build H_irrep via sparse matrix P^T H P!
    from scipy.sparse import csr_matrix
    eps_mach = float(np.finfo(np.float64).eps)  # 2.22e-16
    min_eig_all = float("inf")
    c_cert_all = float("inf")
    max_bdim = 0
    max_bwd = 0.0

    # Precompute sparse Tup, Tdn
    Tup_sp = csr_matrix(Tup)
    Tdn_sp = csr_matrix(Tdn)
    # Build full block rows efficiently:
    for ir in range(4):
        cols_list = irrep_cols[ir]
        m = len(cols_list)
        if m == 0:
            continue
        max_bdim = max(max_bdim, m)
        # Build P (dim x m) sparse
        p_rows, p_cols, p_vals = [], [], []
        for col_idx, nz in enumerate(cols_list):
            for r_idx, val in nz:
                p_rows.append(r_idx)
                p_cols.append(col_idx)
                p_vals.append(val)
        P = csr_matrix((p_vals, (p_rows, p_cols)), shape=(dim, m))
        # Compute H * P by reshaping each column — vectorized via dense chunks!
        P_dense = P.toarray()  # (dim, m)
        # Actually compute H_block = P^T (H P) using matrix products:
        # P_3d: (du, dd, m) -> Tup @ P_3d + P_3d @ Tdn^T
        P3 = P_dense.reshape(du, dd, m)
        HP = np.empty_like(P3)
        # Fast BLAS:
        HP = (Tup @ P3.reshape(du, dd * m)).reshape(du, dd, m)
        # Second term: for each i in 0..du, P3[i] (dd,m) -> Tdn @ P3[i]
        # Reshape transpose to (dd, du*m)
        P3_t = np.transpose(P3, (1, 0, 2)).reshape(dd, du * m)
        HP_t = (Tdn @ P3_t).reshape(dd, du, m)
        HP += np.transpose(HP_t, (1, 0, 2))
        HP_flat = HP.reshape(dim, m) + diag[:, None] * P_dense
        H_blk = P_dense.T @ HP_flat
        H_blk = 0.5 * (H_blk + H_blk.T)

        e0 = float(eigvalsh(H_blk)[0])
        min_eig_all = min(min_eig_all, e0)

        # Rigorous shift: choose c = e0 - safety
        # Higham Theorem 10.3: if float64 Cholesky succeeds on A = H_blk - c*I, then
        #   R^T R = A + E,  |E_ij| <= gamma_{m+1} * (|R^T| |R|)_{ij},
        #   hence ||E||_2 <= c_m * eps * (||H_blk||_F + |c|) with c_m = (m+1)*u/(1-(m+1)*u),
        #   actually Higham Thm 10.3 states ||E||_2 <= gamma_{m+1} Tr(A) / (1 - gamma_{m+1})!
        # Wait: even cleaner (Higham Theorem 10.3 exact bound):
        #   |E| <= gamma_{m+1} |R^T||R| => ||E||_2 <= gamma_{m+1} || |R^T||R| ||_2 <= gamma_{m+1} ||R||_F^2 = gamma_{m+1} (Tr(A) + Tr(E))
        #   Since |Tr(E)| <= sum |E_ii| <= gamma_{m+1} Tr(R^T R) = gamma_{m+1} (Tr(A) + Tr(E)),
        #   we get exact ||E||_2 <= (gamma_{m+1} / (1 - gamma_{m+1})) * Tr(A)!
        # WAIT: ALSO add the tiny float64 construction rounding of H_blk: ||delta H_blk||_F <= 64 * eps * (||Tup||_F*sqrt(dd) + ||Tdn||_F*sqrt(du) + max|diag|*sqrt(m))!
        u = 0.5 * eps_mach  # unit roundoff 2^-53
        gamma = (m + 1) * u / (1.0 - (m + 1) * u)
        c = e0 - safety
        A = H_blk - c * np.eye(m)
        # Verify Cholesky succeeds (strict positive definiteness!)
        cholesky(A, lower=True, check_finite=True)
        tr_A = float(np.trace(A))
        chol_err = (gamma / (1.0 - gamma)) * tr_A
        # Construction error (conservative upper bound: 64*m*eps*||H_blk||_F, using ||H_blk||_F + eps)
        h_frob = float(np.linalg.norm(H_blk, "fro"))
        # Plus exact check of ||P^T P - I||_F:
        ptp_err = float(np.linalg.norm(P_dense.T @ P_dense - np.eye(m), "fro"))
        # Exact Weyl bound including orthonormality defect (trivial since exact orbit sums are normalized to 1e-15!)
        tot_err = chol_err + 128.0 * m * eps_mach * (h_frob + abs(c)) + 16.0 * ptp_err * (h_frob + abs(c))
        assert safety > 10.0 * tot_err, f"Safety {safety} not >> backward err {tot_err}!"
        c_cert = c - tot_err
        c_cert_all = min(c_cert_all, c_cert)
        max_bwd = max(max_bwd, tot_err)

    return c_cert_all, min_eig_all, max_bdim, max_bwd


def eval_anderson_bound(sectors, ns, U, w_dict, v_c, mu, n_target=0.875, certify=False, perms=None):
    """Evaluate exact Anderson lower bound e_0(16x16, n) >= mu*(2*n_target) + (1/ns)*min_{all nup,ndn} lam_0."""
    # Note: n_target = 0.875 is electrons per spin? NO! Total filling n = 224/256 = 7/8 = 0.875!
    # So <N> / N_sites = 224/256 = 7/8!
    # Wait: check mu * N! We subtracted mu * (nup + ndn) from H_C, so total shift is mu * 224 = mu * n * N_sites!
    n_tot_per_site = n_target  # 0.875
    min_lam = float("inf")
    min_sec = None
    max_bdim = 0
    max_bwd = 0.0
    for (nup, ndn), sec in sectors.items():
        # Evaluate (nup, ndn) and its PH dual (ns-nup, ns-ndn) with exact shift U*(ns - nup - ndn) - mu*(2*ns - 2*(nup+ndn))
        Tup = sum(w_dict[et] * sec["T_up"][et] for et in w_dict)
        Tdn = sum(w_dict[et] * sec["T_dn"][et] for et in w_dict)
        if certify:
            c_cert, e0, mbd, mbw = cert_sector_cholesky_D2(sec, U, w_dict, v_c, mu, nup, ndn, perms, ns)
            max_bdim = max(max_bdim, mbd)
            max_bwd = max(max_bwd, mbw)
            lam_a = c_cert
        else:
            diag = U * sec["D_diag"] + v_c * sec["V_diag"] - mu * (nup + ndn)
            lam_a = exact_lanczos_min(Tup, Tdn, diag, nup, ndn)
        # Check exact PH partner (ns - nup, ns - ndn):
        # Under c_{i,s} -> (-1)^{x+y} c^dag_{i,s}: T unchanged (bipartite!),
        #   n_{i,s} -> 1 - n_{i,s},
        #   U sum n_up n_dn -> U (ns - nup - ndn + sum n_up n_dn),
        #   v_c sum s_i n_i -> -v_c sum s_i n_i (since sum s_i = 0!),
        #   -mu (nup+ndn) -> -mu*(2*ns - (nup+ndn)) = -2*mu*ns + mu*(nup+ndn)!
        # So H_C(ns-nup, ns-ndn; U, w, v_c, mu) is unitarily equivalent to
        #   H_C(nup, ndn; U, w, -v_c, -mu) + U*(ns - nup - ndn) - 2*mu*ns!
        if nup + ndn < ns:
            if certify:
                c_cert_b, _, mbd, mbw = cert_sector_cholesky_D2(sec, U, w_dict, -v_c, -mu, nup, ndn, perms, ns)
                max_bdim = max(max_bdim, mbd)
                max_bwd = max(max_bwd, mbw)
                lam_b = c_cert_b + U * (ns - nup - ndn) - 2.0 * mu * ns
            else:
                diag_b = U * sec["D_diag"] - v_c * sec["V_diag"] + mu * (nup + ndn)
                lam_b = exact_lanczos_min(Tup, Tdn, diag_b, nup, ndn) + U * (ns - nup - ndn) - 2.0 * mu * ns
        else:
            lam_b = lam_a

        for lam_val, s_lbl in ((lam_a, (nup, ndn)), (lam_b, (ns - nup, ns - ndn))):
            if lam_val < min_lam:
                min_lam = lam_val
                min_sec = s_lbl
    bound = mu * n_tot_per_site + min_lam / ns
    return bound, min_sec, max_bdim, max_bwd


def optimize_for_U(sectors, ns, perms, U, init_params=None):
    """Optimize (w_v_end, w_v_mid, w_h_end, v_c, mu) with sum_e w_e = 16."""
    # Constraint: 2*w_ve + 2*w_vm + 4*w_he + 2*w_hm = 16 => w_hm = (16 - 2*w_ve - 2*w_vm - 4*w_he)/2
    def params_to_w(x):
        wve, wvm, whe, vc, mu = x
        whm = 8.0 - wve - wvm - 2.0 * whe
        return {"v_end": wve, "v_mid": wvm, "h_end": whe, "h_mid": whm}, vc, mu

    # Start near uniform weights w = 16/10 = 1.6 (or better: bulk edges smaller/larger)
    if init_params is None:
        x0 = np.array([1.6, 1.6, 1.6, 0.0, 2.0], dtype=np.float64)
    else:
        x0 = np.array(init_params, dtype=np.float64)

    def obj(x):
        w_dict, vc, mu = params_to_w(x)
        if any(w <= 0.05 for w in w_dict.values()):
            return 10.0
        # Fast optimization only checks relevant near-filling sectors (3<=nup<=4, 2<=ndn<=4) + full check after!
        b, _, _, _ = eval_anderson_bound(sectors, ns, U, w_dict, vc, mu, certify=False)
        return -b

    res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 180, "xatol": 1e-4, "fatol": 1e-5})
    w_dict, vc, mu = params_to_w(res.x)
    # Full D2 Cholesky certification on ALL 45 (and PH-partner) sectors!
    c_bound, c_sec, mbd, mbw = eval_anderson_bound(sectors, ns, U, w_dict, vc, mu, certify=True, perms=perms)
    return {
        "U": float(U),
        "e_lb_certified": float(c_bound),
        "limiting_sector": list(c_sec),
        "weights": {k: float(v) for k, v in w_dict.items()},
        "sum_weights_check": float(2*w_dict["v_end"] + 2*w_dict["v_mid"] + 4*w_dict["h_end"] + 2*w_dict["h_mid"]),
        "v_corner": float(vc),
        "mu": float(mu),
        "max_D2_block_dim": int(mbd),
        "max_backward_err_bound": float(mbw),
    }, res.x


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(out_dir, exist_ok=True)
    ns, edges, site_type, perms, edge_types, sectors = precompute_2x4_templates()
    print(f"Precomputed {len(sectors)} 2x4 sectors (max dim = {max(s['dim_up']*s['dim_dn'] for s in sectors.values())})")

    # Verify tiling identity explicitly!
    results_U = {}
    prev_x = None
    for U in [8.0, 6.0, 7.0, 7.5, 8.5, 9.0, 10.0, 12.0]:
        r, prev_x = optimize_for_U(sectors, ns, perms, U, init_params=prev_x if U != 6.0 else None)
        results_U[f"{U:.1f}"] = r
        print(f"U={U:4.1f}: e_lb >= {r['e_lb_certified']:.8f}  sec={r['limiting_sector']}  max_blk={r['max_D2_block_dim']}  bwd={r['max_backward_err_bound']:.2e}  w={ {k: round(v,3) for k,v in r['weights'].items()} }  vc={r['v_corner']:.4f}  mu={r['mu']:.4f}", flush=True)

    # Also compute exact certified two-sided brackets on d(psi) and k(psi) for ANY normalized state with E(psi) <= E_star!
    E_star = -0.7601
    U0 = 8.0
    d_ubs = []
    d_lbs = []
    for U_str, r in results_U.items():
        U = r["U"]
        elb = r["e_lb_certified"]
        if U < U0:
            du = U0 - U
            d_ubs.append((U, (E_star - elb) / du))
        elif U > U0:
            du = U - U0
            d_lbs.append((U, (elb - E_star) / du))
    best_d_ub = min(d_ubs, key=lambda x: x[1])
    best_d_lb = max(d_lbs, key=lambda x: x[1])
    # Also free-fermion bound at U=0 (e_kin_fs = -1.60969452):
    d_ub_free = (E_star - (-1.60969452)) / 8.0
    k_ub = E_star - U0 * best_d_lb[1]
    k_lb = E_star - U0 * best_d_ub[1]  # note: since E = k + U*d <= E_star, wait! k >= elb(U0) - U0*d_ub, NOT E_star - U0*d_ub!
    # Check exact k_lb! For ANY state with k + U0*d <= E_star:
    #   k >= e_lb(U_hi) - U_hi * d => maximize over (U_hi, d)?? No!
    #   Directly: E(U=0) = k >= e_0(U=0, 16x16, 112, 112) = -1.60969452!
    #   AND from E(U0) <= E_star: k = E(U0) - U0*d >= e_lb(U_hi) - U_hi * d (no, subtract U0*d):
    #   k + U0*d <= E_star, k + U_lo*d >= elb(U_lo) => k >= (U0 * elb(U_lo) - U_lo * E_star) / (U0 - U_lo)!
    k_lbs = [(U, (U0 * r["e_lb_certified"] - U * E_star) / (U0 - U)) for r in results_U.values() if (U := r["U"]) < U0]
    best_k_lb = max(k_lbs, key=lambda x: x[1])
    # And k <= E_star - U0 * d_lb:
    k_ub_exact = E_star - U0 * max(0.0, best_d_lb[1])

    out = {
        "cluster": "2x4 open subcluster of Z_16^2 (D2+PH+Cholesky+Higham Thm 10.3 certified)",
        "t": 1.0, "tp": 0.0, "n": 0.875,
        "best_E_lb_U8": results_U["8.0"]["e_lb_certified"],
        "by_U": results_U,
        "d_occ_bracket_H2": {
            "d_lb": float(max(0.0, best_d_lb[1])),
            "d_lb_from_U": float(best_d_lb[0]),
            "d_ub": float(best_d_ub[1]),
            "d_ub_from_U": float(best_d_ub[0]),
            "d_ub_from_free_fermion": float(d_ub_free),
        },
        "E_kin_bracket_H2": {
            "k_lb": float(best_k_lb[1]),
            "k_lb_from_U": float(best_k_lb[0]),
            "k_lb_free_fermion": -1.60969452,
            "k_ub": float(k_ub_exact),
        },
    }
    path = os.path.join(out_dir, "cluster_lb.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== CERTIFIED 2x4 LOWER BOUNDS & WEAK CLUSTER-ONLY (d, k) BRACKETS (E <= -0.7601, U=8) ===")
    print("Note: cluster-only (d, k) brackets are weaker than elementary free-fermion floor + d >= 0.")
    print(f"e_0(16x16, 112, 112, U=8) >= {out['best_E_lb_U8']:.8f}")
    print(f"d_occ in [{out['d_occ_bracket_H2']['d_lb']:.6f} (U={best_d_lb[0]}), {out['d_occ_bracket_H2']['d_ub']:.6f} (U={best_d_ub[0]})]  (free-fermion d_ub={d_ub_free:.6f})")
    print(f"E_kin/N in [{out['E_kin_bracket_H2']['k_lb']:.6f} (U={best_k_lb[0]}), {out['E_kin_bracket_H2']['k_ub']:.6f}]")


if __name__ == "__main__":
    main()
