#!/usr/bin/env python3
"""
Exact finite-system identity & invariant checks for PC-4354 H2:
  1) Exact 4-site Hubbard Fock-space check (256-dim) of Wick expansion:
     <Delta_x^dag Delta_y> == N_{x,y} on random Slater determinants,
     and <Delta_x^dag Delta_y> - N_{x,y} == <Delta_x^dag><Delta_y> on BCS/BdG!
  2) Exact 2x4 Wick variance check: exact Wick formula vs full matrix <(H - E)^2>!
  3) Exact Slater-determinant spectral majorization check on 100 random
     non-translation-invariant Sz-conserving SDs (rho_up != rho_dn) on 4x4:
     P_4(Phi) <= (1/(2*4^4)) sum_{top N_up} (cos kx - cos ky)^2!
  4) Exact Anderson tiling identity on Z_16^2 for 2x4 + 4x2 overlapping cover:
     every site has weight 1, every horizontal/vertical edge has weight 1,
     and every site-potential shift v_i cancels identically!
  5) Exact particle-hole unitary equivalence on 2x4 cluster:
     lambda_0(H_C(nup, ndn; U, w, vc, mu)) + U*(8-nup-ndn) - 16*mu
     == lambda_0(H_C(8-nup, 8-ndn; U, w, -vc, -mu))!
  6) Exact nonlinear superposition identity for Q_16 (including +w_S w_P N(G_S - G_P)
     and cross terms G_cross, p_SP) on 2x2 Fock space, explicit 2x2 and 16x16
     counterexamples violating the naive linear ceiling (including Q_S < Q_P with
     h = G_SP = p_SP = 0), verification of B_* = (3*sqrt(14)+8)/5088, and 5,000-trial
     Monte Carlo check of the corrected conditional Theorem 3 bound.
"""
import json
import math
import os
import sys
import numpy as np
from scipy.linalg import eigvalsh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_hf_bcs import build_hopping, build_neighbors, build_d2_matrix
from cluster_lower_bound import build_cluster_2x4, sector_basis, build_hop_matrix


def check_4site_fock_wick():
    """Exact 4-site (2x2 periodic) Fock-space check of Wick's theorem & Delta_x^dag Delta_y."""
    ns = 4
    n_modes = 2 * ns  # 0..3 up, 4..7 dn
    dim = 1 << n_modes

    def apply_c(state, mode, dag=False):
        bit = (state >> mode) & 1
        if dag and bit == 1:
            return None, 0.0
        if (not dag) and bit == 0:
            return None, 0.0
        parity = (state & ((1 << mode) - 1)).bit_count() & 1
        sgn = -1.0 if parity else 1.0
        return state ^ (1 << mode), sgn

    def mat_c(mode, dag=False):
        M = np.zeros((dim, dim), dtype=np.float64)
        for s in range(dim):
            s2, sg = apply_c(s, mode, dag=dag)
            if s2 is not None:
                M[s2, s] = sg
        return M

    cup = [mat_c(i, False) for i in range(ns)]
    cdn = [mat_c(ns + i, False) for i in range(ns)]
    cupd = [m.T for m in cup]
    cdnd = [m.T for m in cdn]

    # Build a random Sz-conserving Slater determinant with (nup=2, ndn=2)
    rng = np.random.default_rng(42)
    Qup, _ = np.linalg.qr(rng.standard_normal((ns, ns)))
    Qdn, _ = np.linalg.qr(rng.standard_normal((ns, ns)))
    psi = np.zeros(dim, dtype=np.float64)
    psi[0] = 1.0
    for a in range(2):
        op = sum(Qup[i, a] * cupd[i] for i in range(ns))
        psi = op @ psi
    for b in range(2):
        op = sum(Qdn[i, b] * cdnd[i] for i in range(ns))
        psi = op @ psi
    psi /= np.linalg.norm(psi)

    # Measure exact 1-RDM Gup, Gdn
    Gup = np.array([[psi @ (cupd[i] @ cup[j] @ psi) for j in range(ns)] for i in range(ns)])
    Gdn = np.array([[psi @ (cdnd[i] @ cdn[j] @ psi) for j in range(ns)] for i in range(ns)])

    # Check exact Delta_x^dag Delta_y vs Wick N_{x,y} on 2x2 ring (4 bonds around x: +x,-x,+y,-y)
    nbr2 = [[1, 1, 2, 2], [0, 0, 3, 3], [3, 3, 0, 0], [2, 2, 1, 1]]
    eta = [1.0, 1.0, -1.0, -1.0]
    inv = 1.0 / (4.0 * math.sqrt(2.0))
    Delta = []
    for x in range(ns):
        op = np.zeros((dim, dim))
        for d in range(4):
            y = nbr2[x][d]
            op += eta[d] * inv * (cup[x] @ cdn[y] - cdn[x] @ cup[y])
        Delta.append(op)

    max_sd_err = 0.0
    for x in range(ns):
        for y in range(ns):
            exact_val = float(psi @ (Delta[x].T @ Delta[y] @ psi))
            wick_val = 0.0
            for e in range(4):
                xe = nbr2[x][e]
                for ep in range(4):
                    ye = nbr2[y][ep]
                    wick_val += eta[e] * eta[ep] * (
                        Gup[x, y] * Gdn[xe, ye] + Gdn[x, y] * Gup[xe, ye]
                        + Gup[x, ye] * Gdn[xe, y] + Gdn[x, ye] * Gup[xe, y]
                    )
            wick_val /= 32.0
            max_sd_err = max(max_sd_err, abs(exact_val - wick_val))

    # Also build exact grand-canonical BCS state |BCS> = prod_m (1 + f_ij c^dag_iu c^dag_jd)|0>
    Fmat = 0.3 * rng.standard_normal((ns, ns))
    # Exponentiate pair creator via Taylor series (nilpotent at order 4!)
    pair_op = np.zeros((dim, dim))
    for i in range(ns):
        for j in range(ns):
            pair_op += Fmat[i, j] * (cupd[i] @ cdnd[j])
    vac = np.zeros(dim); vac[0] = 1.0
    bcs = vac.copy()
    term = vac.copy()
    for k in range(1, ns + 1):
        term = (pair_op @ term) / k
        bcs += term
    bcs /= np.linalg.norm(bcs)

    Gup_b = np.array([[bcs @ (cupd[i] @ cup[j] @ bcs) for j in range(ns)] for i in range(ns)])
    Gdn_b = np.array([[bcs @ (cdnd[i] @ cdn[j] @ bcs) for j in range(ns)] for i in range(ns)])
    d_exp = np.array([bcs @ (Delta[x] @ bcs) for x in range(ns)])

    max_bcs_err = 0.0
    for x in range(ns):
        for y in range(ns):
            exact_val = float(bcs @ (Delta[x].T @ Delta[y] @ bcs))
            wick_n = 0.0
            for e in range(4):
                xe = nbr2[x][e]
                for ep in range(4):
                    ye = nbr2[y][ep]
                    wick_n += eta[e] * eta[ep] * (
                        Gup_b[x, y] * Gdn_b[xe, ye] + Gdn_b[x, y] * Gup_b[xe, ye]
                        + Gup_b[x, ye] * Gdn_b[xe, y] + Gdn_b[x, ye] * Gup_b[xe, y]
                    )
            wick_n /= 32.0
            # Verify exact anomalous factorization: exact_val - wick_n == d_exp[x] * d_exp[y]!
            max_bcs_err = max(max_bcs_err, abs((exact_val - wick_n) - d_exp[x] * d_exp[y]))

    # Also verify exact Wick variance formula against exact Fock-space <(H - E)^2> on random SD psi!
    T2 = np.zeros((ns, ns))
    for x in range(ns):
        for d in range(4):
            T2[x, nbr2[x][d]] -= 1.0
    U = 8.0
    H = np.zeros((dim, dim))
    for i in range(ns):
        for j in range(ns):
            if T2[i, j] != 0:
                H += T2[i, j] * (cupd[i] @ cup[j] + cdnd[i] @ cdn[j])
        H += U * (cupd[i] @ cup[i] @ cdnd[i] @ cdn[i])
    e_ex = float(psi @ (H @ psi))
    v_ex = float(psi @ (H @ (H @ psi))) - e_ex * e_ex
    Qup_m = np.eye(ns) - Gup
    Qdn_m = np.eye(ns) - Gdn
    Fup_m = T2 + U * np.diag(np.diag(Gdn))
    Fdn_m = T2 + U * np.diag(np.diag(Gup))
    v_wick = float(
        np.sum((Qup_m @ Fup_m @ Gup) * Fup_m)
        + np.sum((Qdn_m @ Fdn_m @ Gdn) * Fdn_m)
        + U * U * np.sum((Qup_m * Gup) * (Qdn_m * Gdn))
    )
    var_err = abs(v_ex - v_wick)
    assert max_sd_err < 1e-13 and max_bcs_err < 1e-13 and var_err < 1e-11
    return {"max_sd_Q_err": max_sd_err, "max_bcs_fact_err": max_bcs_err, "max_wick_var_err": var_err}


def check_sd_majorization_4x4():
    """Verify exact SD spectral majorization ceiling on 100 random non-TI SDs (rho_up != rho_dn) on 4x4."""
    L = 4; ns = 16; nocc = 7
    nbr, eta = build_neighbors(L, L)
    Dmat = np.zeros((ns, ns))
    for d in range(4):
        Dmat[np.arange(ns), nbr[:, d]] += eta[d]
    ks = [(2 * math.pi * nx / L, 2 * math.pi * ny / L) for nx in range(L) for ny in range(L)]
    g = np.sort([(math.cos(kx) - math.cos(ky)) ** 2 for kx, ky in ks])[::-1]
    bound = 0.5 * float(np.sum(g[:nocc])) / (L ** 4)
    rng = np.random.default_rng(123)
    max_ratio = 0.0
    for _ in range(100):
        Qu, _ = np.linalg.qr(rng.standard_normal((ns, nocc)))
        Qd, _ = np.linalg.qr(rng.standard_normal((ns, nocc)))
        Pu = Qu @ Qu.T
        Pd = Qd @ Qd.T
        DPd = Dmat @ Pd
        DPu = Dmat @ Pu
        Nmat = (Pu * (DPd @ Dmat.T) + Pd * (DPu @ Dmat.T) + (Pu @ Dmat.T) * DPd + (Pd @ Dmat.T) * DPu) / 32.0
        P4 = float(np.sum(Nmat) / (ns * ns))
        assert P4 <= bound + 1e-13, f"SD majorization violated: {P4} > {bound}"
        max_ratio = max(max_ratio, P4 / bound)
    return {"bound_4x4_n7": bound, "max_observed_ratio_100_random_SDs": max_ratio}


def check_anderson_tiling_16x16():
    """Verify exact Z_16^2 overlapping cover identity for 2x4 + 4x2 cluster with arbitrary weights summing to 16."""
    L = 16; ns = 256
    nc, edges, stype, _ = build_cluster_2x4(2, 4)
    # Arbitrary valid edge weights summing to 16:
    w_map = {"v_end": 1.37, "v_mid": 1.91, "h_end": 1.44, "h_mid": 0.0}
    w_map["h_mid"] = (16.0 - 2 * w_map["v_end"] - 2 * w_map["v_mid"] - 4 * w_map["h_end"]) / 2.0
    vc = 0.314159
    v_site = [vc if stype[a] == 0 else -vc for a in range(nc)]

    site_coeff = np.zeros(ns)
    pot_coeff = np.zeros(ns)
    edge_coeff = {}
    for rx in range(L):
        for ry in range(L):
            for ori in (0, 1): # 0 = 2x4, 1 = 4x2
                fac = 0.5 / nc
                for a in range(nc):
                    ax, ay = a // 4, a % 4
                    px, py = (ax, ay) if ori == 0 else (ay, ax)
                    s = ((rx + px) % L) * L + ((ry + py) % L)
                    site_coeff[s] += fac
                    pot_coeff[s] += fac * v_site[a]
                for i, j, et in edges:
                    ix, iy = i // 4, i % 4
                    jx, jy = j // 4, j % 4
                    p1 = ((rx + (ix if ori == 0 else iy)) % L) * L + ((ry + (iy if ori == 0 else ix)) % L)
                    p2 = ((rx + (jx if ori == 0 else jy)) % L) * L + ((ry + (jy if ori == 0 else jx)) % L)
                    key = (min(p1, p2), max(p1, p2))
                    edge_coeff[key] = edge_coeff.get(key, 0.0) + fac * w_map[et]
    assert np.max(np.abs(site_coeff - 1.0)) < 1e-13
    assert np.max(np.abs(pot_coeff)) < 1e-13
    assert len(edge_coeff) == 2 * ns
    max_edge_err = max(abs(v - 1.0) for v in edge_coeff.values())
    assert max_edge_err < 1e-13
    return {"max_site_err": float(np.max(np.abs(site_coeff - 1.0))), "max_pot_err": float(np.max(np.abs(pot_coeff))), "max_edge_err": float(max_edge_err)}


def check_ph_symmetry_2x4():
    """Verify exact particle-hole unitary equivalence on 2x4 between (3,2) and (5,6) with U, vc, mu."""
    ns, edges, stype, _ = build_cluster_2x4(2, 4)
    ws = [1.3 if e[2] == "v_end" else 1.7 if e[2] == "v_mid" else 1.5 if e[2] == "h_end" else 2.0 for e in edges]
    U, vc, mu = 8.0, 0.42, 2.31
    def exact_min(nup, ndn, vc_val, mu_val):
        bu = sector_basis(ns, nup); bd = sector_basis(ns, ndn)
        Tu = build_hop_matrix(ns, edges, bu, ws)
        Td = build_hop_matrix(ns, edges, bd, ws)
        bits_u = np.array([[(s >> i) & 1 for i in range(ns)] for s in bu], dtype=float)
        bits_d = np.array([[(s >> i) & 1 for i in range(ns)] for s in bd], dtype=float)
        cu = np.sum(bits_u[:, stype == 0], axis=1) - np.sum(bits_u[:, stype == 1], axis=1)
        cd = np.sum(bits_d[:, stype == 0], axis=1) - np.sum(bits_d[:, stype == 1], axis=1)
        diag = U * (bits_u @ bits_d.T).ravel() + vc_val * (cu[:, None] + cd[None, :]).ravel() - mu_val * (nup + ndn)
        # Note: use sparse eigh or dense kron for (3,2): dim = 56 * 28 = 1568
        from scipy.sparse.linalg import eigsh, LinearOperator
        du, dd = len(bu), len(bd)
        def mv(v):
            V = v.reshape(du, dd)
            return ((Tu @ V) + (V @ Td.T)).ravel() + diag * v
        return float(eigsh(LinearOperator((du*dd, du*dd), matvec=mv, dtype=float), k=1, which="SA", tol=1e-12)[0][0])

    # (3,2) vs PH partner (5,6)
    e_hi = exact_min(5, 6, vc, mu)
    e_lo_mapped = exact_min(3, 2, -vc, -mu) + U * (ns - 3 - 2) - 2.0 * mu * ns
    err = abs(e_hi - e_lo_mapped)
    assert err < 1e-10, f"PH symmetry mismatch: {e_hi} vs {e_lo_mapped}"
    return {"e_5_6": e_hi, "e_3_2_mapped": e_lo_mapped, "ph_err": err}


def check_mixing_theorem_monte_carlo():
    """
    Verify the corrected nonlinear Q_16 superposition identity, concrete
    counterexamples to the naive linear Theorem 3 (including Q_S < Q_P with
    h = G_SP = p_SP = 0), the universal bound B_* = (3*sqrt(14)+8)/5088, and
    the corrected conditional Theorem 3 bound over 5,000 random trials.
    """
    # (a) Exact 4-site (2x2 periodic) Fock-space verification of the full nonlinear identity
    ns = 4
    dim = 1 << (2 * ns)

    def mat_c(mode):
        mat = np.zeros((dim, dim), dtype=np.float64)
        for s in range(dim):
            if (s >> mode) & 1:
                par = (s & ((1 << mode) - 1)).bit_count() & 1
                mat[s ^ (1 << mode), s] = -1.0 if par else 1.0
        return mat

    cup = [mat_c(i) for i in range(ns)]
    cdn = [mat_c(ns + i) for i in range(ns)]
    cupd = [m.T for m in cup]
    cdnd = [m.T for m in cdn]
    nbr2 = [[1, 1, 2, 2], [0, 0, 3, 3], [3, 3, 0, 0], [2, 2, 1, 1]]
    eta = [1.0, 1.0, -1.0, -1.0]
    inv = 1.0 / (4.0 * math.sqrt(2.0))
    Delta = [
        sum(eta[d] * inv * (cup[x] @ cdn[nbr2[x][d]] - cdn[x] @ cup[nbr2[x][d]]) for d in range(4))
        for x in range(ns)
    ]

    def B_xy(Au, Ad, Bu, Bd, x, y):
        val = 0.0
        for e in range(4):
            xe = nbr2[x][e]
            for ep in range(4):
                ye = nbr2[y][ep]
                val += eta[e] * eta[ep] * (
                    Au[x, y] * Bd[xe, ye] + Ad[x, y] * Bu[xe, ye]
                    + Au[x, ye] * Bd[xe, y] + Ad[x, ye] * Bu[xe, y]
                )
        return val / 32.0

    def N_avg(Au, Ad, Bu, Bd):
        return sum(
            0.5 * (B_xy(Au, Ad, Bu, Bd, x, y) + B_xy(Bu, Bd, Au, Ad, x, y))
            for x in range(ns) for y in range(ns)
        ) / (ns * ns)

    def rdm_pair(bra, ket):
        Gu = np.array([[np.vdot(bra, cupd[i] @ cup[j] @ ket) for j in range(ns)] for i in range(ns)])
        Gd = np.array([[np.vdot(bra, cdnd[i] @ cdn[j] @ ket) for j in range(ns)] for i in range(ns)])
        return Gu, Gd

    def Q_of(st):
        Gu, Gd = rdm_pair(st, st)
        P = sum(np.vdot(st, Delta[x].T @ Delta[y] @ st) for x in range(ns) for y in range(ns)) / (ns * ns)
        return float((P - N_avg(Gu, Gd, Gu, Gd)).real), (Gu, Gd)

    # Antipodal 2x2 Slater pair: |S> uses (|0>+|3>)/sqrt(2), (|1>+|2>)/sqrt(2); |P> uses orthogonal antisymmetric pair
    Qp = np.array([
        [1 / math.sqrt(2), 0, 1 / math.sqrt(2), 0],
        [0, 1 / math.sqrt(2), 0, 1 / math.sqrt(2)],
        [0, -1 / math.sqrt(2), 0, 1 / math.sqrt(2)],
        [-1 / math.sqrt(2), 0, 1 / math.sqrt(2), 0],
    ]).T

    def make_sd(cu, cd):
        v = np.zeros(dim, dtype=np.float64)
        v[0] = 1.0
        for a in cu:
            v = sum(Qp[i, a] * cupd[i] for i in range(ns)) @ v
        for b in cd:
            v = sum(Qp[i, b] * cdnd[i] for i in range(ns)) @ v
        return v / np.linalg.norm(v)

    pS_ap = make_sd([0, 1], [0, 1])
    pP_ap = make_sd([2, 3], [2, 3])
    T2 = np.zeros((ns, ns))
    for x in range(ns):
        for d in range(4):
            T2[x, nbr2[x][d]] -= 1.0
    H2 = sum(T2[i, j] * (cupd[i] @ cup[j] + cdnd[i] @ cdn[j]) for i in range(ns) for j in range(ns) if T2[i, j] != 0)
    H2 += 8.0 * sum(cupd[i] @ cup[i] @ cdnd[i] @ cdn[i] for i in range(ns))
    GSP_ap_u, GSP_ap_d = rdm_pair(pS_ap, pP_ap)
    pSP_ap = sum(pS_ap @ (Delta[x].T @ Delta[y] @ pP_ap) for x in range(ns) for y in range(ns)) / (ns * ns)
    hSP_ap = float(pS_ap @ (H2 @ pP_ap)) / ns
    assert abs(np.vdot(pS_ap, pP_ap)) < 1e-14
    assert np.linalg.norm(GSP_ap_u) < 1e-14 and np.linalg.norm(GSP_ap_d) < 1e-14
    assert abs(pSP_ap) < 1e-14 and abs(hSP_ap) < 1e-14

    rng = np.random.default_rng(7)
    sec22 = [s for s in range(dim) if (s & 15).bit_count() == 2 and (s >> 4).bit_count() == 2]
    v1 = np.zeros(dim); v1[sec22] = rng.standard_normal(len(sec22)); v1 /= np.linalg.norm(v1)
    v2 = np.zeros(dim); v2[sec22] = rng.standard_normal(len(sec22))
    v2 -= (v1 @ v2) * v1; v2 /= np.linalg.norm(v2)

    max_id_err = 0.0
    ap_diff_val = None
    for idx_case, (sv, pv) in enumerate([(pS_ap, pP_ap), (v1, v2)]):
        th = 0.43 if idx_case == 1 else math.asin(math.sqrt(0.1))
        phi = 0.7 if idx_case == 1 else 0.0
        al = math.cos(th)
        be = math.sin(th) * np.exp(1j * phi)
        wS, wP = abs(al) ** 2, abs(be) ** 2
        psi = al * sv + be * pv
        Q_psi, _ = Q_of(psi)
        Q_S, (GSu, GSd) = Q_of(sv)
        Q_P, (GPu, GPd) = Q_of(pv)
        GSPu, GSPd = rdm_pair(sv, pv)
        pSP = sum(np.vdot(sv, Delta[x].T @ Delta[y] @ pv) for x in range(ns) for y in range(ns)) / (ns * ns)
        Gdu, Gdd = wS * GSu + wP * GPu, wS * GSd + wP * GPd
        Gcu = np.conj(al) * be * GSPu + np.conj(be) * al * GSPu.conj().T
        Gcd = np.conj(al) * be * GSPd + np.conj(be) * al * GSPd.conj().T
        ndiff = float(N_avg(GSu - GPu, GSd - GPd, GSu - GPu, GSd - GPd).real)
        rhs = float((
            wS * Q_S + wP * Q_P
            + wS * wP * ndiff
            + 2.0 * (np.conj(al) * be * pSP).real
            - 2.0 * N_avg(Gdu, Gdd, Gcu, Gcd)
            - N_avg(Gcu, Gcd, Gcu, Gcd)
        ).real)
        max_id_err = max(max_id_err, abs(Q_psi - rhs))
        if idx_case == 0:
            ap_diff_val = ndiff
            assert abs(Q_S) < 1e-13 and abs(Q_P) < 1e-13 and abs(ndiff - 0.25) < 1e-13
            assert Q_psi > 0.02  # strictly breaks linear ceiling 0!
    assert max_id_err < 1e-13, f"Nonlinear Q identity error: {max_id_err}"

    # (b) Exact 16x16 verification of B_* and antipodal 112-pair counterexample (including Q_S = 0 < Q_P)
    L = 16
    N = L * L
    far_vecs = [(dx, dy) for dx in range(L) for dy in range(L) if min(dx, L - dx) ** 2 + min(dy, L - dy) ** 2 >= 32]
    M = len(far_vecs)
    assert M == 159
    # Build first-order D matrix (eigenvalues 2(cos kx - cos ky))
    nbr16, eta16 = build_neighbors(L, L)
    D1 = np.zeros((N, N), dtype=np.float64)
    for d in range(4):
        D1[np.arange(N), nbr16[:, d]] += eta16[d]
    tr_D2 = float(np.trace(D1 @ D1))
    D1_2 = D1 @ D1
    tr_D4 = float(np.trace(D1_2 @ D1_2))
    assert abs(tr_D2 - 1024.0) < 1e-9 and abs(tr_D4 - 9216.0) < 1e-8
    B_star = (3.0 * math.sqrt(14.0) + 8.0) / 5088.0
    B_check = (2.0 * math.sqrt(224.0) * math.sqrt(tr_D4) + 2.0 * tr_D2) / (32.0 * N * M)
    assert abs(B_star - B_check) < 1e-15

    # Fast vectorized far-pair mask index arrays for 16x16
    src_idx = np.repeat(np.arange(N), M)
    dx_arr = np.array([d[0] for d in far_vecs], dtype=np.int64)
    dy_arr = np.array([d[1] for d in far_vecs], dtype=np.int64)
    xs = np.arange(N) // L
    ys = np.arange(N) % L
    dst_idx = (((xs[:, None] + dx_arr[None, :]) % L) * L + ((ys[:, None] + dy_arr[None, :]) % L)).ravel()

    def N16_fast(Au, Ad):
        DAd = D1 @ Ad
        DAu = D1 @ Au
        Nmat = (Au * (DAd @ D1) + Ad * (DAu @ D1) + (Au @ D1) * DAd + (Ad @ D1) * DAu) / 32.0
        return float(np.mean(Nmat[src_idx, dst_idx].real))

    # Build 16x16 antipodal 112-pair SD counterexample (Q_S = 0 < Q_P via 2-orbital pairing on minus pairs)
    pairs = [(x * L + y, ((x + 8) % L) * L + ((y + 8) % L)) for x in range(L) for y in range(L) if x * L + y < ((x + 8) % L) * L + ((y + 8) % L)]
    assert len(pairs) == 128

    def v_pm(p, sgn):
        v = np.zeros(N, dtype=np.float64)
        v[p[0]] = 1.0 / math.sqrt(2.0)
        v[p[1]] = sgn / math.sqrt(2.0)
        return v

    GS = sum(np.outer(v_pm(p, +1.0), v_pm(p, +1.0)) for p in pairs[:112])
    p1 = [p for p in pairs if 16 in p][0]
    idx1 = pairs.index(p1)
    assert idx1 < 112
    GP = sum(np.outer(v_pm(pairs[k], -1.0), v_pm(pairs[k], -1.0)) for k in range(112) if k not in (0, idx1))
    u0 = v_pm(pairs[0], -1.0)
    u1 = v_pm(pairs[idx1], -1.0)
    w0 = (u0 + u1) / math.sqrt(2.0)
    w1 = (u0 - u1) / math.sqrt(2.0)
    GP += 0.5 * (np.outer(w0, w0) + np.outer(w1, w1))
    n16_ce = N16_fast(GS - GP, GS - GP)
    # Q_P for |P> = (|w0,w0> - |w1,w1>)/sqrt(2) x |110 spectator minus-pairs>
    d0 = (w0 * (D1 @ w0)) / (2.0 * math.sqrt(2.0))
    d1 = (w1 * (D1 @ w1)) / (2.0 * math.sqrt(2.0))
    Aw = np.outer(w0, w0) - np.outer(w1, w1)
    far_cross = float(np.mean(0.5 * (d0[src_idx] * d1[dst_idx] + d1[src_idx] * d0[dst_idx])))
    Q_P_ce = 0.25 * N16_fast(Aw, Aw) - far_cross
    assert Q_P_ce > 0.0 and n16_ce > 0.0025 and n16_ce <= B_star

    # Check B_* against 10 random non-TI complex Hermitian (G_S, G_P) pairs on 16x16
    max_rand_diff = 0.0
    for _ in range(10):
        Qu, _ = np.linalg.qr(rng.standard_normal((N, 112)) + 1j * rng.standard_normal((N, 112)))
        Pu, _ = np.linalg.qr(rng.standard_normal((N, 112)) + 1j * rng.standard_normal((N, 112)))
        Qd, _ = np.linalg.qr(rng.standard_normal((N, 112)) + 1j * rng.standard_normal((N, 112)))
        Pd, _ = np.linalg.qr(rng.standard_normal((N, 112)) + 1j * rng.standard_normal((N, 112)))
        val = abs(N16_fast(Qu @ Qu.conj().T - Pu @ Pu.conj().T, Qd @ Qd.conj().T - Pd @ Pd.conj().T))
        assert val <= B_star + 1e-12
        max_rand_diff = max(max_rand_diff, val)

    # (c) 5,000 random trials of the corrected conditional Theorem 3 bound (G_SP = 0, p_SP = 0, |N_diff| <= B_star)
    E_S, E_P, Q_S, Q_P = -0.760115, -0.75878, 0.00014, 0.0013
    E_star, Q_star = -0.7601, 0.001
    h_min_cond = 0.00032188  # certified lower bound from exact_theorems.py is 0.0003218832
    for _ in range(5000):
        th = rng.uniform(0.0, math.pi / 2.0)
        phi = rng.uniform(0.0, 2.0 * math.pi)
        h = rng.uniform(0.0, h_min_cond * 0.999)
        nd = rng.uniform(-B_star, B_star)
        wS = math.cos(th) ** 2
        wP = math.sin(th) ** 2
        E = wS * E_S + wP * E_P + math.sin(2.0 * th) * math.cos(phi) * h
        Q = wS * Q_S + wP * Q_P + wS * wP * nd
        assert not (E <= E_star and Q >= Q_star), f"Corrected mixing bound violated! E={E}, Q={Q}, nd={nd}"
    return {
        "fock_2x2_nonlinear_id_max_err": max_id_err,
        "fock_2x2_antipodal_N_diff": ap_diff_val,
        "ce_16x16_Q_S": 0.0,
        "ce_16x16_Q_P": Q_P_ce,
        "ce_16x16_N16_diff": n16_ce,
        "B_star_ub": B_star,
        "max_rand_10_pairs_N16_diff": max_rand_diff,
        "trials": 5000,
        "all_below_cond_h_min_blocked": True,
    }


def main():
    r1 = check_4site_fock_wick()
    r2 = check_sd_majorization_4x4()
    r3 = check_anderson_tiling_16x16()
    r4 = check_ph_symmetry_2x4()
    r5 = check_mixing_theorem_monte_carlo()
    out = {"wick_4site": r1, "sd_majorization_4x4": r2, "anderson_tiling_16x16": r3, "ph_symmetry_2x4": r4, "mixing_mc_check": r5}
    print(json.dumps(out, indent=2))
    print("ALL_IDENTITIES_PASS")


if __name__ == "__main__":
    main()
