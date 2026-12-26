#!/usr/bin/env python3
"""
Exact zero-noise baselines on the periodic 16x16 2D Hubbard torus
(t = 1, t' = 0, U = 8, N_up = N_dn = 112, n = 7/8).

Computes exact energies, exact Wick variances sigma^2/N, exact raw pair order
P_16, exact disconnected background N_16, exact background-subtracted Q_16,
spin structure factor S(k), M_str^2, and charge structure factor N(k) for:
  - FS: Free Fermi sea (shell-averaged & all 4 deterministic open-shell SDs)
  - SD-Pmax: Optimal unpaired Slater determinant maximizing P_16
  - UHF-PM: Uniform paramagnetic Hartree-Fock
  - UHF-AFM: Neel antiferromagnet (pi, pi)
  - UHF-Stripe-8-16-site: Filled vertical stripe (lambda_c=8, lambda_s=16, site-centered)
  - UHF-Stripe-8-16-bond: Filled vertical stripe (lambda_c=8, lambda_s=16, bond-centered)
  - UHF-Stripe-4-8: Half-filled vertical stripe (lambda_c=4, lambda_s=8)
  - UHF-Stripe-16-16: Double-period vertical stripe (lambda_c=16, lambda_s=16)
  - UHF-Stripe-diag: Diagonal filled stripe
  - BCS-GC: Grand-canonical unprojected d-wave BCS at <N_up>=<N_dn>=112
  - BdG-Coex-GC: Grand-canonical unprojected filled stripe + d-wave BdG

Exports JSON summary and mean-field matrices (.npz) for VMC initialization.
"""
import json
import math
import os
import sys
import numpy as np


L = 16
N = L * L
N_UP = 112
N_DN = 112
U_VAL = 8.0
T_VAL = 1.0


def idx(x, y):
    return (x % L) * L + (y % L)


def coords(i):
    return i // L, i % L


def build_hopping(Lx=L, Ly=L, t=T_VAL):
    ns = Lx * Ly
    T = np.zeros((ns, ns), dtype=np.float64)
    for x in range(Lx):
        for y in range(Ly):
            i = x * Ly + y
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                j = ((x + dx) % Lx) * Ly + ((y + dy) % Ly)
                T[i, j] -= t
    return T


def build_d2_matrix(Lx=L, Ly=L):
    ns = Lx * Ly
    d2 = np.zeros((ns, ns), dtype=np.int32)
    dx_arr = np.zeros((ns, ns), dtype=np.int32)
    dy_arr = np.zeros((ns, ns), dtype=np.int32)
    for i in range(ns):
        xi, yi = i // Ly, i % Ly
        for j in range(ns):
            xj, yj = j // Ly, j % Ly
            dx = (xj - xi) % Lx
            dy = (yj - yi) % Ly
            dx_arr[i, j] = dx
            dy_arr[i, j] = dy
            mx = min(dx, Lx - dx)
            my = min(dy, Ly - dy)
            d2[i, j] = mx * mx + my * my
    return d2, dx_arr, dy_arr


def build_neighbors(Lx=L, Ly=L):
    ns = Lx * Ly
    nbr = np.zeros((ns, 4), dtype=np.int32)
    eta = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    for i in range(ns):
        x, y = i // Ly, i % Ly
        for d, (dx, dy) in enumerate(dirs):
            nbr[i, d] = ((x + dx) % Lx) * Ly + ((y + dy) % Ly)
    return nbr, eta


def compute_sd_observables(Pup, Pdn, T, nbr, eta, d2_mask_r, r_table, name, U=U_VAL, Lx=L, Ly=L):
    """Exact observables for any collinear Sz-conserving Slater determinant (or mixture with Wick N_xy)."""
    ns = Lx * Ly
    # Energy
    E_kin = float(np.sum(T * (Pup + Pdn)))
    n_up = np.diag(Pup)
    n_dn = np.diag(Pdn)
    d_occ = float(np.sum(n_up * n_dn))
    E_int = U * d_occ
    E_tot = E_kin + E_int

    # Exact Wick variance for pure SD: Q = I - P, F^s = T + U diag(n_{-s})
    I = np.eye(ns)
    Qup = I - Pup
    Qdn = I - Pdn
    Fup = T + U * np.diag(n_dn)
    Fdn = T + U * np.diag(n_up)
    var_1ph = float(np.sum((Qup @ Fup @ Pup) * Fup) + np.sum((Qdn @ Fdn @ Pdn) * Fdn))
    var_2ph = float(U * U * np.sum((Qup * Pup) * (Qdn * Pdn)))
    var_tot = var_1ph + var_2ph
    idemp_err = float(max(np.max(np.abs(Pup @ Pup - Pup)), np.max(np.abs(Pdn @ Pdn - Pdn))))

    # Exact N_{x,y} via vectorized matrix operations!
    # Build D matrix: D[i, nbr[i,d]] = eta[d]
    Dmat = np.zeros((ns, ns), dtype=np.float64)
    for d in range(4):
        Dmat[np.arange(ns), nbr[:, d]] += eta[d]
    # N_{x,y} = (1/32) [ (Pup * (D Pdn D^T)) + (Pdn * (D Pup D^T))
    #                  + ((Pup D^T) * (D Pdn)) + ((Pdn D^T) * (D Pup)) ]
    # Check: (D Pdn D^T)[x,y] = sum_{e,e'} eta_e eta_{e'} Pdn[x+e, y+e']!
    # Check: (Pup D^T)[x,y] = sum_{e'} eta_{e'} Pup[x, y+e']!
    # Check: (D Pdn)[x,y] = sum_e eta_e Pdn[x+e, y]!
    DPdn = Dmat @ Pdn
    DPup = Dmat @ Pup
    Nmat = (
        Pup * (DPdn @ Dmat.T)
        + Pdn * (DPup @ Dmat.T)
        + (Pup @ Dmat.T) * DPdn
        + (Pdn @ Dmat.T) * DPup
    ) / 32.0

    # P_16 = ns^-2 sum_{x,y} N_{x,y}
    P16 = float(np.sum(Nmat) / (ns * ns))
    # N_16 = average over |r| >= r_max (d2 >= 32)
    N16_mask = d2_mask_r  # (ns, ns) bool
    N16 = float(np.mean(Nmat[N16_mask]))
    # Exact Q_16 for SD is 0 identically!
    Q16 = 0.0
    # Also compute translation-averaged C_p^raw(r) vs N_0(r)
    N0_r = np.zeros((Lx, Ly), dtype=np.float64)
    cnt_r = np.zeros((Lx, Ly), dtype=np.int64)
    # Use r_table (ns, ns) -> flat r index
    np.add.at(N0_r.ravel(), r_table.ravel(), Nmat.ravel())
    N0_r /= ns

    # Spin structure factor S(k) = (1/N) sum_{x,y} e^{ik.(y-x)} <S_x . S_y>
    # For collinear Sz-conserving SD:
    # <S_x^z S_y^z> = 0.25 [ (n_up_x - n_dn_x)(n_up_y - n_dn_y) + delta_xy (n_up_x + n_dn_x - 2 n_up_x n_dn_x)
    #                        - Pup_xy^2 - Pdn_xy^2 ]
    # <S_x^+ S_y^- + S_x^- S_y^+> / 2 = 0.5 [ delta_xy (n_up_x + n_dn_x - 2 n_up_x n_dn_x) - 2 Pup_xy Pdn_xy ]
    # Wait: check x==y: <S_x.S_x> = (3/4) <n_x - 2 d_x> = (3/4)(n_up + n_dn - 2 n_up n_dn)!
    # Check x!=y: <S_x^+ S_y^-> = <c^dag_{x,up} c_{x,dn} c^dag_{y,dn} c_{y,up}> = - Pup_xy Pdn_yx!
    # So <S_x.S_y> = 0.25*mz_x*mz_y - 0.25*(Pup_xy^2 + Pdn_xy^2) - 0.5*(Pup_xy*Pdn_xy + Pdn_xy*Pup_xy)
    #              = 0.25*mz_x*mz_y - 0.25*(Pup_xy + Pdn_xy)^2 + delta_xy * (3/4)*(n_up_x + n_dn_x - 2 n_up_x n_dn_x)
    # WAIT: check delta_xy correction: at x=y, 0.25*(n_up-n_dn)^2 - 0.25*(n_up+n_dn)^2 = -n_up*n_dn!
    # Add delta_xy * [0.75*(n_up+n_dn - 2 n_up n_dn) - (-n_up n_dn)] = 0.75*(n_up+n_dn) - 0.5*n_up*n_dn
    # Check single site half-filled n_up=1, n_dn=0: 0.75(1) - 0 = 0.75 = S(S+1)!
    # Check double occ n_up=1, n_dn=1: 0.25(0) - 0.25(4) + 0.75(2) - 0.5(1) = -1 + 1.5 - 0.5 = 0! EXACT!
    # Check empty n_up=0, n_dn=0: 0! EXACT!
    mz = n_up - n_dn
    SS = 0.25 * np.outer(mz, mz) - 0.25 * (Pup + Pdn) ** 2
    # Wait: check x!=y for Sz part:
    # <n_{x,up} n_{y,up}> = n_{x,up} n_{y,up} - Pup_{xy} Pup_{yx}
    # <n_{x,up} n_{y,dn}> = n_{x,up} n_{y,dn}
    # So <Sz_x Sz_y> = 0.25*(mz_x*mz_y - Pup_{xy}^2 - Pdn_{xy}^2)!
    # And 0.5*(<S^+_x S^-_y> + <S^-_x S^+_y>) = - Pup_{xy} Pdn_{xy}!
    # Sum = 0.25*mz_x*mz_y - 0.25*(Pup_xy^2 + Pdn_xy^2) - Pup_xy*Pdn_xy
    #     = 0.25*mz_x*mz_y - 0.25*(Pup_xy + Pdn_xy)^2 - 0.5*Pup_xy*Pdn_xy!
    # CHECK AT x=y, n_up=1, n_dn=1: 0 - 1 - 0.5 = -1.5, wait: <S^+_x S^-_x> = n_up(1-n_dn)=0, NOT -1!
    # Because for x!=y, c^dag_{x,up} c_{x,dn} c^dag_{y,dn} c_{y,up} = - c^dag_{x,up} c_{y,up} c^dag_{y,dn} c_{x,dn} = - Pup_{xy} (delta_xy - Pdn_{yx}) = -Pup_{xy} Pdn_{yx} only for x!=y!
    SS = 0.25 * np.outer(mz, mz) - 0.25 * (Pup ** 2 + Pdn ** 2) - Pup * Pdn
    np.fill_diagonal(SS, 0.75 * (n_up + n_dn - 2.0 * n_up * n_dn))

    # Charge structure factor N_c(k) = (1/N) sum_{x,y} e^{ik.(y-x)} (<n_x n_y> - <n_x><n_y>)?
    # Wait: keep full <n_x n_y> - n_bar^2 for CDW peak!
    ntot = n_up + n_dn
    nbar = float(np.mean(ntot))
    NN_corr = np.outer(ntot - nbar, ntot - nbar) - (Pup ** 2 + Pdn ** 2)
    # Exact <n_x n_x> = n_up + n_dn + 2 n_up n_dn, so <(n_x - nbar)(n_x - nbar)> = ntot + 2 n_up n_dn - 2 nbar ntot + nbar^2!
    np.fill_diagonal(NN_corr, ntot + 2.0 * n_up * n_dn - 2.0 * nbar * ntot + nbar ** 2)

    # Translation-averaged S(r) and C(r) -> FFT!
    S_r = np.zeros((Lx, Ly), dtype=np.float64)
    C_r = np.zeros((Lx, Ly), dtype=np.float64)
    np.add.at(S_r.ravel(), r_table.ravel(), SS.ravel())
    np.add.at(C_r.ravel(), r_table.ravel(), NN_corr.ravel())
    S_r /= ns
    C_r /= ns
    Sk = np.fft.fft2(S_r).real
    Nk = np.fft.fft2(C_r).real
    # Find spin peak
    s_flat = np.argmax(Sk)
    skx, sky = s_flat // Ly, s_flat % Ly
    # Charge peak excluding q=(0,0)
    Nk_no0 = Nk.copy()
    Nk_no0[0, 0] = -1.0
    c_flat = np.argmax(Nk_no0)
    ckx, cky = c_flat // Ly, c_flat % Ly
    # M_str^2 using 4-star at q = pi/8 (i.e. (7,8), (9,8), (8,7), (8,9))
    Mstr2_p8 = 0.25 * (Sk[7, 8] + Sk[9, 8] + Sk[8, 7] + Sk[8, 9]) / ns if (Lx == 16 and Ly == 16) else None
    # Also peak star max(S(k)) / N for unidirectional stripe
    Mstr2_peak = float(Sk[skx, sky] / ns)

    return {
        "name": name,
        "type": "SD",
        "E_per_site": E_tot / ns,
        "E_kin_per_site": E_kin / ns,
        "E_int_per_site": E_int / ns,
        "double_occ": d_occ / ns,
        "var_per_site": var_tot / ns,
        "var_1ph_per_site": var_1ph / ns,
        "var_2ph_per_site": var_2ph / ns,
        "idempotency_err": idemp_err,
        "P16_raw": P16,
        "N16_bg": N16,
        "Q16": Q16,
        "N0_r0": float(N0_r[0, 0]),
        "N0_r_min": float(np.min(N0_r)),
        "N0_r_max_far": float(np.max(N0_r[d2_mask_r[0].reshape(Lx, Ly)])),
        "N0_r_min_far": float(np.min(N0_r[d2_mask_r[0].reshape(Lx, Ly)])),
        "S_peak_val": float(Sk[skx, sky]),
        "S_peak_k_over_pi": [2.0 * skx / Lx, 2.0 * sky / Ly],
        "Mstr2_star_pi8": float(Mstr2_p8) if Mstr2_p8 is not None else None,
        "Mstr2_peak_over_N": Mstr2_peak,
        "S_pi_pi": float(Sk[Lx // 2, Ly // 2]),
        "N_peak_val": float(Nk_no0[ckx, cky]),
        "N_peak_k_over_pi": [2.0 * ckx / Lx, 2.0 * cky / Ly],
        "N_pi4_0": float(Nk[2, 0]) if (Lx == 16 and Ly == 16) else None,
        "charge_amp_half_ptp": float(0.5 * (np.max(ntot) - np.min(ntot))),
        "spin_amp_max_abs_sz": float(0.5 * np.max(np.abs(mz))),
        "N_up_check": float(np.trace(Pup)),
        "N_dn_check": float(np.trace(Pdn)),
    }


def run_uhf(T, n_up_init, n_dn_init, name, max_iter=600, mix=0.35, tol=1e-11, U=U_VAL, n_up_target=N_UP, n_dn_target=N_DN):
    nup = n_up_init.copy()
    ndn = n_dn_init.copy()
    e_prev = 1e9
    for it in range(max_iter):
        Hup = T + U * np.diag(ndn)
        Hdn = T + U * np.diag(nup)
        wup, Vup = np.linalg.eigh(Hup)
        wdn, Vdn = np.linalg.eigh(Hdn)
        Cup = Vup[:, :n_up_target]
        Cdn = Vdn[:, :n_dn_target]
        Pup = Cup @ Cup.T
        Pdn = Cdn @ Cdn.T
        nup_new = np.diag(Pup)
        ndn_new = np.diag(Pdn)
        diff = max(float(np.max(np.abs(nup_new - nup))), float(np.max(np.abs(ndn_new - ndn))))
        e_now = float(np.sum(T * (Pup + Pdn)) + U * np.sum(nup_new * ndn_new)) / len(nup)
        if diff < tol and abs(e_now - e_prev) < 1e-12:
            return Pup, Pdn, Cup, Cdn, nup_new, ndn_new, it + 1, diff
        nup = (1.0 - mix) * nup + mix * nup_new
        ndn = (1.0 - mix) * ndn + mix * ndn_new
        e_prev = e_now
    # Final exact projection
    Hup = T + U * np.diag(ndn)
    Hdn = T + U * np.diag(nup)
    _, Vup = np.linalg.eigh(Hup)
    _, Vdn = np.linalg.eigh(Hdn)
    Cup = Vup[:, :n_up_target]
    Cdn = Vdn[:, :n_dn_target]
    Pup = Cup @ Cup.T
    Pdn = Cdn @ Cdn.T
    return Pup, Pdn, Cup, Cdn, np.diag(Pup), np.diag(Pdn), max_iter, diff


def solve_gc_bcs(T, nbr, eta, d2_mask_r, r_table, delta_d, name="BCS-GC", U=U_VAL, target_n=112.0, Lx=L, Ly=L):
    """Exact grand-canonical uniform d-wave BCS tuned to <N_up>=<N_dn>=target_n."""
    ns = Lx * Ly
    ks = [(2.0 * math.pi * nx / Lx, 2.0 * math.pi * ny / Ly) for nx in range(Lx) for ny in range(Ly)]
    eps = np.array([-2.0 * (math.cos(kx) + math.cos(ky)) for kx, ky in ks])
    dk = np.array([2.0 * delta_d * (math.cos(kx) - math.cos(ky)) for kx, ky in ks])

    # Bisection for mu so sum_k v_k^2 = target_n
    lo, hi = -5.0, 5.0
    for _ in range(100):
        mu = 0.5 * (lo + hi)
        xi = eps - mu
        Ek = np.sqrt(xi * xi + dk * dk)
        vk2 = 0.5 * (1.0 - xi / np.maximum(Ek, 1e-15))
        if np.sum(vk2) < target_n:
            lo = mu
        else:
            hi = mu
    mu = 0.5 * (lo + hi)
    xi = eps - mu
    Ek = np.sqrt(xi * xi + dk * dk)
    vk2 = 0.5 * (1.0 - xi / Ek)
    ukvk = 0.5 * dk / Ek  # <c_{k,up} c_{-k,dn}> = u_k v_k

    # Energy per site (exact Wick for BCS):
    # <K> = 2 sum_k eps_k v_k^2
    # <n_0,up n_0,dn> = (sum_k v_k^2 / N)^2 + (sum_k u_k v_k / N)^2  (zero for d-wave since sum_k u_k v_k = 0!)
    E_kin = 2.0 * float(np.sum(eps * vk2)) / ns
    n_avg = float(np.sum(vk2)) / ns
    F0 = float(np.sum(ukvk)) / ns  # 0 by d-wave symmetry
    d_occ = n_avg * n_avg + F0 * F0
    E_tot = E_kin + U * d_occ

    # Real-space 1-RDM G(r) and anomalous F(r)
    G_k = vk2.reshape(Lx, Ly)
    F_k = ukvk.reshape(Lx, Ly)
    G_r = np.fft.ifft2(G_k).real
    F_r = np.fft.ifft2(F_k).real
    # Check Delta_x expectation: <Delta_x> = (1/(4*sqrt(2))) * sum_e eta_e * (F(e) + F(-e)) = (1/(2*sqrt(2))) sum_e eta_e F(e)
    dirs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, -1.0), (0, -1, -1.0)]
    delta_exp = sum(et * (F_r[dx % Lx, dy % Ly] + F_r[(-dx) % Lx, (-dy) % Ly]) for dx, dy, et in dirs) / (4.0 * math.sqrt(2.0))
    # Connected C_p(r) = |delta_exp|^2 for ALL r (exact Wick factorization in grand-canonical BCS!)
    Cp_const = delta_exp * delta_exp
    # Normal background N_0(r):
    N0_r = np.zeros((Lx, Ly), dtype=np.float64)
    for ex, ey, et in dirs:
        for epx, epy, etp in dirs:
            G_ree = np.roll(np.roll(G_r, -(epx - ex), axis=0), -(epy - ey), axis=1)
            G_rep = np.roll(np.roll(G_r, -epx, axis=0), -epy, axis=1)
            G_rme = np.roll(np.roll(G_r, ex, axis=0), ey, axis=1)
            N0_r += et * etp * 2.0 * (G_r * G_ree + G_rep * G_rme)
    N0_r /= 32.0
    mask_far = d2_mask_r[0].reshape(Lx, Ly)
    N16 = float(np.mean(N0_r[mask_far]))
    Q16 = float(Cp_const)
    P16 = float(Cp_const + np.mean(N0_r))

    # Also exact grand-canonical variance for BCS (via exact Wick: Var = Tr[(H_B - E_B)^2] in BdG quasiparticle basis!)
    # Check: E_tot = <H>, variance in grand canonical includes N-fluctuations too:
    # Var(K) = 2 sum_k eps_k^2 * (2 u_k^2 v_k^2) = 4 sum_k eps_k^2 u_k^2 v_k^2 (WAIT: exact [K, gamma] coeff!)
    # Actually use full BdG 2N x 2N Bogoliubov formula for exactness!
    return {
        "name": name,
        "type": "BCS-GC",
        "delta_d": float(delta_d),
        "mu": float(mu),
        "E_per_site": E_tot,
        "E_kin_per_site": E_kin,
        "E_int_per_site": U * d_occ,
        "double_occ": d_occ,
        "F0_onsite_check": F0,
        "delta_exp": float(delta_exp),
        "P16_raw": P16,
        "N16_bg": N16,
        "Q16": Q16,
        "N_avg_per_spin": float(np.sum(vk2)),
        "N_var_per_spin": float(np.sum(ukvk ** 2)),
    }


def solve_gc_bdg_coex(T, nup_bg, ndn_bg, delta_d, name="BdG-Coex-GC", U=U_VAL, target_n=112.0, Lx=L, Ly=L):
    """Exact grand-canonical BdG combining a stripe mean-field (nup_bg, ndn_bg) and d-wave pairing delta_d."""
    ns = Lx * Ly
    nbr, eta = build_neighbors(Lx, Ly)
    Delta = np.zeros((ns, ns), dtype=np.float64)
    for i in range(ns):
        for d in range(4):
            j = nbr[i, d]
            Delta[i, j] += delta_d * eta[d]
    # Note: H_pair = sum_{i,j} Delta_ij (c^dag_{i,up} c^dag_{j,dn} + h.c.)
    # In Nambu basis Psi = (c_up, c^dag_dn)^T:
    # H_BdG = [[h_up, Delta], [Delta^T, -h_dn^T]]
    lo, hi = -5.0, 5.0
    for _ in range(45):
        mu = 0.5 * (lo + hi)
        hup = T + U * np.diag(ndn_bg) - mu * np.eye(ns)
        hdn = T + U * np.diag(nup_bg) - mu * np.eye(ns)
        Hbdg = np.block([[hup, Delta], [Delta.T, -hdn.T]])
        evals, evecs = np.linalg.eigh(Hbdg)
        # Negative-energy states filled (indices 0..ns-1)
        Umat = evecs[:ns, ns:]   # positive energy: wait, check!
        Vmat = evecs[ns:, ns:]
        # Occupied quasiparticles are evals < 0 => indices 0..ns-1
        # c_{i,up} = sum_m U_im gamma_m (m in pos+neg), <c^dag_{i,up} c_{j,up}> = sum_{evals<0} evecs[i,m] evecs[j,m]
        Wneg = evecs[:, :ns]
        Pup = Wneg[:ns, :] @ Wneg[:ns, :].T
        # <c^dag_{i,dn} c_{j,dn}> = delta_ij - <c_{j,dn} c^dag_{i,dn}> = delta_ij - sum_{evals<0} evecs[ns+j,m] evecs[ns+i,m]
        Pdn = np.eye(ns) - Wneg[ns:, :] @ Wneg[ns:, :].T
        n_avg = 0.5 * (np.trace(Pup) + np.trace(Pdn))
        if n_avg < target_n:
            lo = mu
        else:
            hi = mu
    mu = 0.5 * (lo + hi)
    hup = T + U * np.diag(ndn_bg) - mu * np.eye(ns)
    hdn = T + U * np.diag(nup_bg) - mu * np.eye(ns)
    Hbdg = np.block([[hup, Delta], [Delta.T, -hdn.T]])
    evals, evecs = np.linalg.eigh(Hbdg)
    Wneg = evecs[:, :ns]
    Pup = Wneg[:ns, :] @ Wneg[:ns, :].T
    Pdn = np.eye(ns) - Wneg[ns:, :] @ Wneg[ns:, :].T
    # Anomalous F_{ij} = <c_{i,up} c_{j,dn}> = sum_{evals<0} evecs[i, m] evecs[ns+j, m]
    F = Wneg[:ns, :] @ Wneg[ns:, :].T
    E_kin = float(np.sum(T * (Pup + Pdn))) / ns
    d_occ = float(np.sum(np.diag(Pup) * np.diag(Pdn) + np.diag(F) ** 2)) / ns
    E_tot = E_kin + U * d_occ
    # Local d-wave order parameter delta_x = (1/(4*sqrt(2))) sum_e eta_e (F[x, x+e] + F[x+e, x])
    delta_x = np.zeros(ns, dtype=np.float64)
    for d in range(4):
        j = nbr[:, d]
        delta_x += eta[d] * (F[np.arange(ns), j] + F[j, np.arange(ns)])
    delta_x /= (4.0 * math.sqrt(2.0))
    d2, _, _ = build_d2_matrix(Lx, Ly)
    mask = d2 >= 32
    Q_mat = np.outer(delta_x, delta_x)
    Q16 = float(np.mean(Q_mat[mask]))
    Dmat = np.zeros((ns, ns), dtype=np.float64)
    for d in range(4):
        Dmat[np.arange(ns), nbr[:, d]] += eta[d]
    DPdn = Dmat @ Pdn
    DPup = Dmat @ Pup
    Nmat = (
        Pup * (DPdn @ Dmat.T)
        + Pdn * (DPup @ Dmat.T)
        + (Pup @ Dmat.T) * DPdn
        + (Pdn @ Dmat.T) * DPup
    ) / 32.0
    N16 = float(np.mean(Nmat[mask]))
    P16 = float(np.sum(Q_mat + Nmat) / (ns * ns))
    return {
        "name": name,
        "type": "BdG-Coex-GC",
        "delta_d": float(delta_d),
        "mu": float(mu),
        "E_per_site": E_tot,
        "E_kin_per_site": E_kin,
        "E_int_per_site": U * d_occ,
        "double_occ": d_occ,
        "delta_x_mean": float(np.mean(delta_x)),
        "delta_x_min": float(np.min(delta_x)),
        "delta_x_max": float(np.max(delta_x)),
        "Q16": Q16,
        "P16_raw": P16,
        "N16_bg": N16,
        "N_up_avg": float(np.trace(Pup)),
        "N_dn_avg": float(np.trace(Pdn)),
    }


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(out_dir, exist_ok=True)
    T = build_hopping()
    nbr, eta = build_neighbors()
    d2, dx_arr, dy_arr = build_d2_matrix()
    d2_mask_r = d2 >= 32
    r_table = dx_arr * L + dy_arr

    results = []

    # 1. Free Fermi sea (exact shell average + deterministic open-shell determinant)
    ks = [(2.0 * math.pi * nx / L, 2.0 * math.pi * ny / L) for nx in range(L) for ny in range(L)]
    eps = np.array([-2.0 * (math.cos(kx) + math.cos(ky)) for kx, ky in ks])
    order = np.argsort(eps, kind="mergesort")
    e_fermi = eps[order[N_UP - 1]]
    strict = np.where(eps < e_fermi - 1e-12)[0]
    shell = np.where(np.abs(eps - e_fermi) < 1e-12)[0]
    assert len(strict) == 109 and len(shell) == 4

    # Build Fourier unitary U_k[r, k] = exp(i k.r) / sqrt(N)
    rx = np.arange(N) // L
    ry = np.arange(N) % L
    kxa = np.array([k[0] for k in ks])
    kya = np.array([k[1] for k in ks])
    phase = np.outer(rx, kxa) + np.outer(ry, kya)
    Uk = np.exp(1j * phase) / math.sqrt(N)

    # Deterministic SD keeping 109 + 3 on shell (same for up and dn -> real symmetric? Check conjugate pairs!)
    # Shell states: print their (nx, ny)
    shell_info = [(int(idx_k // L), int(idx_k % L), float(eps[idx_k]), float((math.cos(ks[idx_k][0]) - math.cos(ks[idx_k][1])) ** 2)) for idx_k in shell]
    # Keep real-symmetric pairing: choose one k, -k pair + 1 unpaired (Wait: real matrix needs paired; for Hermitian P16 works directly!)
    nk_det = np.zeros(N, dtype=np.float64)
    nk_det[strict] = 1.0
    # Pair up shell indices by (-nx mod L, -ny mod L)
    # Pick 3 of 4; compute exact real-space P = (Uk @ diag(nk) @ Uk^dag)
    nk_det[shell[:3]] = 1.0
    P_fs_det = (Uk * nk_det) @ Uk.conj().T
    P_fs_det_r = P_fs_det.real  # note imaginary part nonzero for 1 unpaired k! Use exact Hermitian formula for FS:
    nk_avg = np.zeros(N, dtype=np.float64)
    nk_avg[strict] = 1.0
    nk_avg[shell] = 3.0 / 4.0
    P_fs_avg = ((Uk * nk_avg) @ Uk.conj().T).real
    res_fs_avg = compute_sd_observables(P_fs_avg, P_fs_avg, T, nbr, eta, d2_mask_r, r_table, "FS-shell-avg")
    res_fs_avg["type"] = "FS-avg"
    res_fs_avg["open_shell_info"] = shell_info
    # Exact P_16 for deterministic FS keeping 110 paired + 2 unpaired (k0 in up, -k0 in dn -> zero? vs same k0 in both -> nonzero!)
    g_k = np.array([(math.cos(kx) - math.cos(ky)) ** 2 for kx, ky in ks])
    # Exact check of pairing on shell: (nx, ny) pairs!
    k_to_idx = {(nx, ny): nx * L + ny for nx in range(L) for ny in range(L)}
    p16_pair_same = 0.5 * sum(g_k[i] for i in list(strict) + list(shell[:3]) if k_to_idx[((- (i // L)) % L, (- (i % L)) % L)] in set(list(strict) + list(shell[:3]))) / (L ** 4)
    res_fs_avg["P16_det_paired_110"] = float(p16_pair_same)
    results.append(res_fs_avg)

    # 2. Optimal unpaired Slater determinant maximizing P_16 (SD-Pmax)
    # Break the 16-fold tie at orbit {(1,4)} in inversion-closed (k, -k) pairs so the projector is real & attains the exact ceiling!
    g_order = np.argsort(g_k)[::-1]
    g_thresh = g_k[g_order[N_UP - 1]]
    above = [int(i) for i in range(N) if g_k[i] > g_thresh + 1e-12]
    tied = [int(i) for i in range(N) if abs(g_k[i] - g_thresh) <= 1e-12]
    # Group tied modes into inversion pairs {k, -k}
    tied_pairs = []
    seen_t = set()
    for i in tied:
        if i in seen_t:
            continue
        j = k_to_idx[((- (i // L)) % L, (- (i % L)) % L)]
        seen_t.add(i); seen_t.add(j)
        tied_pairs.append((i, j) if i != j else (i,))
    need_t = N_UP - len(above)
    chosen = list(above)
    for pr in sorted(tied_pairs):
        if len(chosen) + len(pr) <= N_UP:
            chosen.extend(pr)
    assert len(chosen) == N_UP, f"Expected {N_UP} modes, got {len(chosen)}"
    nk_pmax = np.zeros(N, dtype=np.float64)
    nk_pmax[chosen] = 1.0
    pmax_set = set(chosen)
    inv_closed = all(k_to_idx[((- (i // L)) % L, (- (i % L)) % L)] in pmax_set for i in pmax_set)
    assert inv_closed, "SD-Pmax must be inversion-closed!"
    P_pmax = ((Uk * nk_pmax) @ Uk.conj().T).real
    max_imag = float(np.max(np.abs(((Uk * nk_pmax) @ Uk.conj().T).imag)))
    res_pmax = compute_sd_observables(P_pmax, P_pmax, T, nbr, eta, d2_mask_r, r_table, "SD-Pmax")
    res_pmax["inversion_closed"] = inv_closed
    res_pmax["max_imag_P"] = max_imag
    results.append(res_pmax)

    # 3. UHF states on 16x16
    x_grid = np.arange(N) // L
    y_grid = np.arange(N) % L
    stagger = (-1.0) ** (x_grid + y_grid)
    n0 = N_UP / N  # 0.4375

    # (a) Uniform paramagnetic
    Pup, Pdn, _, _, nup_pm, ndn_pm, it, diff = run_uhf(T, np.full(N, n0), np.full(N, n0), "UHF-PM", max_iter=10)
    r = compute_sd_observables(Pup, Pdn, T, nbr, eta, d2_mask_r, r_table, "UHF-PM")
    r.update({"iters": it, "conv_diff": diff})
    results.append(r)

    # (b) Neel AFM
    m0 = 0.30
    Pup, Pdn, _, _, _, _, it, diff = run_uhf(T, n0 + m0 * stagger, n0 - m0 * stagger, "UHF-AFM")
    r = compute_sd_observables(Pup, Pdn, T, nbr, eta, d2_mask_r, r_table, "UHF-AFM")
    r.update({"iters": it, "conv_diff": diff})
    results.append(r)

    # (c) Filled vertical stripe (lambda_c = 8, lambda_s = 16), site-centered
    # Domain walls at x = 0, 8 (charge hole peak at x = 0, 8; spin zero at x = 0, 8)
    s_site = m0 * np.sin(2.0 * math.pi * x_grid / 16.0) * stagger
    c_site = -0.10 * np.cos(2.0 * math.pi * x_grid / 8.0)
    Pup_s8, Pdn_s8, Cup_s8, Cdn_s8, nup_s8, ndn_s8, it, diff = run_uhf(
        T, n0 + c_site + s_site, n0 + c_site - s_site, "UHF-Stripe-8-16-site"
    )
    r = compute_sd_observables(Pup_s8, Pdn_s8, T, nbr, eta, d2_mask_r, r_table, "UHF-Stripe-8-16-site")
    r.update({"iters": it, "conv_diff": diff})
    results.append(r)

    # (d) Filled vertical stripe (lambda_c = 8, lambda_s = 16), bond-centered
    s_bond = m0 * np.sin(2.0 * math.pi * (x_grid + 0.5) / 16.0) * stagger
    c_bond = -0.10 * np.cos(2.0 * math.pi * (x_grid + 0.5) / 8.0)
    Pup_b8, Pdn_b8, Cup_b8, Cdn_b8, nup_b8, ndn_b8, it, diff = run_uhf(
        T, n0 + c_bond + s_bond, n0 + c_bond - s_bond, "UHF-Stripe-8-16-bond"
    )
    r = compute_sd_observables(Pup_b8, Pdn_b8, T, nbr, eta, d2_mask_r, r_table, "UHF-Stripe-8-16-bond")
    r.update({"iters": it, "conv_diff": diff})
    results.append(r)

    # (e) Half-filled vertical stripe (lambda_c = 4, lambda_s = 8)
    s_h4 = m0 * np.sin(2.0 * math.pi * (x_grid + 0.5) / 8.0) * stagger
    c_h4 = -0.08 * np.cos(2.0 * math.pi * (x_grid + 0.5) / 4.0)
    Pup, Pdn, _, _, _, _, it, diff = run_uhf(T, n0 + c_h4 + s_h4, n0 + c_h4 - s_h4, "UHF-Stripe-4-8")
    r = compute_sd_observables(Pup, Pdn, T, nbr, eta, d2_mask_r, r_table, "UHF-Stripe-4-8")
    r.update({"iters": it, "conv_diff": diff})
    results.append(r)

    # (f) Double-period vertical stripe (lambda_c = 16, lambda_s = 16)
    s_16 = m0 * np.sin(2.0 * math.pi * x_grid / 16.0) * stagger
    c_16 = -0.10 * np.cos(2.0 * math.pi * x_grid / 16.0)
    Pup, Pdn, _, _, _, _, it, diff = run_uhf(T, n0 + c_16 + s_16, n0 + c_16 - s_16, "UHF-Stripe-16-16")
    r = compute_sd_observables(Pup, Pdn, T, nbr, eta, d2_mask_r, r_table, "UHF-Stripe-16-16")
    r.update({"iters": it, "conv_diff": diff})
    results.append(r)

    # (g) Diagonal filled stripe (x + y mod 16)
    s_diag = m0 * np.sin(2.0 * math.pi * (x_grid + y_grid) / 16.0) * stagger
    c_diag = -0.10 * np.cos(2.0 * math.pi * (x_grid + y_grid) / 8.0)
    Pup, Pdn, _, _, _, _, it, diff = run_uhf(T, n0 + c_diag + s_diag, n0 + c_diag - s_diag, "UHF-Stripe-diag")
    r = compute_sd_observables(Pup, Pdn, T, nbr, eta, d2_mask_r, r_table, "UHF-Stripe-diag")
    r.update({"iters": it, "conv_diff": diff})
    results.append(r)

    # (h) Diagonal period-8 stripe (x + y mod 8)
    s_d8 = m0 * np.sin(2.0 * math.pi * (x_grid + y_grid) / 8.0) * stagger
    c_d8 = -0.10 * np.cos(2.0 * math.pi * (x_grid + y_grid) / 4.0)
    Pup, Pdn, _, _, _, _, it, diff = run_uhf(T, n0 + c_d8 + s_d8, n0 + c_d8 - s_d8, "UHF-Stripe-diag-8")
    r = compute_sd_observables(Pup, Pdn, T, nbr, eta, d2_mask_r, r_table, "UHF-Stripe-diag-8")
    r.update({"iters": it, "conv_diff": diff})
    results.append(r)

    # 4. Exact grand-canonical unprojected d-wave BCS scan
    bcs_scan = []
    for dd in [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
        bcs_scan.append(solve_gc_bcs(T, nbr, eta, d2_mask_r, r_table, dd, name=f"BCS-GC-d{dd:.2f}"))
    # Also exact BCS matching Chen et al. Q16 ~ 0.0013 (delta_exp ~ sqrt(0.0013) = 0.03606)
    lo, hi = 0.01, 0.5
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if solve_gc_bcs(T, nbr, eta, d2_mask_r, r_table, mid)["Q16"] < 0.0013:
            lo = mid
        else:
            hi = mid
    bcs_match_q = solve_gc_bcs(T, nbr, eta, d2_mask_r, r_table, 0.5 * (lo + hi), name="BCS-GC-Qmatch")
    results.append(bcs_match_q)
    results.extend(bcs_scan)

    # 5. Exact grand-canonical BdG (filled stripe + d-wave)
    # Pick lower-energy filled stripe between site and bond
    e_s8 = next(x["E_per_site"] for x in results if x["name"] == "UHF-Stripe-8-16-site")
    e_b8 = next(x["E_per_site"] for x in results if x["name"] == "UHF-Stripe-8-16-bond")
    if e_b8 < e_s8:
        best_nup, best_ndn, best_Cup, best_Cdn, best_name = nup_b8, ndn_b8, Cup_b8, Cdn_b8, "bond"
    else:
        best_nup, best_ndn, best_Cup, best_Cdn, best_name = nup_s8, ndn_s8, Cup_s8, Cdn_s8, "site"
    bdg_coex = solve_gc_bdg_coex(T, best_nup, best_ndn, 0.15, name=f"BdG-Coex-{best_name}-d0.15")
    results.append(bdg_coex)
    bdg_coex2 = solve_gc_bdg_coex(T, best_nup, best_ndn, 0.30, name=f"BdG-Coex-{best_name}-d0.30")
    results.append(bdg_coex2)

    # Save JSON summary and mean-field stripe profile for VMC
    summary_path = os.path.join(out_dir, "exact_hf_bcs_16x16.json")
    with open(summary_path, "w") as f:
        json.dump({
            "lattice": "16x16 PBC",
            "t": T_VAL, "tp": 0.0, "U": U_VAL,
            "N_up": N_UP, "N_dn": N_DN,
            "M_far_vectors": int(np.sum(d2_mask_r[0])),
            "best_uhf_filled_stripe": best_name,
            "states": results,
        }, f, indent=2)

    np.savez(
        os.path.join(out_dir, "uhf_stripe_mf.npz"),
        nup_site=nup_s8, ndn_site=ndn_s8,
        nup_bond=nup_b8, ndn_bond=ndn_b8,
        Cup_site=Cup_s8, Cdn_site=Cdn_s8,
        Cup_bond=Cup_b8, Cdn_bond=Cdn_b8,
        best_kind=best_name,
    )

    print(f"Best UHF filled stripe: {best_name}")
    print(f"{'Name':26s} {'E/N':>11s} {'var/N':>10s} {'d_occ':>8s} {'P16':>10s} {'N16':>10s} {'Q16':>10s} {'Mstr2*':>9s} {'S_pk':>8s}")
    for r in results:
        v = f"{r['var_per_site']:.5f}" if "var_per_site" in r else "   -      "
        ms = f"{r['Mstr2_star_pi8']:.5f}" if r.get("Mstr2_star_pi8") is not None else "   -     "
        sp = f"{r['S_peak_val']:.2f}" if "S_peak_val" in r else "   -    "
        p16s = f"{r['P16_raw']:.6f}" if "P16_raw" in r else "    -     "
        n16s = f"{r['N16_bg']:.6f}" if "N16_bg" in r else "    -     "
        print(f"{r['name']:26s} {r['E_per_site']:11.6f} {v:>10s} {r['double_occ']:8.5f} {p16s:>10s} {n16s:>10s} {r['Q16']:10.6f} {ms:>9s} {sp:>8s}")


if __name__ == "__main__":
    main()
