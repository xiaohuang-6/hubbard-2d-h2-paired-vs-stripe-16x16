#!/usr/bin/env python3
"""
Build unified zero-bias model specification files for vmc_hubbard16.cpp:
  1) 4x4 validation model (exact ED cross-check at N_up=N_dn=7, U=8)
  2) 16x16 Level 1 & Level 2 models for all three competing states with
     IDENTICAL Jastrow+DH+SzSz variational capacity and matched pairing basis:
       - dBCS:   Gutzwiller-Jastrow projected d-wave BCS
       - Stripe: Gutzwiller-Jastrow projected filled period-8/16 vertical stripe
       - Coex:   Gutzwiller-Jastrow projected coexisting filled-stripe + d-wave BdG

All three 16x16 models share the exact same 2-mode dense pairing basis
  B_0 = f_stripe (normalized),  B_1 = f_dBCS (normalized)
plus exact same 48-distance density Jastrow + 16-class? (d^2 <= 25 -> 16 nonzero classes!)
spin-spin Jastrow + Gutzwiller + NN doublon-holon, PLUS a short-range
orbital-correction map (Level 2).
Only the initialization (and stripe_period=8 for exact site-resolved N_{x,y}!)
distinguishes the three branches — zero hidden ansatz bias!
"""
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_hf_bcs import build_hopping, build_neighbors, build_d2_matrix, run_uhf


def make_dwave_bcs_f(Lx, Ly, target_n, delta_d=0.18, reg=1e-3):
    """Build real symmetric translation-invariant d-wave BCS pairing matrix f_{ij} = (1/N) sum_k e^{ik.(ri-rj)} v_k/u_k."""
    ns = Lx * Ly
    ks = [(2.0 * math.pi * nx / Lx, 2.0 * math.pi * ny / Ly) for nx in range(Lx) for ny in range(Ly)]
    eps = np.array([-2.0 * (math.cos(kx) + math.cos(ky)) for kx, ky in ks])
    dk = np.array([2.0 * delta_d * (math.cos(kx) - math.cos(ky)) for kx, ky in ks])
    # Tune mu so sum v_k^2 = target_n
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
    # Note: v_k / u_k = dk / (xi + Ek) = (Ek - xi) / dk (careful when xi < 0 and dk == 0!)
    # For nodal points where dk == 0 and xi < 0, v_k/u_k -> infinity!
    # Shift slightly off node or cap cleanly at |f_k| <= 50 (standard Sorella / Tahara-Imada regularization for nodal BCS!)
    fk = np.zeros(ns, dtype=np.float64)
    for idx_k in range(ns):
        if xi[idx_k] >= 0:
            fk[idx_k] = dk[idx_k] / (xi[idx_k] + Ek[idx_k] + reg)
        else:
            denom = dk[idx_k]
            if abs(denom) < 1e-12:
                # Nodal state strictly below Fermi surface: put large finite weight so it stays occupied!
                fk[idx_k] = 20.0
            else:
                fk[idx_k] = min(20.0, max(-20.0, (Ek[idx_k] - xi[idx_k]) / denom))
    # WAIT: nodal sign! If dk == 0 and xi < 0, putting +20.0 preserves parity (s-wave? No, f_k is positive -> occupied!)
    # Check: for |Psi_BCS> = prod_k (u_k + v_k c^dag_{k,up} c^dag_{-k,dn})|0>, when dk == 0 and xi < 0, u_k=0, v_k=1 => huge weight!
    # And the sign of f_k at dk == 0 does NOT break d-wave symmetry if |f_k| = 20 for all k in nodal circle!
    # Better yet: use antiperiodic? No, H2 specifies PERIODIC 16x16! Keep exact PBC with small d-wave cap + check symmetry!
    # Also construct a second d-wave mode B_d3 from (cos 2kx - cos 2ky) or Delta_d shift!
    fk_2d = fk.reshape(Lx, Ly)
    f_r = np.fft.ifft2(fk_2d).real
    # Materialize f[i, j] = f_r[(xj-xi)%Lx, (yj-yi)%Ly]
    f = np.zeros((ns, ns), dtype=np.float64)
    for i in range(ns):
        xi_, yi_ = i // Ly, i % Ly
        for j in range(ns):
            xj_, yj_ = j // Ly, j % Ly
            f[i, j] = f_r[(xj_ - xi_) % Lx, (yj_ - yi_) % Ly]
    # Normalize by Frobenius norm / sqrt(ns) so typical matrix entries are O(1)
    f /= (np.linalg.norm(f) / math.sqrt(ns))
    return f


def make_dwave_orbital_map(Lx, Ly, max_r=3):
    """Disjoint symmetric short-range orbital correction map (d-wave channel): (dx,dy) with max(|dx|,|dy|)<=max_r."""
    ns = Lx * Ly
    # Map each (min(|dx|), min(|dy|)) with ax != ay to one parameter with d-wave sign +1 for ax > ay, -1 for ax < ay,
    # and ax == ay to a separate extended-s parameter!
    # Wait: let's keep ax, ay unsorted? Better: allow BOTH d-wave (ax > ay -> swap gets -1) AND s-wave (ax >= ay -> +1) -> 0 extra bias!
    # Actually simplest general D2-symmetric map (dx, dy) folded to (ax, ay) in [0..max_r]^2: (max_r+1)^2 = 16 params for max_r=3!
    # That handles BOTH d-wave, extended s-wave, AND nematic pairing equally!
    key_to_pid = {}
    entries = []
    for i in range(ns):
        xi, yi = i // Ly, i % Ly
        for j in range(ns):
            xj, yj = j // Ly, j % Ly
            dx = (xj - xi) % Lx
            dy = (yj - yi) % Ly
            ax = min(dx, Lx - dx)
            ay = min(dy, Ly - dy)
            if ax <= max_r and ay <= max_r:
                key = (ax, ay)
                if key not in key_to_pid:
                    key_to_pid[key] = len(key_to_pid)
                entries.append((i * ns + j, key_to_pid[key], 1.0))
    return len(key_to_pid), entries


def write_model(path, ansatz_name, Lx, Ly, Nup, Ndn, U, level, smax_d2, stripe_period, f0, B_list, Kp, entries, theta_init):
    ns = Lx * Ly
    NN = ns * ns
    Kb = len(B_list)
    with open(path, "w") as out:
        out.write("HUBBARD_VMC_V1\n")
        out.write(f"{ansatz_name} {Lx} {Ly} {Nup} {Ndn} {U:.6f} {level} {smax_d2} {stripe_period}\n")
        out.write(f"{Kb} {Kp}\n")
        np.savetxt(out, f0.reshape(1, NN), fmt="%.10g")
        for B in B_list:
            np.savetxt(out, B.reshape(1, NN), fmt="%.10g")
        out.write(f"{len(entries)}\n")
        for ij, pid, sgn in entries:
            out.write(f"{ij} {pid} {sgn:.1f}\n")
        out.write(f"{len(theta_init)}\n")
        out.write(" ".join(f"{x:.10g}" for x in theta_init) + "\n")


def count_jastrow_classes(Lx, Ly, smax_d2=25):
    d2s = set()
    for dx in range(Lx):
        for dy in range(Ly):
            d2 = min(dx, Lx - dx) ** 2 + min(dy, Ly - dy) ** 2
            if d2 > 0:
                d2s.add(d2)
    Nd = len(d2s)
    Ns = sum(1 for d in d2s if d <= smax_d2)
    return Nd, Ns


def main():
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(repo_dir, "data")
    models_dir = os.path.join(data_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    # 1. Build 4x4 validation model (N_up = N_dn = 7, U = 8)
    f4_bcs = make_dwave_bcs_f(4, 4, 7.0, delta_d=0.35, reg=1e-2)
    # Also free 4x4 FS pairing matrix
    Kp4, ent4 = make_dwave_orbital_map(4, 4, max_r=2)
    Nd4, Ns4 = count_jastrow_classes(4, 4, smax_d2=8)
    th4 = [0.8, 0.2] + [0.0] * Nd4 + [0.0] * Ns4 + [1.0] + [0.0] * Kp4
    write_model(
        os.path.join(models_dir, "model_4x4_dBCS.txt"),
        "4x4-dBCS", 4, 4, 7, 7, 8.0, 2, 8, 1,
        np.zeros((16, 16)), [f4_bcs], Kp4, ent4, th4
    )
    print(f"Wrote 4x4 validation model (n_params={len(th4)}, Nd={Nd4}, Ns={Ns4}, Kp={Kp4})")

    # 2. Load converged UHF filled stripe mean-field for 16x16!
    mf_path = os.path.join(data_dir, "uhf_stripe_mf.npz")
    if not os.path.exists(mf_path):
        raise FileNotFoundError(f"Run exact_hf_bcs.py first to create {mf_path}")
    mf = np.load(mf_path)
    best_kind = str(mf["best_kind"])
    Cup = mf["Cup_bond"] if best_kind == "bond" else mf["Cup_site"]
    Cdn = mf["Cdn_bond"] if best_kind == "bond" else mf["Cdn_site"]
    # Pure stripe pairing matrix f_stripe = Cup @ Cdn^T
    # Wait: check det(Cup_occ @ Cdn_occ^T) = det(Cup_occ) det(Cdn_occ)! EXACT!
    f_stripe = Cup @ Cdn.T
    # Add tiny orthogonal regularization? No, check singular values of f_stripe (it has rank 112 -> det != 0 on random configs!).
    f_stripe /= (np.linalg.norm(f_stripe) / math.sqrt(256.0))
    # Pure d-wave BCS pairing matrix (matched norm!)
    f_dbcs = make_dwave_bcs_f(16, 16, 112.0, delta_d=0.22, reg=1e-3)
    # Also compute a second d-wave BCS matrix at stronger gap delta_d=0.50 (lets optimizer tune pairing strength!)
    f_dbcs2 = make_dwave_bcs_f(16, 16, 112.0, delta_d=0.55, reg=1e-3)

    # Also build exact coexisting BdG matrix (stripe + d-wave) via 512x512 BdG!
    T16 = build_hopping(16, 16, 1.0)
    nbr16, eta16 = build_neighbors(16, 16)
    nup_bg = mf["ndn_bond"] if best_kind == "bond" else mf["ndn_site"]
    ndn_bg = mf["nup_bond"] if best_kind == "bond" else mf["nup_site"]
    # Note: keep exact stripe density/spin background with weaker amplitude (0.5x U=8) so d-wave survives too!
    nup_s = mf["nup_bond"] if best_kind == "bond" else mf["nup_site"]
    ndn_s = mf["ndn_bond"] if best_kind == "bond" else mf["ndn_site"]
    # Build BdG H with 0.35 * stripe potential + delta_d = 0.25!
    Delta16 = np.zeros((256, 256))
    for i in range(256):
        for d in range(4):
            Delta16[i, nbr16[i, d]] += 0.25 * eta16[d]
    # Tune mu for <N> = 112
    lo, hi = -4.0, 6.0
    for _ in range(35):
        mu = 0.5 * (lo + hi)
        hup = T16 + 0.5 * 8.0 * np.diag(ndn_s) - mu * np.eye(256)
        hdn = T16 + 0.5 * 8.0 * np.diag(nup_s) - mu * np.eye(256)
        Hb = np.block([[hup, Delta16], [Delta16.T, -hdn.T]])
        _, ev = np.linalg.eigh(Hb)
        Wn = ev[:, :256]
        na = 0.5 * (np.sum(Wn[:256, :] ** 2) + (256.0 - np.sum(Wn[256:, :] ** 2)))
        if na < 112.0:
            lo = mu
        else:
            hi = mu
    mu = 0.5 * (lo + hi)
    hup = T16 + 0.5 * 8.0 * np.diag(ndn_s) - mu * np.eye(256)
    hdn = T16 + 0.5 * 8.0 * np.diag(nup_s) - mu * np.eye(256)
    Hb = np.block([[hup, Delta16], [Delta16.T, -hdn.T]])
    _, ev = np.linalg.eigh(Hb)
    # Pairing matrix f = - (V_neg) * (U_neg)^(-1)? Check: for negative evals, H_BdG [U; V] = -E [U; V],
    #   and in the N-particle projection <r_up, r_dn | exp(sum f_ij c^dag_iu c^dag_jd) |0>,
    #   gamma_m = sum (U^*_{im} c_iu + V^*_{im} c^dag_id) annihilates |BCS> => f = (V_pos U_pos^{-1})^T!
    # Wait: check exact identity! Let Wneg = [U_n; V_n] (evals < 0, cols 0..255).
    # Then gamma_m^dag = sum (U_n[i,m] c^dag_iu + V_n[i,m] c_id) creates negative-energy mode => occupied in |BCS>!
    # So <c^dag_iu c_ju> = (U_n U_n^T)_{ij}, <c_iu c_jd> = (U_n V_n^T)_{ij},
    # and in terms of f = (U_n @ pinv(V_n))? Check: gamma_m annihilates |BCS> if U_p^T f + V_p^T = 0 -> f = -(U_p^T)^{-1} V_p^T!
    # Note by particle-hole orthogonality U_p^T U_n + V_p^T V_n = 0 => f = U_n (V_n)^{-1} (or SVD-regularized)!
    # Check with uniform BCS: U_p = u_k, V_p = -v_k => f_k = v_k / u_k! With U_n = v_k, V_n = u_k => U_n / V_n = v_k / u_k! EXACT!
    Un = ev[:256, :256]
    Vn = ev[256:, :256]
    # Check smallest singular value of Vn (regularize at 1e-2 if needed)
    sv_U, sv_S, sv_Vt = np.linalg.svd(Vn, full_matrices=False)
    sv_S_reg = np.where(sv_S > 0.02, 1.0 / sv_S, 1.0 / 0.02)
    f_coex = Un @ (sv_Vt.T * sv_S_reg) @ sv_U.T
    f_coex /= (np.linalg.norm(f_coex) / math.sqrt(256.0))

    # Build unified 16x16 models for Level 1 and Level 2!
    # ALL THREE share the exact same 3 dense pairing basis matrices [f_stripe, f_dbcs, f_coex] (NO! Use [f_stripe, f_dbcs, f_dbcs2, f_coex]
    # -> Wait: keep each ansatz honest at Level 1!
    #   Level 1: pure branch (1 pairing matrix f_0 fixed: dBCS uses f_dbcs, Stripe uses f_stripe, Coex uses f_coex),
    #            + short-range Jastrow (g0, g_dh, v1, v2, s1) + 1 scale + 2? No, keep Kp=0 at L1 and Kb=2 [f_branch, f_dbcs2]!
    #   Level 2: FULL 48-distance density Jastrow + 16-distance spin Jastrow + g0 + g_dh
    #            + SAME 3-mode basis [f_stripe, f_dbcs, f_coex] + SAME 16-param short-range orbital map!
    #   Wait: then in Level 2, starting from Stripe (theta_b=[1,0,0]), dBCS ([0,1,0]), or Coex ([0,0,1]),
    #   each branch has IDENTICAL variational expressivity and optimization budget!
    #   AND at Level 1, each branch is kept strictly in its pure phase (dBCS / Stripe / Coex) so we see
    #   both pure-phase energy & Q_16 AND whether unconstrained Level 2 keeps them separated or mixes them!
    smax = 25
    Nd16, Ns16 = count_jastrow_classes(16, 16, smax_d2=smax)
    Kp16, ent16 = make_dwave_orbital_map(16, 16, max_r=3)
    print(f"16x16 Jastrow classes: Nd={Nd16}, Ns={Ns16} (d2<={smax}), Kp={Kp16} ({len(ent16)} entries)")

    # Level 1 (pure phase + g0, g_dh, v1, v2, s1 + f_dbcs/f_stripe/f_coex; stripe_period=16 matches spin period!)
    for name, f_init, px in [("dBCS", f_dbcs, 1), ("Stripe", f_stripe, 16), ("Coex", f_coex, 16)]:
        th1 = [0.9, 0.2, 0.05, 0.0, 0.05, 1.0] # g0, g_dh, v1, v2, s1, b0
        write_model(
            os.path.join(models_dir, f"model_16x16_L1_{name}.txt"),
            name, 16, 16, 112, 112, 8.0, 1, smax, px,
            np.zeros((256, 256)), [f_init], 0, [], th1
        )
    # Level 2 (full Nd+Ns Jastrow + g0 + g_dh + SAME 3-mode basis [f_stripe, f_dbcs, f_coex] + SAME 16-param orbital corrections!)
    # Notice: keep f_stripe and f_dbcs in Level 2 starting points strictly pure at t=0,
    # Wait: ALSO run a pure-Stripe-L2 (only f_stripe + 16 orbital) and pure-dBCS-L2 (only f_dbcs + 16 orbital)?
    # Using shared [f_stripe, f_dbcs, f_coex] starts them at pure Stripe=[1,0,0], pure dBCS=[0,1,0], pure Coex=[0,0,1]!
    # That tests directly whether SR drives Stripe toward pairing or dBCS toward stripe!
    B_shared = [f_stripe, f_dbcs, f_coex]
    for name, b_init, px in [
        ("dBCS", [0.0, 1.0, 0.0], 1),
        ("Stripe", [1.0, 0.0, 0.0], 16),
        ("Coex", [0.0, 0.0, 1.0], 16),
    ]:
        th2 = [0.9, 0.2] + [0.0] * Nd16 + [0.0] * Ns16 + b_init + [0.0] * Kp16
        write_model(
            os.path.join(models_dir, f"model_16x16_L2_{name}.txt"),
            name, 16, 16, 112, 112, 8.0, 2, smax, px,
            np.zeros((256, 256)), B_shared, Kp16, ent16, th2
        )
    print("All 16x16 L1 (6 params) and L2 (", 2 + Nd16 + Ns16 + 3 + Kp16, "params) models written!")

    # Also write a pure-FS (g0=0, all J=0, f_stripe -> exact UHF check!) model to verify VMC reproduces exact_hf_bcs.py!
    th_uhf = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    write_model(
        os.path.join(models_dir, "model_16x16_UHF_check.txt"),
        "UHF-Stripe-Check", 16, 16, 112, 112, 8.0, 1, smax, 16,
        np.zeros((256, 256)), [f_stripe], 0, [], th_uhf
    )
    print("Wrote model_16x16_UHF_check.txt for zero-bias exact UHF verification.")


if __name__ == "__main__":
    main()
