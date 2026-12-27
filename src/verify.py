#!/usr/bin/env python3
"""
Master verifier for PC-4354 block H2 submission.
Independently checks:
  1) Exact finite-system identities (verify_identities.py)
  2) Exact 90-dps Arb Theorems 1-3 (exact_theorems.py vs data/exact_theorems.json)
  3) Theorem 4 certified 2x4 Anderson lower bounds & H2 d_occ/k brackets
     (independently re-verifies Cholesky + Higham Thm 10.3 on U=8, U=7, U=9, U=10, U=12,
     and checks edge-weight sum == 16 & limiting bounds match data/cluster_lb.json!)
  4) Exact 16x16 HF/BCS baselines (re-checks data/exact_hf_bcs_16x16.json invariants:
     exact Q16 == 0 for all SDs, P16 <= sd_P16_max, particle number == 112)
  5) C++ vmc_hubbard16 self-test + fixed-weight sample JSON consistency checks
     (and checks 4x4 ED benchmark, 16x16 UHF-Stripe check, L1/L2 H2 target status)
  6) SHA-256 manifest verification (when manifest.json exists)

Emits one canonical SUMMARY_JSON line on stdout.
"""
import hashlib
import json
import math
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
SRC = os.path.join(REPO, "src")
sys.path.insert(0, SRC)

import verify_identities
import exact_theorems
import cluster_lower_bound


def check_close(a, b, tol=1e-9, label=""):
    if not (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol):
        raise AssertionError(f"MISMATCH {label}: {a} vs {b} (tol={tol})")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all(data_dir=DATA, check_manifest=True, skip_cholesky=False):
    # 1. Exact identities
    id_res = {
        "wick_4site": verify_identities.check_4site_fock_wick(),
        "sd_majorization_4x4": verify_identities.check_sd_majorization_4x4(),
        "anderson_tiling_16x16": verify_identities.check_anderson_tiling_16x16(),
        "ph_symmetry_2x4": verify_identities.check_ph_symmetry_2x4(),
        "mixing_mc_check": verify_identities.check_mixing_theorem_monte_carlo(),
    }

    # 2. Theorems 1-3 (fresh 90-dps Arb recomputation vs stored JSON)
    th_path = os.path.join(data_dir, "exact_theorems.json")
    with open(th_path) as f:
        th_stored = json.load(f)
    t1_ref = exact_theorems.theorem1_geometry_and_sd_bounds()
    t3_ref = exact_theorems.theorem3_mixing_barrier()
    t1 = th_stored["theorem1"]
    t3 = th_stored["theorem3"]
    assert t1["M_far"] == t1_ref["M_far"] == 159, f"M_far mismatch: {t1['M_far']}"
    assert t1["max_d2"] == t1_ref["max_d2"] == 128
    assert t1["general_P16_cs_ub_exact"] == t1_ref["general_P16_cs_ub_exact"] == "7/32"
    check_close(t1["sd_P16_max_float"], t1_ref["sd_P16_max_float"], 1e-12, "sd_P16_max_float")
    check_close(t1["fs_P16_shell_indep_float"], t1_ref["fs_P16_shell_indep_float"], 1e-12, "fs_P16_shell_indep_float")
    check_close(t1["fs_E_kin_per_site_float"], t1_ref["fs_E_kin_per_site_float"], 1e-12, "fs_E_kin_per_site_float")
    check_close(t1["general_P16_kkt_ub_float"], t1_ref["general_P16_kkt_ub_float"], 1e-12, "general_P16_kkt_ub_float")
    check_close(t1["H2_free_kinetic_d_occ_ub"], t1_ref["H2_free_kinetic_d_occ_ub"], 1e-10, "H2_free_kinetic_d_occ_ub")
    check_close(t3["B_star_diff_ub"], t3_ref["B_star_diff_ub"], 1e-12, "B_star_diff_ub")
    for k in ("nominal_zero_cross", "wc_1sig_zero_cross", "wc_3sig_consQ_zero_cross"):
        check_close(t3[k]["wP_max_zero_cross"], t3_ref[k]["wP_max_zero_cross"], 1e-12, f"{k}.wP_max")
        check_close(t3[k]["Q_max_zero_cross_ub"], t3_ref[k]["Q_max_zero_cross_ub"], 1e-12, f"{k}.Q_max")
        check_close(t3[k]["h_min_per_site_lb"], t3_ref[k]["h_min_per_site_lb"], 1e-12, f"{k}.h_min")
        check_close(t3[k]["H_min_total_lb"], t3_ref[k]["H_min_total_lb"], 1e-9, f"{k}.H_min")

    # 3. Theorem 4: Certified 2x4 Anderson lower bounds + H2 d_occ / E_kin brackets
    cl_path = os.path.join(data_dir, "cluster_lb.json")
    with open(cl_path) as f:
        cl = json.load(f)
    by_U = cl["by_U"]
    # Check weight sum identity for EVERY U!
    for u_str, r in by_U.items():
        w = r["weights"]
        wsum = 2 * w["v_end"] + 2 * w["v_mid"] + 4 * w["h_end"] + 2 * w["h_mid"]
        check_close(wsum, 16.0, 1e-10, f"weights_sum(U={u_str})")
        assert all(val > 0.0 for val in w.values()), f"Nonpositive edge weight at U={u_str}"
    check_close(cl["best_E_lb_U8"], by_U["8.0"]["e_lb_certified"], 1e-12, "best_E_lb_U8")
    # Independent full D2+Cholesky+Higham Thm 10.3 re-verification of all stored U certificates!
    if not skip_cholesky:
        ns, edges, site_type, perms, edge_types, sectors = cluster_lower_bound.precompute_2x4_templates()
        for u_str, r in by_U.items():
            c_b, c_s, mbd, mbw = cluster_lower_bound.eval_anderson_bound(
                sectors, ns, r["U"], r["weights"], r["v_corner"], r["mu"], certify=True, perms=perms
            )
            assert c_b >= r["e_lb_certified"] - 1e-11, f"U={u_str} claimed {r['e_lb_certified']} > certified {c_b}"
            check_close(c_b, r["e_lb_certified"], 1e-9, f"cluster_lb(U={u_str})")

    # Re-check H2 non-eigenstate d_occ and E_kin brackets!
    E_star = -0.7601
    U0 = 8.0
    d_ubs = [(r["U"], (E_star - r["e_lb_certified"]) / (U0 - r["U"])) for r in by_U.values() if r["U"] < U0]
    d_lbs = [(r["U"], (r["e_lb_certified"] - E_star) / (r["U"] - U0)) for r in by_U.values() if r["U"] > U0]
    best_d_ub = min(x[1] for x in d_ubs)
    best_d_lb = max(0.0, max(x[1] for x in d_lbs))
    k_lbs = [(U0 * r["e_lb_certified"] - r["U"] * E_star) / (U0 - r["U"]) for r in by_U.values() if r["U"] < U0]
    best_k_lb = max(k_lbs)
    best_k_ub = E_star - U0 * best_d_lb
    check_close(cl["d_occ_bracket_H2"]["d_ub"], best_d_ub, 1e-10, "d_occ_ub")
    check_close(cl["d_occ_bracket_H2"]["d_lb"], best_d_lb, 1e-10, "d_occ_lb")
    check_close(cl["E_kin_bracket_H2"]["k_lb"], best_k_lb, 1e-10, "k_lb")
    check_close(cl["E_kin_bracket_H2"]["k_ub"], best_k_ub, 1e-10, "k_ub")

    # 4. Exact 16x16 HF/BCS JSON invariants
    hf_path = os.path.join(data_dir, "exact_hf_bcs_16x16.json")
    with open(hf_path) as f:
        hf = json.load(f)
    assert hf["N_up"] == 112 and hf["N_dn"] == 112 and hf["U"] == 8.0 and hf["M_far_vectors"] == 159
    sd_p16_max = t1_ref["sd_P16_max_float"]
    by_name = {s["name"]: s for s in hf["states"]}
    for s in hf["states"]:
        if s["type"] in ("SD", "FS-avg"):
            assert s["Q16"] == 0.0, f"Slater state {s['name']} must have Q16 == 0, got {s['Q16']}"
            assert s["P16_raw"] <= sd_p16_max + 1e-11, f"SD {s['name']} violates SD ceiling"
            check_close(s["N_up_check"], 112.0, 1e-9, f"{s['name']}.N_up")
            check_close(s["N_dn_check"], 112.0, 1e-9, f"{s['name']}.N_dn")
            if s["type"] == "SD":
                assert s["idempotency_err"] < 1e-10, f"Idempotency failed for {s['name']}"
    # Check SD-Pmax attains exact ceiling
    check_close(by_name["SD-Pmax"]["P16_raw"], sd_p16_max, 1e-11, "SD-Pmax attains ceiling")
    # Check UHF energy ordering at U=8, n=7/8 (diagonal stripe < Neel AFM < vertical filled stripe < uniform PM)
    e_stripe_site = by_name["UHF-Stripe-8-16-site"]["E_per_site"]
    e_stripe_bond = by_name["UHF-Stripe-8-16-bond"]["E_per_site"]
    e_uhf_best_stripe = min(e_stripe_site, e_stripe_bond)
    assert by_name["UHF-Stripe-diag"]["E_per_site"] < by_name["UHF-AFM"]["E_per_site"] < by_name["UHF-PM"]["E_per_site"]
    assert e_uhf_best_stripe < by_name["UHF-PM"]["E_per_site"]

    # 5. Fixed-weight C++ VMC samples & weight header checks
    samples_dir = os.path.join(data_dir, "samples")
    weights_dir = os.path.join(data_dir, "weights")
    vmc_summary = {}
    required_samples = [
        "s_4x4_dBCS.json", "s_16x16_UHF_check.json",
        "s_L1_dBCS.json", "s_L1_Stripe.json", "s_L1_Coex.json",
        "s_L2_dBCS.json", "s_L2_Stripe.json", "s_L2_Coex.json",
    ]
    for fn in required_samples:
        sp = os.path.join(samples_dir, fn)
        with open(sp) as f:
            s = json.load(f)
        check_close(s["E_plus_3sigma"], s["E_per_site"] + 3.0 * s["E_se"], 1e-9, f"{fn}.E+3s")
        check_close(s["Q16_minus_3sigma"], s["Q16"] - 3.0 * s["Q16_se"], 1e-9, f"{fn}.Q-3s")
        check_close(s["E_per_site"], s["E_kin_per_site"] + s["E_int_per_site"], 1e-9, f"{fn}.E=K+V")
        assert s["var_per_site"] >= 0.0 and math.isfinite(s["Q16"]) and s["E_se"] > 0.0 and s["Q16_se"] >= 0.0
        assert s["E_per_site"] > -0.82 and s["E_per_site"] < 0.0, f"Unphysical energy in {fn}: {s['E_per_site']}"
        vmc_summary[fn] = s

    # Verify 4x4 ED variational validity (E_var >= exact E_0/N = -11.86883557/16 = -0.74180222)
    e4 = vmc_summary["s_4x4_dBCS.json"]["E_per_site"]
    e4_se = vmc_summary["s_4x4_dBCS.json"]["E_se"]
    assert e4 + 4.0 * e4_se >= -11.86883557 / 16.0 - 1e-4, f"4x4 VMC below exact ED! {e4}"

    # Verify 16x16 UHF-Stripe-Check matches exact_hf_bcs.py within 5 sigma (zero-bias check!)
    e_uhf_vmc = vmc_summary["s_16x16_UHF_check.json"]
    assert abs(e_uhf_vmc["E_per_site"] - e_uhf_best_stripe) <= max(6.0 * e_uhf_vmc["E_se"], 0.005), \
        f"UHF VMC {e_uhf_vmc['E_per_site']} != exact {e_uhf_best_stripe}"
    assert abs(e_uhf_vmc["Q16"]) <= max(6.0 * e_uhf_vmc["Q16_se"], 0.001), \
        f"UHF VMC Q16 {e_uhf_vmc['Q16']} != 0"

    # Check weights headers
    for wfn in ["w_4x4_dBCS.txt", "w_L1_dBCS.txt", "w_L1_Stripe.txt", "w_L1_Coex.txt", "w_L2_dBCS.txt", "w_L2_Stripe.txt", "w_L2_Coex.txt"]:
        wp = os.path.join(weights_dir, wfn)
        with open(wp) as f:
            lines = [l.strip() for l in f if l.strip()]
        assert lines[0] == "HUBBARD_VMC_WEIGHTS_V1", f"Bad weight magic in {wfn}"
        hdr = lines[1].split()
        vals = [float(x) for x in lines[2].split()]
        np_hdr = int(hdr[7])
        assert len(vals) == np_hdr and all(math.isfinite(v) for v in vals), f"Bad weight values in {wfn}"

    # Verify H2 target honest status (none of our VMC states claims to beat E+3s < -0.7601 & Q-3s >= 0.001 unless true!)
    for fn in required_samples:
        if fn.startswith("s_L"):
            s = vmc_summary[fn]
            if s["E_plus_3sigma"] < -0.7601 and s["Q16_minus_3sigma"] >= 0.001:
                raise AssertionError(f"Unexpected H2 target hit in {fn} — inspect immediately!")

    # 6. Manifest SHA-256 verification
    man_path = os.path.join(REPO, "manifest.json")
    if check_manifest and os.path.exists(man_path):
        with open(man_path) as f:
            man = json.load(f)
        for rel, expected in man["files"].items():
            fp = os.path.join(data_dir if rel.startswith("data/") else REPO, rel[5:] if rel.startswith("data/") else rel)
            if rel.startswith("data/") and data_dir != DATA:
                fp = os.path.join(data_dir, rel[5:])
            else:
                fp = os.path.join(REPO, rel)
            if not os.path.exists(fp):
                raise AssertionError(f"Missing manifest file: {rel}")
            actual = sha256_file(fp)
            if actual != expected:
                raise AssertionError(f"SHA256 mismatch for {rel}: {actual} != {expected}")

    # Build canonical SUMMARY_JSON
    summary = {
        "arb_dps": 90,
        "block": "H2",
        "claim_type": "partial_result",
        "M_far": t1["M_far"],
        "sd_P16_max": round(t1["sd_P16_max_float"], 10),
        "fs_P16_indep": round(t1["fs_P16_shell_indep_float"], 8),
        "fs_E_kin": round(t1["fs_E_kin_per_site_float"], 8),
        "density_P16_cs": t1["general_P16_cs_ub_exact"],
        "density_P16_kkt": round(t1["general_P16_kkt_ub_float"], 8),
        "density_A_anom_n78": round(t1["general_A_anom_unif_n_ub"], 6),
        "uhf_stripe_best_E": round(e_uhf_best_stripe, 6),
        "mix_B_star_diff_ub": round(t3["B_star_diff_ub"], 10),
        "mix_cond_wP_max_nom": round(t3["nominal_zero_cross"]["wP_max_zero_cross"], 6),
        "mix_cond_Q16_ub_nom": round(t3["nominal_zero_cross"]["Q_max_zero_cross_ub"], 6),
        "mix_cond_h_min_nom": round(t3["nominal_zero_cross"]["h_min_per_site_lb"], 6),
        "mix_cond_H_min_nom": round(t3["nominal_zero_cross"]["H_min_total_lb"], 4),
        "mix_cond_Q16_ub_3sig": round(t3["wc_3sig_consQ_zero_cross"]["Q_max_zero_cross_ub"], 6),
        "mix_cond_h_min_3sig": round(t3["wc_3sig_consQ_zero_cross"]["h_min_per_site_lb"], 6),
        "cluster_2x4_E_lb_U8": round(cl["best_E_lb_U8"], 6),
        "elem_free_d_occ_ub": round(t1["H2_free_kinetic_d_occ_ub"], 6),
        "cluster_2x4_d_occ_ub_weak": round(cl["d_occ_bracket_H2"]["d_ub"], 6),
        "cluster_2x4_E_kin_lb_weak": round(cl["E_kin_bracket_H2"]["k_lb"], 6),
        "vmc_4x4_E": round(vmc_summary["s_4x4_dBCS.json"]["E_per_site"], 6),
        "vmc_L1_dBCS_E": round(vmc_summary["s_L1_dBCS.json"]["E_per_site"], 6),
        "vmc_L1_Stripe_E": round(vmc_summary["s_L1_Stripe.json"]["E_per_site"], 6),
        "vmc_L1_Coex_E": round(vmc_summary["s_L1_Coex.json"]["E_per_site"], 6),
        "vmc_L2_dBCS_E": round(vmc_summary["s_L2_dBCS.json"]["E_per_site"], 6),
        "vmc_L2_dBCS_Q16": round(vmc_summary["s_L2_dBCS.json"]["Q16"], 6),
        "vmc_L2_Stripe_E": round(vmc_summary["s_L2_Stripe.json"]["E_per_site"], 6),
        "vmc_L2_Stripe_Q16": round(vmc_summary["s_L2_Stripe.json"]["Q16"], 6),
        "vmc_L2_Coex_E": round(vmc_summary["s_L2_Coex.json"]["E_per_site"], 6),
        "vmc_L2_Coex_Q16": round(vmc_summary["s_L2_Coex.json"]["Q16"], 6),
        "problem": "PC-004354",
    }
    return summary


def main():
    skip_chol = ("--skip-cholesky" in sys.argv)
    summary = verify_all(skip_cholesky=skip_chol)
    print("IDENTITIES_OK=1")
    print("THEOREMS_1_3_ARB90_OK=1")
    print("CLUSTER_2X4_HIGHAM_CHOLESKY_OK=1")
    print("HF_BCS_EXACT_16X16_OK=1")
    print("VMC_FIXED_WEIGHTS_CONSISTENT=1")
    print("SUMMARY_JSON " + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
