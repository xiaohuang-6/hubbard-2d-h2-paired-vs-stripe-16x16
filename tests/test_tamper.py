#!/usr/bin/env python3
"""
17 adversarial tamper tests for PC-4354 block H2 verification suite.
Copies repo/data + manifest.json to a temp dir, applies 17 distinct corruptions
one by one, and verifies that verify.verify_all() rejects EVERY single one.
"""
import json
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
DATA = os.path.join(REPO, "data")
sys.path.insert(0, SRC)
import verify


def load_json(p):
    with open(p) as f:
        return json.load(f)


def save_json(p, obj):
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)


def run_tamper(name, mutate_fn, check_manifest=False, skip_cholesky=True):
    with tempfile.TemporaryDirectory() as td:
        dd = os.path.join(td, "data")
        shutil.copytree(DATA, dd)
        mutate_fn(dd)
        try:
            verify.verify_all(data_dir=dd, check_manifest=check_manifest, skip_cholesky=skip_cholesky)
        except Exception as exc:
            print(f"[REJECTED] {name}: {type(exc).__name__}: {str(exc)[:100]}")
            return True
        print(f"[MISSED!!] {name}: verify_all unexpectedly PASSED!")
        return False


def main():
    tests = [
        ("T01_M_far_158", lambda d: (j := load_json(f"{d}/exact_theorems.json"), j["theorem1"].update({"M_far": 158}), save_json(f"{d}/exact_theorems.json", j)), False, True),
        ("T02_sd_P16_max_tightened", lambda d: (j := load_json(f"{d}/exact_theorems.json"), j["theorem1"].update({"sd_P16_max_float": 0.0017000000}), save_json(f"{d}/exact_theorems.json", j)), False, True),
        ("T03_fs_P16_corrupted", lambda d: (j := load_json(f"{d}/exact_theorems.json"), j["theorem1"].update({"fs_P16_shell_indep_float": 0.00065}), save_json(f"{d}/exact_theorems.json", j)), False, True),
        ("T04_density_cs_6_32", lambda d: (j := load_json(f"{d}/exact_theorems.json"), j["theorem1"].update({"general_P16_cs_ub_exact": "6/32"}), save_json(f"{d}/exact_theorems.json", j)), False, True),
        ("T05_mix_h_min_weakened", lambda d: (j := load_json(f"{d}/exact_theorems.json"), j["theorem3"]["nominal_zero_cross"].update({"h_min_per_site_lb": 0.00010}), save_json(f"{d}/exact_theorems.json", j)), False, True),
        ("T06_mix_Q_ub_corrupted", lambda d: (j := load_json(f"{d}/exact_theorems.json"), j["theorem3"]["nominal_zero_cross"].update({"Q_max_zero_cross_ub": 0.000153}), save_json(f"{d}/exact_theorems.json", j)), False, True),
        ("T07_cluster_E_lb_overclaimed", lambda d: (j := load_json(f"{d}/cluster_lb.json"), j["by_U"]["8.0"].update({"e_lb_certified": j["by_U"]["8.0"]["e_lb_certified"] + 1e-4}), j.update({"best_E_lb_U8": j["by_U"]["8.0"]["e_lb_certified"]}), save_json(f"{d}/cluster_lb.json", j)), False, False),
        ("T08_cluster_edge_weight_sum", lambda d: (j := load_json(f"{d}/cluster_lb.json"), j["by_U"]["8.0"]["weights"].update({"v_end": j["by_U"]["8.0"]["weights"]["v_end"] - 0.05}), save_json(f"{d}/cluster_lb.json", j)), False, True),
        ("T09_cluster_d_occ_ub_corrupt", lambda d: (j := load_json(f"{d}/cluster_lb.json"), j["d_occ_bracket_H2"].update({"d_ub": 0.05}), save_json(f"{d}/cluster_lb.json", j)), False, True),
        ("T10_SD_Q16_nonzero", lambda d: (j := load_json(f"{d}/exact_hf_bcs_16x16.json"), [s.update({"Q16": 0.0011}) for s in j["states"] if s["name"] == "UHF-Stripe-8-16-site"], save_json(f"{d}/exact_hf_bcs_16x16.json", j)), False, True),
        ("T11_SD_P16_exceeds_ceiling", lambda d: (j := load_json(f"{d}/exact_hf_bcs_16x16.json"), [s.update({"P16_raw": 0.0020}) for s in j["states"] if s["name"] == "SD-Pmax"], save_json(f"{d}/exact_hf_bcs_16x16.json", j)), False, True),
        ("T12_weights_header_corrupt", lambda d: open(f"{d}/weights/w_L2_dBCS.txt", "w").write("BAD_MAGIC\n"), False, True),
        ("T13_vmc_E_falsified_H2_hit", lambda d: (j := load_json(f"{d}/samples/s_L2_dBCS.json"), j.update({"E_per_site": -0.7625, "E_plus_3sigma": -0.7625 + 3 * j["E_se"], "E_kin_per_site": -0.7625 - j["E_int_per_site"], "Q16": 0.0015, "Q16_minus_3sigma": 0.0015 - 3 * j["Q16_se"]}), save_json(f"{d}/samples/s_L2_dBCS.json", j)), False, True),
        ("T14_vmc_Q_minus_3s_inconsistent", lambda d: (j := load_json(f"{d}/samples/s_L2_Stripe.json"), j.update({"Q16_minus_3sigma": j["Q16"] + 0.001}), save_json(f"{d}/samples/s_L2_Stripe.json", j)), False, True),
        ("T15_vmc_4x4_below_ED", lambda d: (j := load_json(f"{d}/samples/s_4x4_dBCS.json"), j.update({"E_per_site": -0.7500, "E_plus_3sigma": -0.7500 + 3 * j["E_se"], "E_kin_per_site": -0.7500 - j["E_int_per_site"]}), save_json(f"{d}/samples/s_4x4_dBCS.json", j)), False, True),
        ("T16_manifest_sha256_mismatch", lambda d: (j := load_json(f"{d}/exact_theorems.json"), j.update({"note": "tampered"}), save_json(f"{d}/exact_theorems.json", j)), True, True),
        ("T17_mix_B_star_tightened", lambda d: (j := load_json(f"{d}/exact_theorems.json"), j["theorem3"].update({"B_star_diff_ub": 0.001}), save_json(f"{d}/exact_theorems.json", j)), False, True),
    ]
    rejected = sum(1 for name, fn, cm, sc in tests if run_tamper(name, fn, check_manifest=cm, skip_cholesky=sc))
    print(f"TAMPER_TESTS_REJECTED={rejected}/{len(tests)}")
    sys.exit(0 if rejected == len(tests) else 1)


if __name__ == "__main__":
    main()
