#!/usr/bin/env python3
"""
Compile verified primary-source benchmarks (arXiv OA sources inspected directly)
alongside our exact 16x16 HF/BCS and fixed-weights VMC results, and generate
data/benchmark_comparison.json and summary tables.
"""
import json
import os


LITERATURE_16X16 = [
    {
        "method": "NN-GPEPS (N_v=4, sym-proj)",
        "state": "Filled stripe (lambda_c=8, lambda_s=16)",
        "E_per_site": -0.760115, "E_se": 0.000011,
        "var_per_site": 0.01287, "var_se": 0.00024,
        "Q16_approx": 0.00014,
        "kind": "variational_published",
        "source": "Chen et al. 2026 (arXiv:2610.30321v3, Table S4 & Fig. 3b)",
    },
    {
        "method": "NN-GPEPS (N_v=3, sym-proj)",
        "state": "Filled stripe",
        "E_per_site": -0.759835, "E_se": 0.000014,
        "var_per_site": 0.0149, "var_se": 0.0007,
        "Q16_approx": None,
        "kind": "variational_published",
        "source": "Chen et al. 2026 (arXiv:2610.30321v3, Table S4)",
    },
    {
        "method": "VPQMC",
        "state": "Filled stripe",
        "E_per_site": -0.75939, "E_se": 0.00011,
        "var_per_site": None, "var_se": None,
        "Q16_approx": None,
        "kind": "variational_published",
        "source": "Shi et al. 2026 (arXiv:2612.03996, via 2610.30321v3 Table S4)",
    },
    {
        "method": "MR-nVAFQMC (K=4, tau=1.40, |G|=128)",
        "state": "Multi-ref unpaired stripe",
        "E_per_site": -0.7589, "E_se": 0.0019,
        "var_per_site": None, "var_se": None,
        "Q16_approx": None,
        "kind": "variational_published",
        "source": "Shang & Yang 2026 (arXiv:2611.16430, Table I)",
    },
    {
        "method": "BCS backflow (sym-proj)",
        "state": "Uniform d-wave paired",
        "E_per_site": -0.75878, "E_se": 0.00002,
        "var_per_site": 0.0255, "var_se": 0.0020,
        "Q16_approx": 0.0013,
        "kind": "variational_published",
        "source": "Chen et al. 2026 (arXiv:2610.30321v3, Table S4 & Fig. 3b)",
    },
    {
        "method": "VAFQMC (Sorella 2023)",
        "state": "Projected trial state",
        "E_per_site": -0.75865, "E_se": 0.00003,
        "var_per_site": 0.0059, "var_se": 0.0008,
        "Q16_approx": None,
        "kind": "variational_published",
        "source": "Sorella 2023 PRB 107, 115133 (via 2610.30321v3 Table S4)",
    },
    {
        "method": "NN-fPEPS (D=4, sym-proj)",
        "state": "Filled stripe",
        "E_per_site": -0.75851, "E_se": 0.00002,
        "var_per_site": 0.0256, "var_se": 0.0006,
        "Q16_approx": None,
        "kind": "variational_published",
        "source": "Chen et al. 2026 (arXiv:2610.30321v3, Table S4)",
    },
    {
        "method": "Pfaffian backflow (sym-proj)",
        "state": "Paired (Pfaffian)",
        "E_per_site": -0.758130, "E_se": 0.000006,
        "var_per_site": 0.0259, "var_se": 0.0002,
        "Q16_approx": 0.0013,
        "kind": "variational_published",
        "source": "Chen et al. 2026 (arXiv:2610.30321v3, Table S4 & Fig. 3b)",
    },
    {
        "method": "ACE (det backflow, unproj)",
        "state": "Unpaired determinant",
        "E_per_site": -0.7573, "E_se": None,
        "var_per_site": None, "var_se": None,
        "Q16_approx": None,
        "kind": "variational_published",
        "source": "Gu et al. 2026 PRX Intell. 1, 023001 (via 2610.30321v3 Table S4)",
    },
    {
        "method": "NN-GPEPS (zero-var extrap.)",
        "state": "Filled stripe (NOT variational)",
        "E_per_site": -0.7622, "E_se": 0.0007,
        "var_per_site": None, "var_se": None,
        "Q16_approx": None,
        "kind": "extrapolated_nonvariational",
        "source": "Chi, Chen, Chan 2026 (arXiv:2611.26604, via 2610.30321v3 Table S4)",
    },
    {
        "method": "fPEPS (D->inf extrap.)",
        "state": "Filled stripe (NOT variational)",
        "E_per_site": -0.7602, "E_se": 0.0014,
        "var_per_site": None, "var_se": None,
        "Q16_approx": None,
        "kind": "extrapolated_nonvariational",
        "source": "Chen et al. 2026 (arXiv:2610.30321v3, Table S4)",
    },
]

LITERATURE_OTHER_GEOM = [
    {
        "geometry": "Thermodynamic limit (AFQMC+DMRG)",
        "E_per_site": -0.767, "E_se": 0.004,
        "order_note": "Filled stripe (lambda_c=8) favored; range -0.767 +/- 0.004t",
        "source": "Zheng et al. 2017 Science (arXiv:1701.00054)",
    },
    {
        "geometry": "TDL / wide cylinders (AFQMC+DMRG)",
        "E_per_site": None, "E_se": None,
        "order_note": "Delta_inf(0) = 0.003(6) (absence of d-wave SC)",
        "source": "Qin et al. 2020 PRX 10, 031016 (arXiv:1910.08931)",
    },
    {
        "geometry": "32x8 cylinder PBC (DMRG)",
        "E_per_site": -0.75551, "E_se": None,
        "order_note": "xi_SC = 1.3, xi_spin = 2.6 (short-ranged SC)",
        "source": "Jiang et al. 2026 (arXiv:2511.18644, Table S1)",
    },
    {
        "geometry": "32x8 cylinder ABC (DMRG)",
        "E_per_site": -0.75184, "E_se": None,
        "order_note": "xi_SC = 1.4, xi_spin = 5.5 (short-ranged SC)",
        "source": "Jiang et al. 2026 (arXiv:2511.18644, Table S1)",
    },
    {
        "geometry": "TDL infinite lattice certified upper bound",
        "E_per_site": -0.731144, "E_se": None,
        "order_note": "Rigorous certified strip upper bound (PC-4354 H13 #7031)",
        "source": "OpenRSI PC-4354 H13 #7031 (wjw12)",
    },
    {
        "geometry": "TDL infinite lattice Lean lower bound",
        "E_per_site": -0.813065, "E_se": None,
        "order_note": "Lean-verified lower bound (hubbard-2d-lean H13-energy-lower)",
        "source": "OpenRSI Foundation hubbard-2d-lean",
    },
]


def main():
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(repo_dir, "data")
    samples_dir = os.path.join(data_dir, "samples")
    ours_vmc = []
    for fn in sorted(os.listdir(samples_dir)) if os.path.isdir(samples_dir) else []:
        if fn.endswith(".json"):
            with open(os.path.join(samples_dir, fn)) as f:
                ours_vmc.append(json.load(f))
    out = {
        "literature_16x16_PBC_U8_n78": LITERATURE_16X16,
        "literature_other_geometries_U8_n78": LITERATURE_OTHER_GEOM,
        "our_fixed_weight_vmc": ours_vmc,
    }
    path = os.path.join(data_dir, "benchmark_comparison.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {path} ({len(LITERATURE_16X16)} lit 16x16, {len(LITERATURE_OTHER_GEOM)} other geom, {len(ours_vmc)} VMC runs)")


if __name__ == "__main__":
    main()
