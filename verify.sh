#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=16
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_DIR"

# Verify Python verifier + exact Arb + Cholesky + HF/BCS + VMC fixed weights + manifest
python3 src/verify.py

# Compile portable deterministic C++ binary (no -march=native) & run self-test + fixed-weight 4x4 check
TMP_BIN="$(mktemp /tmp/vmc_hubbard16_XXXXXX)"
TMP_JS="$(mktemp /tmp/vmc_4x4_check_XXXXXX.json)"
trap 'rm -f "$TMP_BIN" "$TMP_JS"' EXIT
g++ -O3 -ffp-contract=off -std=c++17 -fopenmp src/vmc_hubbard16.cpp -o "$TMP_BIN"
"$TMP_BIN" --self-test
if [ -f data/models/model_4x4_dBCS.txt ] && [ -f data/weights/w_4x4_dBCS.txt ]; then
  "$TMP_BIN" --mode sample --model data/models/model_4x4_dBCS.txt \
    --weights data/weights/w_4x4_dBCS.txt --out "$TMP_JS" \
    --chains 16 --burn 40 --meas 160 --mstride 2 --ostride 10 --seed 9001 > /dev/null
  python3 - "$TMP_JS" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
assert s["E_per_site"] + 4 * s["E_se"] >= -11.86883557 / 16.0 - 1e-4, f"4x4 replay below ED: {s['E_per_site']}"
assert s["var_per_site"] >= 0.0 and -0.8 < s["E_per_site"] < 0.0
print(f"VMC_4X4_FIXED_WEIGHT_REPLAY_OK=1 E={s['E_per_site']:.6f}({s['E_se']:.6f})")
PY
fi
echo "VERIFY_ALL_PASS"
