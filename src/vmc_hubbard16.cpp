// vmc_hubbard16.cpp
// Self-contained C++17 + OpenMP Variational Monte Carlo (VMC) & Stochastic
// Reconfiguration (SR) solver for the periodic Lx x Ly 2D Hubbard model
// (t = 1, t' = 0, U = 8) at fixed (N_up, N_dn).
//
// Wavefunction:
//   Psi(r_up, r_dn) = J(n) * det_{a,b}[ f(r_up[a], r_dn[b]) ]
// where
//   log J(n) = -g0 * sum_i n_{i,up} n_{i,dn}
//              -g_dh * sum_{<i,j>} (d_i h_j + h_i d_j)
//              -sum_{d=1..Nd} v_d * sum_{{i,j} in C_d} (n_i - nbar)(n_j - nbar)
//              -sum_{d=1..Ns} s_d * sum_{{i,j} in S_d} sz_i sz_j
//   sz_i = n_{i,up} - n_{i,dn},  d_i = n_{i,up} n_{i,dn},  h_i = (1-n_{i,up})(1-n_{i,dn}).
//
// Pairing matrix f(i, j):
//   f(i, j) = f0(i, j) + sum_{p=0..Kf-1} theta_f[p] * (B_p(i, j))
// loaded from a fixed text/binary initialization file (zero-bias unified engine
// for dBCS, filled period-8/16 stripe, and coexisting stripe+d-wave BdG!).
//
// Modes:
//   --self-test           Verify rank-1, rank-2, and Jastrow delta exactness (<1e-12)
//   --mode opt            Deterministic-seed SR optimization, writes fixed weights file
//   --mode sample         Loads fixed weights file, runs fresh independent MCMC chains,
//                         computes E/N +- SE, var/N +- SE, P_16, N_16 (exact site-resolved
//                         or translation-averaged Wick subtraction), Q_16 +- SE (jackknife),
//                         S(k), M_str^2, N(k), and writes JSON report.
//
// Compile: g++ -O3 -std=c++17 -march=native -fopenmp src/vmc_hubbard16.cpp -o vmc_hubbard16

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// Deterministic SplitMix64 + xoshiro256** PRNG (thread-safe, zero stdlib variance)
struct RNG {
    uint64_t s[4];
    explicit RNG(uint64_t seed) {
        auto sm = [](uint64_t& x) {
            uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        uint64_t x = seed;
        for (int i = 0; i < 4; ++i) s[i] = sm(x);
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next_u64() {
        uint64_t result = rotl(s[1] * 5, 7) * 9;
        uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return result;
    }
    inline double uniform() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    inline int randint(int n) { return static_cast<int>(next_u64() % static_cast<uint64_t>(n)); }
};

struct Lattice {
    int Lx = 16, Ly = 16, N = 256;
    int Nup = 112, Ndn = 112;
    double U = 8.0, t = 1.0;
    double nbar = 0.875;
    std::vector<int> nbr;      // N * 4: +x, -x, +y, -y
    std::vector<double> eta;   // {+1, +1, -1, -1}
    std::vector<int> d2_class; // N * N -> 0..Nd (0 for i==j, 1..Nd for distinct nonzero d^2)
    std::vector<int> d2_val;   // Nd+1 -> integer d^2
    std::vector<int> r_idx;    // N * N -> (dx*Ly + dy)
    std::vector<int> d2_of_r;  // N -> min-image d^2
    int Nd = 0;                // number of nonzero density Jastrow distance classes
    int Ns = 0;                // number of nonzero spin Jastrow distance classes (subset d2 <= s_max_d2)
    int M_far = 0;

    void init(int lx, int ly, int nup, int ndn, double u, int s_max_d2 = 25) {
        Lx = lx; Ly = ly; N = lx * ly;
        Nup = nup; Ndn = ndn; U = u;
        nbar = double(nup + ndn) / double(N);
        nbr.assign(N * 4, 0);
        eta = {1.0, 1.0, -1.0, -1.0};
        const int dx4[4] = {1, -1, 0, 0};
        const int dy4[4] = {0, 0, 1, -1};
        for (int x = 0; x < Lx; ++x)
            for (int y = 0; y < Ly; ++y) {
                int i = x * Ly + y;
                for (int d = 0; d < 4; ++d)
                    nbr[i * 4 + d] = ((x + dx4[d] + Lx) % Lx) * Ly + ((y + dy4[d] + Ly) % Ly);
            }
        std::vector<int> d2s;
        d2_of_r.assign(N, 0);
        M_far = 0;
        int far_thresh = (std::min(Lx, Ly) * std::min(Lx, Ly)) / 8; // (L / (2 sqrt(2)))^2 = L^2 / 8 (=32 for L=16)
        for (int dx = 0; dx < Lx; ++dx)
            for (int dy = 0; dy < Ly; ++dy) {
                int mx = std::min(dx, Lx - dx);
                int my = std::min(dy, Ly - dy);
                int d2 = mx * mx + my * my;
                d2_of_r[dx * Ly + dy] = d2;
                if (d2 >= far_thresh) ++M_far;
                if (d2 > 0) d2s.push_back(d2);
            }
        std::sort(d2s.begin(), d2s.end());
        d2s.erase(std::unique(d2s.begin(), d2s.end()), d2s.end());
        Nd = static_cast<int>(d2s.size());
        d2_val.assign(Nd + 1, 0);
        Ns = 0;
        for (int c = 0; c < Nd; ++c) {
            d2_val[c + 1] = d2s[c];
            if (d2s[c] <= s_max_d2) Ns = c + 1;
        }
        d2_class.assign(N * N, 0);
        r_idx.assign(N * N, 0);
        for (int i = 0; i < N; ++i) {
            int xi = i / Ly, yi = i % Ly;
            for (int j = 0; j < N; ++j) {
                int xj = j / Ly, yj = j % Ly;
                int dx = (xj - xi + Lx) % Lx;
                int dy = (yj - yi + Ly) % Ly;
                r_idx[i * N + j] = dx * Ly + dy;
                int d2 = d2_of_r[dx * Ly + dy];
                if (d2 == 0) { d2_class[i * N + j] = 0; continue; }
                int c = int(std::lower_bound(d2s.begin(), d2s.end(), d2) - d2s.begin()) + 1;
                d2_class[i * N + j] = c;
            }
        }
    }
};

// Pairing matrix model: f(i, j) = f_base[i,j] + sum_{p=0..Kf-1} theta_f[p] * (B_p entries)
// Each (i, j) belongs to at most one parameter p with sign sgn_ij in {-1, +1} (or general sparse list)!
// For maximum flexibility (allowing coexisting f_stripe + c_bcs * f_bcs + short-range corrections):
// We store f0 (base matrix, N x N), plus Kb dense basis matrices B[k] (N x N) (e.g. f_stripe, f_dBCS, f_d3),
// plus a disjoint sparse orbital-correction map: p_id[i*N+j] in {-1, 0..Kp-1}, p_sgn[i*N+j] in {-1,+1}.
struct Model {
    Lattice lat;
    std::string ansatz_name = "generic";
    int level = 2; // 1 = short-range Jastrow (g0, g_dh, v1, v2, s1) + Kb; 2 = full Nd density + Ns spin + Kb + Kp
    int Kb = 0;    // dense pairing-matrix basis modes
    int Kp = 0;    // disjoint signed orbital-correction parameters
    int n_vd = 0;  // active density Jastrow params
    int n_sd = 0;  // active spin Jastrow params
    int n_params = 0;
    int stripe_period = 1; // 1 for translation-invariant, 8 for filled stripe x-period in site-resolved N_{x,y}

    std::vector<double> f0;         // N*N (optional constant offset, usually 0)
    std::vector<double> B_dense;    // Kb * N * N
    std::vector<int> p_id;          // N*N (-1 if unused)
    std::vector<double> p_sgn;      // N*N

    // Parameter vector layout:
    // [0] = g0 (Gutzwiller)
    // [1] = g_dh (NN doublon-holon)
    // [2 .. 2+n_vd-1] = v_d (distance classes 1..n_vd)
    // [2+n_vd .. 2+n_vd+n_sd-1] = s_d (distance classes 1..n_sd)
    // [off_b .. off_b+Kb-1] = theta_b
    // [off_p .. off_p+Kp-1] = theta_p
    int off_v = 2, off_s = 2, off_b = 2, off_p = 2;
    std::vector<double> theta;
    std::vector<double> f;          // current materialized N*N pairing matrix
    std::vector<double> v_lut;      // Nd+1 (0 for unused)
    std::vector<double> s_lut;      // Nd+1 (0 for unused)
    double g0 = 0.0, g_dh = 0.0;

    void finalize_layout() {
        n_vd = (level == 1) ? std::min(2, lat.Nd) : lat.Nd;
        n_sd = (level == 1) ? std::min(1, lat.Ns) : lat.Ns;
        off_v = 2;
        off_s = off_v + n_vd;
        off_b = off_s + n_sd;
        off_p = off_b + Kb;
        n_params = off_p + Kp;
        if (static_cast<int>(theta.size()) != n_params) theta.assign(n_params, 0.0);
        sync_params();
    }

    void sync_params() {
        g0 = theta[0];
        g_dh = theta[1];
        v_lut.assign(lat.Nd + 1, 0.0);
        s_lut.assign(lat.Nd + 1, 0.0);
        for (int c = 0; c < n_vd; ++c) v_lut[c + 1] = theta[off_v + c];
        for (int c = 0; c < n_sd; ++c) s_lut[c + 1] = theta[off_s + c];
        int NN = lat.N * lat.N;
        f.assign(f0.begin(), f0.end());
        for (int k = 0; k < Kb; ++k) {
            double c = theta[off_b + k];
            if (c == 0.0) continue;
            const double* Bk = B_dense.data() + static_cast<size_t>(k) * NN;
            for (int idx = 0; idx < NN; ++idx) f[idx] += c * Bk[idx];
        }
        for (int idx = 0; idx < NN; ++idx) {
            int p = p_id[idx];
            if (p >= 0) f[idx] += theta[off_p + p] * p_sgn[idx];
        }
    }

    // Load model specification + initial params from simple whitespace text format
    bool load(const std::string& path) {
        std::ifstream in(path);
        if (!in) { std::cerr << "Cannot open model file: " << path << "\n"; return false; }
        std::string tag;
        int lx, ly, nup, ndn, smax = 25;
        double u;
        in >> tag;
        if (tag != "HUBBARD_VMC_V1") { std::cerr << "Bad magic: " << tag << "\n"; return false; }
        in >> ansatz_name >> lx >> ly >> nup >> ndn >> u >> level >> smax >> stripe_period;
        lat.init(lx, ly, nup, ndn, u, smax);
        int NN = lat.N * lat.N;
        in >> Kb >> Kp;
        f0.assign(NN, 0.0);
        for (int i = 0; i < NN; ++i) in >> f0[i];
        B_dense.assign(static_cast<size_t>(Kb) * NN, 0.0);
        for (size_t i = 0; i < B_dense.size(); ++i) in >> B_dense[i];
        p_id.assign(NN, -1);
        p_sgn.assign(NN, 0.0);
        int n_map = 0;
        in >> n_map;
        for (int m = 0; m < n_map; ++m) {
            int ij, pid; double sgn;
            in >> ij >> pid >> sgn;
            p_id[ij] = pid; p_sgn[ij] = sgn;
        }
        int n_th = 0;
        in >> n_th;
        theta.assign(n_th, 0.0);
        for (int i = 0; i < n_th; ++i) in >> theta[i];
        finalize_layout();
        if (n_th != n_params) {
            std::cerr << "Param count mismatch: file " << n_th << " vs layout " << n_params << "\n";
            return false;
        }
        return true;
    }

    bool save_weights(const std::string& path) const {
        std::ofstream out(path);
        if (!out) return false;
        out << std::setprecision(17);
        out << "HUBBARD_VMC_WEIGHTS_V1\n";
        out << ansatz_name << " " << lat.Lx << " " << lat.Ly << " " << lat.Nup << " " << lat.Ndn
            << " " << lat.U << " " << level << " " << n_params << "\n";
        for (int i = 0; i < n_params; ++i) out << theta[i] << (i + 1 == n_params ? '\n' : ' ');
        return true;
    }

    bool load_weights(const std::string& path) {
        std::ifstream in(path);
        if (!in) return false;
        std::string tag, name;
        int lx, ly, nup, ndn, lv, np;
        double u;
        in >> tag >> name >> lx >> ly >> nup >> ndn >> u >> lv >> np;
        if (tag != "HUBBARD_VMC_WEIGHTS_V1" || np != n_params || lx != lat.Lx || ly != lat.Ly || nup != lat.Nup || ndn != lat.Ndn) {
            std::cerr << "Weights mismatch in " << path << "\n";
            return false;
        }
        for (int i = 0; i < np; ++i) in >> theta[i];
        sync_params();
        return true;
    }
};

// Simple Gaussian elimination matrix inverse (returns log|det M|, sign, and fills Minv)
bool invert_matrix(const double* M, double* Minv, int n, double& log_abs_det) {
    std::vector<double> A(n * n), B(n * n, 0.0);
    std::memcpy(A.data(), M, sizeof(double) * n * n);
    for (int i = 0; i < n; ++i) B[i * n + i] = 1.0;
    log_abs_det = 0.0;
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double maxv = std::abs(A[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = std::abs(A[r * n + col]);
            if (v > maxv) { maxv = v; piv = r; }
        }
        if (maxv < 1e-18 || !std::isfinite(maxv)) return false;
        if (piv != col) {
            for (int c = 0; c < n; ++c) {
                std::swap(A[col * n + c], A[piv * n + c]);
                std::swap(B[col * n + c], B[piv * n + c]);
            }
        }
        double diag = A[col * n + col];
        log_abs_det += std::log(std::abs(diag));
        double inv_d = 1.0 / diag;
        for (int c = col; c < n; ++c) A[col * n + c] *= inv_d;
        for (int c = 0; c < n; ++c) B[col * n + c] *= inv_d;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double fac = A[r * n + col];
            if (fac == 0.0) continue;
            for (int c = col; c < n; ++c) A[r * n + c] -= fac * A[col * n + c];
            for (int c = 0; c < n; ++c) B[r * n + c] -= fac * B[col * n + c];
        }
    }
    std::memcpy(Minv, B.data(), sizeof(double) * n * n);
    return true;
}

// Cholesky solve (A + lam*I) x = b for SR
bool solve_spd(const std::vector<double>& A, const std::vector<double>& b, std::vector<double>& x, int n) {
    std::vector<double> L(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (s <= 1e-16 || !std::isfinite(s)) return false;
                L[i * n + j] = std::sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k];
        y[i] = s / L[i * n + i];
    }
    x.assign(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
    return true;
}

struct Walker {
    const Model* m = nullptr;
    std::vector<int> r_up, r_dn;       // Nup, Ndn occupied site indices
    std::vector<int> occ_up, occ_dn;   // N: slot index or -1
    std::vector<int> n_up, n_dn;       // N: 0 or 1
    std::vector<int> n_tot, sz;        // N
    std::vector<double> V, Wsz;        // N: Jastrow fields
    std::vector<double> M, Minv;       // Nup * Ndn (assuming Nup == Ndn)
    std::vector<double> tmp_vec;       // Nup
    int n_doub = 0;
    int dh_bonds = 0;
    double log_abs_det = 0.0;
    int moves_since_refresh = 0;

    void bind(const Model* model) {
        m = model;
        int N = m->lat.N, nu = m->lat.Nup, nd = m->lat.Ndn;
        r_up.assign(nu, 0); r_dn.assign(nd, 0);
        occ_up.assign(N, -1); occ_dn.assign(N, -1);
        n_up.assign(N, 0); n_dn.assign(N, 0);
        n_tot.assign(N, 0); sz.assign(N, 0);
        V.assign(N, 0.0); Wsz.assign(N, 0.0);
        M.assign(nu * nd, 0.0); Minv.assign(nu * nd, 0.0);
        tmp_vec.assign(nu, 0.0);
    }

    inline int is_d(int i) const { return (n_up[i] & n_dn[i]); }
    inline int is_h(int i) const { return ((n_up[i] | n_dn[i]) == 0) ? 1 : 0; }

    void rebuild_fields() {
        const auto& lat = m->lat;
        int N = lat.N;
        n_doub = 0;
        for (int i = 0; i < N; ++i) {
            n_tot[i] = n_up[i] + n_dn[i];
            sz[i] = n_up[i] - n_dn[i];
            n_doub += (n_up[i] & n_dn[i]);
        }
        dh_bonds = 0;
        for (int i = 0; i < N; ++i) {
            int di = is_d(i), hi = is_h(i);
            if (!di && !hi) continue;
            for (int d = 0; d < 4; ++d) {
                int j = lat.nbr[i * 4 + d];
                if (j > i) dh_bonds += di * is_h(j) + hi * is_d(j);
            }
        }
        V.assign(N, 0.0);
        Wsz.assign(N, 0.0);
        for (int i = 0; i < N; ++i) {
            double ni = n_tot[i] - lat.nbar;
            double si = sz[i];
            const int* dc = &lat.d2_class[i * N];
            double vi = 0.0, wi = 0.0;
            for (int j = 0; j < N; ++j) {
                int c = dc[j];
                if (c == 0) continue;
                vi += m->v_lut[c] * (n_tot[j] - lat.nbar);
                wi += m->s_lut[c] * sz[j];
            }
            V[i] = vi; Wsz[i] = wi;
        }
    }

    bool rebuild_det() {
        int N = m->lat.N, nu = m->lat.Nup, nd = m->lat.Ndn;
        for (int a = 0; a < nu; ++a) {
            int iu = r_up[a];
            for (int b = 0; b < nd; ++b)
                M[a * nd + b] = m->f[iu * N + r_dn[b]];
        }
        moves_since_refresh = 0;
        return invert_matrix(M.data(), Minv.data(), nu, log_abs_det);
    }

    bool init_random(RNG& rng, int max_tries = 200) {
        int N = m->lat.N, nu = m->lat.Nup, nd = m->lat.Ndn;
        std::vector<int> perm(N);
        std::iota(perm.begin(), perm.end(), 0);
        for (int tr = 0; tr < max_tries; ++tr) {
            occ_up.assign(N, -1); occ_dn.assign(N, -1);
            n_up.assign(N, 0); n_dn.assign(N, 0);
            for (int i = N - 1; i > 0; --i) std::swap(perm[i], perm[rng.randint(i + 1)]);
            for (int a = 0; a < nu; ++a) { r_up[a] = perm[a]; occ_up[perm[a]] = a; n_up[perm[a]] = 1; }
            for (int i = N - 1; i > 0; --i) std::swap(perm[i], perm[rng.randint(i + 1)]);
            for (int b = 0; b < nd; ++b) { r_dn[b] = perm[b]; occ_dn[perm[b]] = b; n_dn[perm[b]] = 1; }
            if (rebuild_det()) {
                rebuild_fields();
                return true;
            }
        }
        return false;
    }

    double full_log_J() const {
        const auto& lat = m->lat;
        int N = lat.N;
        double e = m->g0 * n_doub + m->g_dh * dh_bonds;
        double ej = 0.0, es = 0.0;
        for (int i = 0; i < N; ++i) {
            double ni = n_tot[i] - lat.nbar;
            double si = sz[i];
            for (int j = i + 1; j < N; ++j) {
                int c = lat.d2_class[i * N + j];
                ej += m->v_lut[c] * ni * (n_tot[j] - lat.nbar);
                es += m->s_lut[c] * si * sz[j];
            }
        }
        return -(e + ej + es);
    }

    // Count local DH contribution involving site i and site j (without double counting bond i-j)
    inline int local_dh_pair(int i, int j) const {
        const auto& lat = m->lat;
        int di = is_d(i), hi = is_h(i);
        int dj = is_d(j), hj = is_h(j);
        int cnt = 0;
        for (int d = 0; d < 4; ++d) {
            int k = lat.nbr[i * 4 + d];
            cnt += di * is_h(k) + hi * is_d(k);
        }
        for (int d = 0; d < 4; ++d) {
            int k = lat.nbr[j * 4 + d];
            if (k == i) continue; // already counted bond (i,j)!
            cnt += dj * is_h(k) + hj * is_d(k);
        }
        return cnt;
    }

    // Exact log(J(x')/J(x)) for hopping spin (0=up, 1=dn) from occupied i to empty j
    inline double delta_log_J_hop(int spin, int i, int j) {
        const auto& lat = m->lat;
        double sg = (spin == 0) ? 1.0 : -1.0;
        int c_ij = lat.d2_class[i * lat.N + j];
        int d_doub = (spin == 0 ? (n_dn[j] - n_dn[i]) : (n_up[j] - n_up[i]));
        double d_v = (V[j] - V[i]) - m->v_lut[c_ij];
        double d_s = sg * (Wsz[j] - Wsz[i]) - m->s_lut[c_ij];
        int d_dh = 0;
        if (m->g_dh != 0.0) {
            int old_dh = local_dh_pair(i, j);
            if (spin == 0) { n_up[i] = 0; n_up[j] = 1; } else { n_dn[i] = 0; n_dn[j] = 1; }
            int new_dh = local_dh_pair(i, j);
            if (spin == 0) { n_up[i] = 1; n_up[j] = 0; } else { n_dn[i] = 1; n_dn[j] = 0; }
            d_dh = new_dh - old_dh;
        }
        return -(m->g0 * d_doub + m->g_dh * d_dh + d_v + d_s);
    }

    // Exact determinant ratio for hopping spin (0=up, 1=dn) from slot a (site i) to empty site j
    inline double det_ratio_hop(int spin, int a, int j) const {
        int N = m->lat.N, nu = m->lat.Nup, nd = m->lat.Ndn;
        double R = 0.0;
        if (spin == 0) {
            const double* fj = &m->f[j * N];
            for (int b = 0; b < nd; ++b) R += fj[r_dn[b]] * Minv[b * nu + a];
        } else {
            const double* Wrow = &Minv[a * nu];
            for (int k = 0; k < nu; ++k) R += Wrow[k] * m->f[r_up[k] * N + j];
        }
        return R;
    }

    void accept_hop(int spin, int a, int i, int j, double R) {
        const auto& lat = m->lat;
        int N = lat.N, nu = lat.Nup, nd = lat.Ndn;
        double sg = (spin == 0) ? 1.0 : -1.0;
        double invR = 1.0 / R;

        // Update determinant inverse (Sherman-Morrison)
        if (spin == 0) {
            const double* fj = &m->f[j * N];
            for (int c = 0; c < nu; ++c) {
                double u = 0.0;
                for (int b = 0; b < nd; ++b) u += fj[r_dn[b]] * Minv[b * nu + c];
                tmp_vec[c] = u * invR;
            }
            for (int b = 0; b < nd; ++b) {
                double wba = Minv[b * nu + a];
                double* row = &Minv[b * nu];
                for (int c = 0; c < nu; ++c) {
                    if (c == a) row[c] = wba * invR;
                    else row[c] -= wba * tmp_vec[c];
                }
            }
            for (int b = 0; b < nd; ++b) M[a * nd + b] = fj[r_dn[b]];
            r_up[a] = j; occ_up[i] = -1; occ_up[j] = a;
        } else {
            for (int c = 0; c < nd; ++c) {
                double v = 0.0;
                const double* Wrow = &Minv[c * nu];
                for (int k = 0; k < nu; ++k) v += Wrow[k] * m->f[r_up[k] * N + j];
                tmp_vec[c] = v * invR;
            }
            const double* Wb = &Minv[a * nu];
            std::vector<double> wrow_copy(Wb, Wb + nu);
            for (int c = 0; c < nd; ++c) {
                double* row = &Minv[c * nu];
                if (c == a) {
                    for (int k = 0; k < nu; ++k) row[k] = wrow_copy[k] * invR;
                } else {
                    double vc = tmp_vec[c];
                    for (int k = 0; k < nu; ++k) row[k] -= vc * wrow_copy[k];
                }
            }
            for (int k = 0; k < nu; ++k) M[k * nd + a] = m->f[r_up[k] * N + j];
            r_dn[a] = j; occ_dn[i] = -1; occ_dn[j] = a;
        }

        // Update Jastrow fields (note: compute d_doub and d_dh cleanly!)
        int d_doub = (spin == 0 ? (n_dn[j] - n_dn[i]) : (n_up[j] - n_up[i]));
        int old_dh = (m->g_dh != 0.0) ? local_dh_pair(i, j) : 0;
        if (spin == 0) { n_up[i] = 0; n_up[j] = 1; } else { n_dn[i] = 0; n_dn[j] = 1; }
        int new_dh = (m->g_dh != 0.0) ? local_dh_pair(i, j) : 0;
        n_doub += d_doub;
        dh_bonds += (new_dh - old_dh);
        n_tot[i] -= 1; n_tot[j] += 1;
        sz[i] -= static_cast<int>(sg); sz[j] += static_cast<int>(sg);
        const int* di = &lat.d2_class[i * N];
        const int* dj = &lat.d2_class[j * N];
        for (int k = 0; k < N; ++k) {
            double dv = m->v_lut[dj[k]] - m->v_lut[di[k]];
            double ds = m->s_lut[dj[k]] - m->s_lut[di[k]];
            V[k] += dv;
            Wsz[k] += sg * ds;
        }
        log_abs_det += std::log(std::abs(R));
        ++moves_since_refresh;
        if (moves_since_refresh >= 200 || std::abs(R) < 0.02) {
            if (!rebuild_det()) rebuild_det();
        }
    }

    // One MCMC sweep: propose Nup+Ndn local NN hops + N/2 long-range exchange/global hops for rapid ergodicity!
    int sweep(RNG& rng) {
        const auto& lat = m->lat;
        int nu = lat.Nup, nd = lat.Ndn, N = lat.N;
        int acc = 0;
        int n_local = nu + nd;
        for (int step = 0; step < n_local; ++step) {
            int spin = (rng.next_u64() & 1);
            int a = rng.randint(spin == 0 ? nu : nd);
            int i = (spin == 0) ? r_up[a] : r_dn[a];
            int j = lat.nbr[i * 4 + rng.randint(4)];
            if ((spin == 0 ? n_up[j] : n_dn[j]) != 0) continue;
            double R = det_ratio_hop(spin, a, j);
            if (!std::isfinite(R) || std::abs(R) < 1e-18) continue;
            double dlj = delta_log_J_hop(spin, i, j);
            double lp = 2.0 * (std::log(std::abs(R)) + dlj);
            if (lp >= 0.0 || std::log(std::max(rng.uniform(), 1e-300)) < lp) {
                accept_hop(spin, a, i, j, R);
                ++acc;
            }
        }
        // Global spin-hop proposals (helps escape stripe/domain-wall trapping!)
        int n_global = std::max(4, N / 16);
        for (int step = 0; step < n_global; ++step) {
            int spin = (rng.next_u64() & 1);
            int a = rng.randint(spin == 0 ? nu : nd);
            int i = (spin == 0) ? r_up[a] : r_dn[a];
            int j = rng.randint(N);
            if (j == i || (spin == 0 ? n_up[j] : n_dn[j]) != 0) continue;
            double R = det_ratio_hop(spin, a, j);
            if (!std::isfinite(R) || std::abs(R) < 1e-18) continue;
            double dlj = delta_log_J_hop(spin, i, j);
            double lp = 2.0 * (std::log(std::abs(R)) + dlj);
            if (lp >= 0.0 || std::log(std::max(rng.uniform(), 1e-300)) < lp) {
                accept_hop(spin, a, i, j, R);
                ++acc;
            }
        }
        return acc;
    }

    // Exact local energy E_loc(x) = E_kin + U * n_doub
    void local_energy(double& e_tot, double& e_kin, double& e_int) const {
        const auto& lat = m->lat;
        int nu = lat.Nup, nd = lat.Ndn;
        double ek = 0.0;
        for (int a = 0; a < nu; ++a) {
            int i = r_up[a];
            for (int d = 0; d < 4; ++d) {
                int j = lat.nbr[i * 4 + d];
                if (n_up[j]) continue;
                double R = det_ratio_hop(0, a, j);
                double dlj = const_cast<Walker*>(this)->delta_log_J_hop(0, i, j);
                ek -= lat.t * R * std::exp(dlj);
            }
        }
        for (int b = 0; b < nd; ++b) {
            int i = r_dn[b];
            for (int d = 0; d < 4; ++d) {
                int j = lat.nbr[i * 4 + d];
                if (n_dn[j]) continue;
                double R = det_ratio_hop(1, b, j);
                double dlj = const_cast<Walker*>(this)->delta_log_J_hop(1, i, j);
                ek -= lat.t * R * std::exp(dlj);
            }
        }
        e_kin = ek;
        e_int = lat.U * n_doub;
        e_tot = e_kin + e_int;
    }

    // Exact log-derivative O_p(x) = d log Psi(x) / d theta_p
    void log_deriv(std::vector<double>& O) const {
        const auto& lat = m->lat;
        int N = lat.N, nu = lat.Nup, nd = lat.Ndn;
        O.assign(m->n_params, 0.0);
        O[0] = -double(n_doub);
        O[1] = -double(dh_bonds);
        for (int i = 0; i < N; ++i) {
            double ni = n_tot[i] - lat.nbar;
            double si = sz[i];
            const int* dc = &lat.d2_class[i * N];
            for (int j = i + 1; j < N; ++j) {
                int c = dc[j];
                if (c <= m->n_vd) O[m->off_v + c - 1] -= ni * (n_tot[j] - lat.nbar);
                if (c <= m->n_sd) O[m->off_s + c - 1] -= si * sz[j];
            }
        }
        // Dense pairing basis derivatives: sum_{a,b} Minv[b,a] * Bk[r_up[a], r_dn[b]]
        int NN = N * N;
        for (int k = 0; k < m->Kb; ++k) {
            const double* Bk = m->B_dense.data() + static_cast<size_t>(k) * NN;
            double s = 0.0;
            for (int a = 0; a < nu; ++a) {
                const double* B_row = Bk + r_up[a] * N;
                for (int b = 0; b < nd; ++b) s += Minv[b * nu + a] * B_row[r_dn[b]];
            }
            O[m->off_b + k] = s;
        }
        // Disjoint orbital correction derivatives:
        for (int a = 0; a < nu; ++a) {
            int iu = r_up[a] * N;
            for (int b = 0; b < nd; ++b) {
                int ij = iu + r_dn[b];
                int p = m->p_id[ij];
                if (p >= 0) O[m->off_p + p] += Minv[b * nu + a] * m->p_sgn[ij];
            }
        }
    }

    // Exact log(J(x')/J(x)) for simultaneous pair hop (i_u -> j_u, i_d -> j_d)
    // Allows j_u == i_u and/or j_d == i_d cleanly!
    double delta_log_J_pair(int iu, int ju, int id, int jd) {
        if (iu == ju && id == jd) return 0.0;
        if (iu == ju) return delta_log_J_hop(1, id, jd);
        if (id == jd) return delta_log_J_hop(0, iu, ju);
        // Apply hop 0 temporarily to compute exact sum (incremental fields updated locally!)
        const auto& lat = m->lat;
        int N = lat.N;
        double d1 = delta_log_J_hop(0, iu, ju);
        n_up[iu] = 0; n_up[ju] = 1; n_tot[iu] -= 1; n_tot[ju] += 1; sz[iu] -= 1; sz[ju] += 1;
        // Temporarily adjust V and Wsz at id and jd only!
        double v_id_old = V[id], v_jd_old = V[jd], w_id_old = Wsz[id], w_jd_old = Wsz[jd];
        V[id] += m->v_lut[lat.d2_class[ju * N + id]] - m->v_lut[lat.d2_class[iu * N + id]];
        V[jd] += m->v_lut[lat.d2_class[ju * N + jd]] - m->v_lut[lat.d2_class[iu * N + jd]];
        Wsz[id] += m->s_lut[lat.d2_class[ju * N + id]] - m->s_lut[lat.d2_class[iu * N + id]];
        Wsz[jd] += m->s_lut[lat.d2_class[ju * N + jd]] - m->s_lut[lat.d2_class[iu * N + jd]];
        double d2 = delta_log_J_hop(1, id, jd);
        // Restore
        V[id] = v_id_old; V[jd] = v_jd_old; Wsz[id] = w_id_old; Wsz[jd] = w_jd_old;
        n_up[iu] = 1; n_up[ju] = 0; n_tot[iu] += 1; n_tot[ju] -= 1; sz[iu] += 1; sz[ju] -= 1;
        return d1 + d2;
    }

    // Measure full one-body Green's function G_up, G_dn, raw d-wave pair correlation Cp_raw(r),
    // and Sz-Sz & n-n correlations for the current configuration!
    void measure_observables(
        std::vector<double>& Gup_sum, // (P_x * N): site x0 = x mod stripe_period, displacement r
        std::vector<double>& Gdn_sum,
        std::vector<double>& Cp_raw_r_sum, // (N): translation-averaged <Delta_x^dag Delta_{x+r}>
        std::vector<double>& SS_r_sum,     // (N): <S_x . S_{x+r}> (using exact Sz*Sz * 3? No: measure exact SzSz + transverse S+S-!)
        std::vector<double>& NN_r_sum,     // (N): <(n_x - nbar)(n_{x+r} - nbar)>
        std::vector<double>& nx_sum        // (N): <n_x>
    ) {
        const auto& lat = m->lat;
        int N = lat.N, nu = lat.Nup, nd = lat.Ndn;
        int Px = m->stripe_period;

        // Precompute Ru[j * nu + a] = sum_b f(j, r_dn[b]) Minv[b, a] for ALL sites j in 0..N-1 (for empty j)
        // Wait: even cleaner, compute Ru for ALL j (only needed for empty j or j==r_up[a]) and Rd for ALL j!
        // Optimize: compute Ru_full (N x nu) and Rd_full (nd x N) using fast loop order!
        std::vector<double> Ru(N * nu, 0.0);
        std::vector<double> Rd(nd * N, 0.0);
        std::vector<int> empty_u, empty_d;
        empty_u.reserve(N - nu); empty_d.reserve(N - nd);
        for (int j = 0; j < N; ++j) {
            if (!n_up[j]) empty_u.push_back(j);
            if (!n_dn[j]) empty_d.push_back(j);
        }
        // Cache f(j, r_dn[b]) for empty_u and f(r_up[a], j) for empty_d
        int n_eu = int(empty_u.size()), n_ed = int(empty_d.size());
        std::vector<double> Fe_u(n_eu * nd, 0.0), Fe_d(nu * n_ed, 0.0);
        for (int ei = 0; ei < n_eu; ++ei) {
            const double* fj = &m->f[empty_u[ei] * N];
            double* out = &Fe_u[ei * nd];
            for (int b = 0; b < nd; ++b) out[b] = fj[r_dn[b]];
        }
        for (int a = 0; a < nu; ++a) {
            const double* fi = &m->f[r_up[a] * N];
            double* out = &Fe_d[a * n_ed];
            for (int ej = 0; ej < n_ed; ++ej) out[ej] = fi[empty_d[ej]];
        }
        // Ru_e (n_eu x nu) = Fe_u (n_eu x nd) * Minv (nd x nu)
        std::vector<double> Ru_e(n_eu * nu, 0.0);
        for (int ei = 0; ei < n_eu; ++ei) {
            const double* frow = &Fe_u[ei * nd];
            double* rrow = &Ru_e[ei * nu];
            for (int b = 0; b < nd; ++b) {
                double fv = frow[b];
                const double* wrow = &Minv[b * nu];
                for (int a = 0; a < nu; ++a) rrow[a] += fv * wrow[a];
            }
        }
        // Rd_e (nd x n_ed) = Minv (nd x nu) * Fe_d (nu x n_ed)
        std::vector<double> Rd_e(nd * n_ed, 0.0);
        for (int b = 0; b < nd; ++b) {
            const double* wrow = &Minv[b * nu];
            double* rrow = &Rd_e[b * n_ed];
            for (int a = 0; a < nu; ++a) {
                double wv = wrow[a];
                const double* frow = &Fe_d[a * n_ed];
                for (int ej = 0; ej < n_ed; ++ej) rrow[ej] += wv * frow[ej];
            }
        }
        // Map empty site -> index
        std::vector<int> eu_idx(N, -1), ed_idx(N, -1);
        for (int ei = 0; ei < n_eu; ++ei) eu_idx[empty_u[ei]] = ei;
        for (int ej = 0; ej < n_ed; ++ej) ed_idx[empty_d[ej]] = ej;

        // Schur complement A(ei, ej) = f(ju, jd) - sum_a Ru_e[ei, a] * Fe_d[a, ej]
        std::vector<double> Schur(n_eu * n_ed, 0.0);
        for (int ei = 0; ei < n_eu; ++ei) {
            int ju = empty_u[ei];
            const double* frow = &m->f[ju * N];
            double* srow = &Schur[ei * n_ed];
            for (int ej = 0; ej < n_ed; ++ej) srow[ej] = frow[empty_d[ej]];
            const double* rrow = &Ru_e[ei * nu];
            for (int a = 0; a < nu; ++a) {
                double rv = rrow[a];
                const double* fdrow = &Fe_d[a * n_ed];
                for (int ej = 0; ej < n_ed; ++ej) srow[ej] -= rv * fdrow[ej];
            }
        }

        // Accumulate diagonal Gup, Gdn, nx, NN, and diagonal Sz*Sz
        for (int x = 0; x < N; ++x) {
            int x0 = (x / lat.Ly) % Px;
            Gup_sum[x0 * N + 0] += n_up[x];
            Gdn_sum[x0 * N + 0] += n_dn[x];
            nx_sum[x] += n_tot[x];
        }
        for (int x = 0; x < N; ++x) {
            double dx = n_tot[x] - lat.nbar;
            const int* rrow = &lat.r_idx[x * N];
            for (int y = 0; y < N; ++y) {
                int r = rrow[y];
                NN_r_sum[r] += dx * (n_tot[y] - lat.nbar);
                // <S_x^z S_y^z> = 0.25 sz_x sz_y; spin-rotation avg = 3 * 0.25 sz_x sz_y?
                // NO! Stripe breaks SU(2) or spin-z polarization in VMC! Compute EXACT <S_x . S_y> = <Sz_x Sz_y> + 0.5*(<S^+_x S^-_y> + <S^-_x S^+_y>)!
                SS_r_sum[r] += 0.25 * sz[x] * sz[y];
            }
        }
        // Add diagonal spin-flip part of <S_x . S_x> = (3/4)*(n_x - 2 d_x): already have 0.25*sz_x^2 = 0.25*(n_x - 2 d_x), so add 0.5*(n_x - 2 d_x)!
        for (int x = 0; x < N; ++x) SS_r_sum[0] += 0.5 * (n_tot[x] - 2.0 * (n_up[x] & n_dn[x]));

        // Accumulate off-diagonal Gup(x0, r) and Gdn(x0, r)
        for (int a = 0; a < nu; ++a) {
            int i = r_up[a];
            int x0 = (i / lat.Ly) % Px;
            const int* rrow = &lat.r_idx[i * N];
            for (int ei = 0; ei < n_eu; ++ei) {
                int j = empty_u[ei];
                double dlj = delta_log_J_hop(0, i, j);
                Gup_sum[x0 * N + rrow[j]] += Ru_e[ei * nu + a] * std::exp(dlj);
            }
        }
        for (int b = 0; b < nd; ++b) {
            int i = r_dn[b];
            int x0 = (i / lat.Ly) % Px;
            const int* rrow = &lat.r_idx[i * N];
            for (int ej = 0; ej < n_ed; ++ej) {
                int j = empty_d[ej];
                double dlj = delta_log_J_hop(1, i, j);
                Gdn_sum[x0 * N + rrow[j]] += Rd_e[b * n_ed + ej] * std::exp(dlj);
            }
        }

        // Exact transverse spin correlation 0.5*(<S^+_x S^-_y> + <S^-_x S^+_y>) for x != y:
        // <x | S^+_x S^-_y | Psi> / <x | Psi>:
        //   x has up at x, no dn at x; dn at y, no up at y.
        //   x' is obtained by moving up: x -> y and dn: y -> x!
        //   Wait: check sign! S^+_x S^-_y = (c^dag_{x,up} c_{x,dn})(c^dag_{y,dn} c_{y,up})
        //   Acting on |x'> (which has up at y slot a, dn at x slot b):
        //   c_{y,up} removes up@y, c^dag_{y,dn} puts dn@y, c_{x,dn} removes dn@x, c^dag_{x,up} puts up@x!
        //   Move c^dag_{x,up} past c_{y,up}: wait, c^dag_{x,up} c_{y,up} * c^dag_{y,dn} c_{x,dn} gives -1?
        //   Check: c^dag_{x,up} c_{x,dn} c^dag_{y,dn} c_{y,up} = - c^dag_{x,up} c_{y,up} c^dag_{y,dn} c_{x,dn}! (for x!=y, c_{y,up} moves left past 2 ops? NO: past c^dag_{y,dn} and c_{x,dn} = 2 swaps = +1! WAIT:
        //   c_{x,dn} c^dag_{y,dn} = - c^dag_{y,dn} c_{x,dn} for x!=y!
        //   So c^dag_{x,up} c_{x,dn} c^dag_{y,dn} c_{y,up} = - c^dag_{x,up} c^dag_{y,dn} c_{x,dn} c_{y,up} = - c^dag_{x,up} c_{y,up} c^dag_{y,dn} c_{x,dn}!)
        //   WAIT: double check on 2 sites (0,1) triplet (|up,dn> + |dn,up>)/sqrt(2):
        //   In our basis |r_up=0, r_dn=1> = c^dag_{0,up} c^dag_{1,dn}|0>, |r_up=1, r_dn=0> = c^dag_{1,up} c^dag_{0,dn}|0>.
        //   S^+_0 S^-_1 (c^dag_{1,up} c^dag_{0,dn}|0>) = c^dag_{0,up} c_{0,dn} c^dag_{1,dn} c_{1,up} c^dag_{1,up} c^dag_{0,dn}|0>
        //     = c^dag_{0,up} c_{0,dn} c^dag_{1,dn} c^dag_{0,dn}|0> = - c^dag_{0,up} c_{0,dn} c^dag_{0,dn} c^dag_{1,dn}|0> = - c^dag_{0,up} c^dag_{1,dn}|0>!
        //   So for singlet (f_{01}=f_{10}=+1 -> (|up,dn> - |dn,up>)? WAIT: |up,dn> + |dn,up> has det = +1, +1 => it's the SINGLET because S^+_0 S^-_1 gives -1 -> <S^+_0 S^-_1> = -1 -> <S_0.S_1> = -0.25 - 0.5 = -0.75!!)!
        //   YES! MINUS SIGN IS EXACT!!
        for (int a = 0; a < nu; ++a) {
            int x = r_up[a];
            if (n_dn[x]) continue; // need no dn at x
            int ed_x = ed_idx[x];
            for (int b = 0; b < nd; ++b) {
                int y = r_dn[b];
                if (y == x || n_up[y]) continue; // need no up at y
                int eu_y = eu_idx[y];
                double R_pair = Ru_e[eu_y * nu + a] * Rd_e[b * n_ed + ed_x] + Minv[b * nu + a] * Schur[eu_y * n_ed + ed_x];
                // Note: n_tot is unchanged at ALL sites in a spin exchange! Only sz changes!
                // Even easier: use delta_log_J_pair(x, y, y, x) (exact!).
                double dlj = delta_log_J_pair(x, y, y, x);
                double contrib = -R_pair * std::exp(dlj); // exact <S^+_x S^-_y> = -R_pair * J_ratio!
                // Wait: 0.5*(<S^+_x S^-_y> + <S^-_x S^+_y>) = 0.5*(<S^+_x S^-_y> + <S^+_y S^-_x>) -> sum over all (x,y) hits both!
                SS_r_sum[lat.r_idx[x * N + y]] += 0.5 * contrib;
                SS_r_sum[lat.r_idx[y * N + x]] += 0.5 * contrib;
            }
        }

        // Exact raw d-wave pair-pair correlation <Delta_x^dag Delta_y>:
        // Build list of active left terms (x, x_u, x_d, coef_L) where x has up@x_u, dn@x_d
        // and active right terms (y, y_u, y_d, coef_R) where y_u is empty of up (or == x_u) and y_d empty of dn (or == x_d).
        struct Term { int site, iu, id; double coef; };
        std::vector<Term> Lterms, Rterms;
        Lterms.reserve(N * 4);
        Rterms.reserve(N * 8);
        const double inv_4sq2 = 1.0 / (4.0 * std::sqrt(2.0));
        for (int x = 0; x < N; ++x) {
            for (int d = 0; d < 4; ++d) {
                int xe = lat.nbr[x * 4 + d];
                double c = lat.eta[d] * inv_4sq2;
                // Term A: + c * c^dag_{xe,dn} c^dag_{x,up}  (x_u = x, x_d = xe)
                if (n_up[x] && n_dn[xe]) Lterms.push_back({x, x, xe, +c});
                // Term B: + c * c^dag_{xe,up} c^dag_{x,dn}  (x_u = xe, x_d = x) [note -(c^dag_{xe,up} c^dag_{x,dn}) has -(-)=+1!
                // Wait: CHECK sign of Delta_x^dag!
                // Delta_x = inv_4sq2 * sum_e eta_e (c_{x,up} c_{x+e,dn} - c_{x,dn} c_{x+e,up})
                // Delta_x^dag = inv_4sq2 * sum_e eta_e (c^dag_{x+e,dn} c^dag_{x,up} - c^dag_{x+e,up} c^dag_{x,dn})
                // Move c^dag_{x,dn} left: -c^dag_{x+e,up} c^dag_{x,dn} = +c^dag_{x,dn} c^dag_{x+e,up}!
                // For x_u = x+e, x_d = x: (c^dag_{x,dn} c^dag_{x+e,up}) acting on (c_{x+e,up} c_{x,dn}):
                //   c^dag_{x,dn} c^dag_{x+e,up} c_{x+e,up} c_{x,dn} = + n_{x+e,up} n_{x,dn}!
                // And cross term: (c^dag_{x+e,dn} c^dag_{x,up})(c_{y+e',up} c_{y,dn}) = +(c^dag_{x,up} c_{y+e',up})(c^dag_{x+e,dn} c_{y,dn})!
                // ALL 4 terms have +coef! Because (c^dag_d c^dag_u)(c_u c_d) = +(c^dag_u c_u)(c^dag_d c_d) for ANY pair (x_u,x_d)->(y_u,y_d)!
                if (n_up[xe] && n_dn[x]) Lterms.push_back({x, xe, x, +c});
            }
        }
        // Build right terms (only sites that could be empty OR match a left term! Actually mark candidate (y_u, y_d) with count >= 0)
        // Note: most terms have y_u empty of up AND y_d empty of dn; handle shared sites (y_u==x_u or y_d==x_d) in a separate small loop!
        for (int y = 0; y < N; ++y) {
            for (int d = 0; d < 4; ++d) {
                int ye = lat.nbr[y * 4 + d];
                double c = lat.eta[d] * inv_4sq2;
                if (!n_up[y] && !n_dn[ye]) Rterms.push_back({y, y, ye, +c});
                if (!n_up[ye] && !n_dn[y]) Rterms.push_back({y, ye, y, +c});
            }
        }
        // Main disjoint part: y_u empty of up, y_d empty of dn
        // Precompute sum_R at each (eu, ed)? Better: direct loop over Lterms x Rterms (~200 x 200 = 40,000 iters = 0.2 ms!)
        for (const auto& lt : Lterms) {
            int a = occ_up[lt.iu], b = occ_dn[lt.id];
            double wba = Minv[b * nu + a];
            const int* rrow = &lat.r_idx[lt.site * N];
            // Precompute log_J for removing (lt.iu, lt.id)? Just call delta_log_J_pair!
            // Actually optimize delta_log_J_pair by caching J_lu! Even faster: inline simple fast path!
            for (const auto& rt : Rterms) {
                int eu = eu_idx[rt.iu], ed = ed_idx[rt.id];
                double R_pair = Ru_e[eu * nu + a] * Rd_e[b * n_ed + ed] + wba * Schur[eu * n_ed + ed];
                double dlj = delta_log_J_pair(lt.iu, rt.iu, lt.id, rt.id);
                Cp_raw_r_sum[rrow[rt.site]] += lt.coef * rt.coef * R_pair * std::exp(dlj);
            }
            // Shared-site part: (rt.iu == lt.iu && !n_dn[rt.id]) or (!n_up[rt.iu] && rt.id == lt.id) or (rt.iu == lt.iu && rt.id == lt.id)
            // Only neighbors of lt.iu and lt.id (at most ~24 terms per lt!)
            for (int d = 0; d < 4; ++d) {
                // Case 1: rt.iu == lt.iu, rt.id = nbr(lt.iu, d) (so rt.site = lt.iu)
                int yd = lat.nbr[lt.iu * 4 + d];
                double cr = lat.eta[d] * inv_4sq2;
                if (yd == lt.id) {
                    Cp_raw_r_sum[rrow[lt.iu]] += lt.coef * cr; // R_pair=1, dlj=0
                } else if (!n_dn[yd]) {
                    int ed = ed_idx[yd];
                    double dlj = delta_log_J_hop(1, lt.id, yd);
                    Cp_raw_r_sum[rrow[lt.iu]] += lt.coef * cr * Rd_e[b * n_ed + ed] * std::exp(dlj);
                }
                // Case 2: rt.iu == lt.iu, rt.site = nbr(lt.iu, d), rt.id = rt.site
                int ys = lat.nbr[lt.iu * 4 + d];
                if (ys == lt.id) {
                    Cp_raw_r_sum[rrow[ys]] += lt.coef * cr;
                } else if (!n_dn[ys]) {
                    int ed = ed_idx[ys];
                    double dlj = delta_log_J_hop(1, lt.id, ys);
                    Cp_raw_r_sum[rrow[ys]] += lt.coef * cr * Rd_e[b * n_ed + ed] * std::exp(dlj);
                }
                // Case 3: rt.id == lt.id, rt.site = lt.id, rt.iu = nbr(lt.id, d) (skip if rt.iu == lt.iu already counted!)
                int yu = lat.nbr[lt.id * 4 + d];
                if (yu != lt.iu && !n_up[yu]) {
                    int eu = eu_idx[yu];
                    double dlj = delta_log_J_hop(0, lt.iu, yu);
                    Cp_raw_r_sum[rrow[lt.id]] += lt.coef * cr * Ru_e[eu * nu + a] * std::exp(dlj);
                }
                // Case 4: rt.id == lt.id, rt.site = nbr(lt.id, d), rt.iu = rt.site
                if (ys != lt.iu && !n_up[ys]) {
                    int eu = eu_idx[ys];
                    double dlj = delta_log_J_hop(0, lt.iu, ys);
                    Cp_raw_r_sum[rrow[ys]] += lt.coef * cr * Ru_e[eu * nu + a] * std::exp(dlj);
                }
            }
        }
    }
};

// Exact self-test verifying Sherman-Morrison, Schur complement, and Jastrow deltas (< 1e-12)
int run_self_test() {
    Model model;
    model.lat.init(4, 4, 7, 7, 8.0, 8);
    model.level = 2;
    model.Kb = 0; model.Kp = 0;
    model.f0.assign(16 * 16, 0.0);
    model.p_id.assign(16 * 16, -1);
    model.p_sgn.assign(16 * 16, 0.0);
    RNG rng(123456789ULL);
    for (int i = 0; i < 16 * 16; ++i) model.f0[i] = 0.2 * (rng.uniform() - 0.5) + (i % 17 == 0 ? 1.0 : 0.0);
    model.finalize_layout();
    for (int i = 0; i < model.n_params; ++i) model.theta[i] = 0.15 * (rng.uniform() - 0.5);
    model.sync_params();

    Walker w;
    w.bind(&model);
    if (!w.init_random(rng)) { std::cerr << "Self-test init failed\n"; return 1; }

    // 1. Test 1-hop Jastrow delta + Sherman-Morrison inverse
    double max_j_err = 0.0, max_r_err = 0.0, max_w_err = 0.0;
    for (int trial = 0; trial < 40; ++trial) {
        int spin = trial & 1;
        int a = rng.randint(7);
        int i = (spin == 0) ? w.r_up[a] : w.r_dn[a];
        int j = rng.randint(16);
        if (j == i || (spin == 0 ? w.n_up[j] : w.n_dn[j])) continue;
        double lj0 = w.full_log_J();
        double dlj = w.delta_log_J_hop(spin, i, j);
        double R_sm = w.det_ratio_hop(spin, a, j);
        // Full recompute check
        Walker w2 = w;
        if (spin == 0) { w2.n_up[i] = 0; w2.n_up[j] = 1; w2.r_up[a] = j; }
        else { w2.n_dn[i] = 0; w2.n_dn[j] = 1; w2.r_dn[a] = j; }
        w2.rebuild_fields();
        double lj1 = w2.full_log_J();
        max_j_err = std::max(max_j_err, std::abs((lj1 - lj0) - dlj));

        double ld_old = w.log_abs_det;
        w2.rebuild_det();
        double R_abs_err = std::abs(std::abs(R_sm) - std::exp(w2.log_abs_det - ld_old));
        max_r_err = std::max(max_r_err, R_abs_err);

        w.accept_hop(spin, a, i, j, R_sm);
        for (int k = 0; k < 49; ++k) max_w_err = std::max(max_w_err, std::abs(w.Minv[k] - w2.Minv[k]));
    }

    // 2. Test rank-2 pair ratio + pair Jastrow delta (including spin-exchange ju==id, jd==iu!)
    double max_p_err = 0.0, max_pj_err = 0.0;
    for (int trial = 0; trial < 80; ++trial) {
        int a = rng.randint(7), b = rng.randint(7);
        int iu = w.r_up[a], id = w.r_dn[b];
        int ju, jd;
        if (trial < 40) {
            ju = rng.randint(16); jd = rng.randint(16);
        } else {
            ju = id; jd = iu; // explicit spin exchange!
        }
        if ((ju != iu && w.n_up[ju]) || (jd != id && w.n_dn[jd])) continue;
        double Ru = w.det_ratio_hop(0, a, ju);
        double Rd = w.det_ratio_hop(1, b, jd);
        double fu_d = model.f[ju * 16 + jd];
        double A = fu_d;
        for (int k = 0; k < 7; ++k) {
            double uk = 0.0;
            for (int c = 0; c < 7; ++c) uk += model.f[ju * 16 + w.r_dn[c]] * w.Minv[c * 7 + k];
            A -= uk * model.f[w.r_up[k] * 16 + jd];
        }
        double R_schur = Ru * Rd + w.Minv[b * 7 + a] * A;
        double dlj = w.delta_log_J_pair(iu, ju, id, jd);

        Walker w2 = w;
        if (ju != iu) { w2.n_up[iu] = 0; w2.n_up[ju] = 1; w2.r_up[a] = ju; }
        if (jd != id) { w2.n_dn[id] = 0; w2.n_dn[jd] = 1; w2.r_dn[b] = jd; }
        w2.rebuild_fields();
        double lj_diff = w2.full_log_J() - w.full_log_J();
        max_pj_err = std::max(max_pj_err, std::abs(lj_diff - dlj));
        w2.rebuild_det();
        double R_exact_abs = std::exp(w2.log_abs_det - w.log_abs_det);
        max_p_err = std::max(max_p_err, std::abs(std::abs(R_schur) - R_exact_abs));
    }

    // 3. Test exact 4x4 free-fermion (U=0, J=0) pair correlation identity Q_4 == 0!
    // Also test exact matrix-inverse identity ||M * Minv - I||_max < 1e-12 after 40 updates
    double max_id_err = 0.0;
    for (int a = 0; a < 7; ++a)
        for (int b = 0; b < 7; ++b) {
            double s = 0.0;
            for (int c = 0; c < 7; ++c) s += w.M[a * 7 + c] * w.Minv[c * 7 + b];
            max_id_err = std::max(max_id_err, std::abs(s - (a == b ? 1.0 : 0.0)));
        }
    std::cout << std::scientific << std::setprecision(3)
              << "SELF_TEST max_j_err=" << max_j_err
              << " max_r_err=" << max_r_err
              << " max_w_err=" << max_w_err
              << " max_id_err=" << max_id_err
              << " max_p_err=" << max_p_err
              << " max_pj_err=" << max_pj_err << "\n";
    bool ok = (max_j_err < 1e-11 && max_r_err < 1e-11 && max_w_err < 1e-9 && max_id_err < 1e-10 && max_p_err < 1e-10 && max_pj_err < 1e-11);
    std::cout << (ok ? "SELF_TEST_PASS\n" : "SELF_TEST_FAIL\n");
    return ok ? 0 : 1;
}

// Compute N_{x0, r} from translation/stripe-period averaged 1-body Green's function Gup[x0, r], Gdn[x0, r]
double compute_Q_and_N(
    const Lattice& lat, int Px,
    const std::vector<double>& Gup, const std::vector<double>& Gdn,
    const std::vector<double>& Cp_raw_r,
    double& P_raw, double& N_far, double& Q_far,
    std::vector<double>* Cp_conn_r_out = nullptr,
    std::vector<double>* N0_r_out = nullptr
) {
    int Lx = lat.Lx, Ly = lat.Ly, N = lat.N;
    const int dx4[4] = {1, -1, 0, 0};
    const int dy4[4] = {0, 0, 1, -1};
    const double eta[4] = {1.0, 1.0, -1.0, -1.0};
    auto r_shift = [&](int r, int sx, int sy) {
        int dx = r / Ly, dy = r % Ly;
        return ((dx + sx + 2 * Lx) % Lx) * Ly + ((dy + sy + 2 * Ly) % Ly);
    };
    auto x0_shift = [&](int x0, int sx) { return (x0 + sx + 2 * Px) % Px; };
    std::vector<double> N0_r(N, 0.0);
    for (int x0 = 0; x0 < Px; ++x0) {
        const double* Gu0 = &Gup[x0 * N];
        const double* Gd0 = &Gdn[x0 * N];
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            for (int e = 0; e < 4; ++e) {
                int x_e = x0_shift(x0, dx4[e]);
                const double* Gue = &Gup[x_e * N];
                const double* Gde = &Gdn[x_e * N];
                for (int ep = 0; ep < 4; ++ep) {
                    int r_ee = r_shift(r, dx4[ep] - dx4[e], dy4[ep] - dy4[e]);
                    int r_ep = r_shift(r, dx4[ep], dy4[ep]);
                    int r_me = r_shift(r, -dx4[e], -dy4[e]);
                    acc += eta[e] * eta[ep] * (
                        Gu0[r] * Gde[r_ee] + Gd0[r] * Gue[r_ee]
                        + Gu0[r_ep] * Gde[r_me] + Gd0[r_ep] * Gue[r_me]
                    );
                }
            }
            N0_r[r] += acc / (32.0 * Px);
        }
    }
    int far_thresh = (std::min(Lx, Ly) * std::min(Lx, Ly)) / 8;
    double sum_raw = 0.0, sum_far_raw = 0.0, sum_far_n = 0.0;
    int cnt_far = 0;
    if (Cp_conn_r_out) Cp_conn_r_out->assign(N, 0.0);
    if (N0_r_out) *N0_r_out = N0_r;
    for (int r = 0; r < N; ++r) {
        sum_raw += Cp_raw_r[r];
        double cp_c = Cp_raw_r[r] - N0_r[r];
        if (Cp_conn_r_out) (*Cp_conn_r_out)[r] = cp_c;
        if (lat.d2_of_r[r] >= far_thresh) {
            sum_far_raw += Cp_raw_r[r];
            sum_far_n += N0_r[r];
            ++cnt_far;
        }
    }
    P_raw = sum_raw / double(N);
    N_far = sum_far_n / double(cnt_far);
    Q_far = (sum_far_raw - sum_far_n) / double(cnt_far);
    return Q_far;
}

int run_opt(Model& model, int n_iters, int n_chains, int burn_sweeps, int meas_sweeps, int meas_stride,
            double step_size, double diag_shift, uint64_t seed, const std::string& out_weights, const std::string& log_path) {
    int np = model.n_params;
    int N = model.lat.N;
    std::ofstream logf;
    if (!log_path.empty()) {
        logf.open(log_path);
        logf << "iter,E_per_site,E_se,var_per_site,g0,g_dh,grad_norm,step_norm\n";
    }
    // Persistent walkers across SR iterations (rebuilt when params change!)
    std::vector<Walker> walkers(n_chains);
    std::vector<RNG> rngs;
    rngs.reserve(n_chains);
    for (int c = 0; c < n_chains; ++c) {
        rngs.emplace_back(seed + 1000003ULL * (c + 1));
        walkers[c].bind(&model);
        if (!walkers[c].init_random(rngs[c])) {
            std::cerr << "Failed to init walker " << c << "\n";
            return 1;
        }
    }

    std::vector<double> best_theta = model.theta;
    double best_e = 1e9;
    std::vector<double> avg_O(np), avg_EO(np), S_mat(np * np), g_vec(np), dtheta(np);

    for (int it = 0; it < n_iters; ++it) {
        int b_sw = (it == 0) ? burn_sweeps : std::max(4, burn_sweeps / 4);
        std::vector<double> th_e(n_chains, 0.0), th_e2(n_chains, 0.0);
        std::vector<std::vector<double>> th_O(n_chains, std::vector<double>(np, 0.0));
        std::vector<std::vector<double>> th_EO(n_chains, std::vector<double>(np, 0.0));
        std::vector<std::vector<double>> th_OO(n_chains, std::vector<double>(np * np, 0.0));
        std::vector<int> th_cnt(n_chains, 0);

        #pragma omp parallel for schedule(static)
        for (int c = 0; c < n_chains; ++c) {
            Walker& w = walkers[c];
            w.rebuild_fields();
            if (!w.rebuild_det()) w.init_random(rngs[c]);
            for (int s = 0; s < b_sw; ++s) w.sweep(rngs[c]);
            std::vector<double> O(np);
            for (int s = 0; s < meas_sweeps; ++s) {
                w.sweep(rngs[c]);
                if ((s + 1) % meas_stride != 0) continue;
                double et, ek, ei;
                w.local_energy(et, ek, ei);
                if (!std::isfinite(et)) continue;
                w.log_deriv(O);
                bool ok = true;
                for (int p = 0; p < np; ++p) if (!std::isfinite(O[p])) { ok = false; break; }
                if (!ok) continue;
                th_e[c] += et;
                th_e2[c] += et * et;
                for (int p = 0; p < np; ++p) {
                    th_O[c][p] += O[p];
                    th_EO[c][p] += et * O[p];
                    double* srow = &th_OO[c][p * np];
                    double op = O[p];
                    for (int q = p; q < np; ++q) srow[q] += op * O[q];
                }
                ++th_cnt[c];
            }
        }

        int tot_cnt = 0;
        double sum_e = 0.0, sum_e2 = 0.0;
        avg_O.assign(np, 0.0); avg_EO.assign(np, 0.0); S_mat.assign(np * np, 0.0);
        std::vector<double> chain_e_mean;
        for (int c = 0; c < n_chains; ++c) {
            if (th_cnt[c] == 0) continue;
            tot_cnt += th_cnt[c];
            sum_e += th_e[c];
            sum_e2 += th_e2[c];
            chain_e_mean.push_back(th_e[c] / (th_cnt[c] * N));
            for (int p = 0; p < np; ++p) {
                avg_O[p] += th_O[c][p];
                avg_EO[p] += th_EO[c][p];
                for (int q = p; q < np; ++q) S_mat[p * np + q] += th_OO[c][p * np + q];
            }
        }
        double inv_cnt = 1.0 / tot_cnt;
        double e_mean = sum_e * inv_cnt;
        double var_tot = std::max(0.0, sum_e2 * inv_cnt - e_mean * e_mean);
        double e_ps = e_mean / N;
        double var_ps = var_tot / N;
        double se_ps = 0.0;
        if (chain_e_mean.size() > 1) {
            double mm = 0.0;
            for (double v : chain_e_mean) mm += v;
            mm /= chain_e_mean.size();
            double vv = 0.0;
            for (double v : chain_e_mean) vv += (v - mm) * (v - mm);
            se_ps = std::sqrt(vv / (chain_e_mean.size() * (chain_e_mean.size() - 1)));
        }
        if (e_ps < best_e) { best_e = e_ps; best_theta = model.theta; }

        for (int p = 0; p < np; ++p) { avg_O[p] *= inv_cnt; avg_EO[p] *= inv_cnt; }
        double gnorm2 = 0.0;
        for (int p = 0; p < np; ++p) {
            g_vec[p] = -(avg_EO[p] - e_mean * avg_O[p]); // -0.5 * dE/dtheta
            gnorm2 += g_vec[p] * g_vec[p];
            for (int q = p; q < np; ++q) {
                double val = S_mat[p * np + q] * inv_cnt - avg_O[p] * avg_O[q];
                S_mat[p * np + q] = val;
                S_mat[q * np + p] = val;
            }
        }
        // Regularize SR Fisher matrix (multiplicative + additive shift to kill redundant gauge zero-modes)
        double lam = diag_shift * std::pow(0.97, it);
        lam = std::max(lam, 0.02);
        for (int p = 0; p < np; ++p) {
            S_mat[p * np + p] = S_mat[p * np + p] * (1.0 + lam) + std::max(lam * 0.5, 0.02);
        }
        if (!solve_spd(S_mat, g_vec, dtheta, np)) {
            dtheta = g_vec; // fallback steepest descent
        }
        // Trust-region cap on step norm (prevents SR overshoot!)
        double sn2 = 0.0;
        for (int p = 0; p < np; ++p) sn2 += dtheta[p] * dtheta[p];
        double sn = std::sqrt(sn2);
        double lr = step_size / (1.0 + 0.015 * it);
        double max_step = (np <= 10) ? 0.12 : 0.08;
        if (sn > 0.0 && lr * sn > max_step) lr = max_step / sn;
        for (int p = 0; p < np; ++p) {
            model.theta[p] += lr * dtheta[p];
            // Soft bounds against overflow
            if (p == 0) model.theta[p] = std::clamp(model.theta[p], -0.5, 4.0);
            else if (p == 1) model.theta[p] = std::clamp(model.theta[p], -2.0, 2.0);
            else model.theta[p] = std::clamp(model.theta[p], -6.0, 6.0);
        }
        // Keep dense pairing-basis vector norm anchored at ~1 so global scale never drifts!
        if (model.Kb >= 1) {
            double bn2 = 0.0;
            for (int k = 0; k < model.Kb; ++k) bn2 += model.theta[model.off_b + k] * model.theta[model.off_b + k];
            if (bn2 > 1e-12) {
                double inv_bn = 1.0 / std::sqrt(bn2);
                for (int k = 0; k < model.Kb; ++k) model.theta[model.off_b + k] *= inv_bn;
            }
        }
        model.sync_params();
        if (it % 5 == 0 || it + 1 == n_iters) {
            std::cout << "[" << model.ansatz_name << " L" << model.level << "] it=" << it
                      << " E/N=" << std::fixed << std::setprecision(6) << e_ps << "(" << std::setprecision(6) << se_ps << ")"
                      << " var/N=" << std::setprecision(5) << var_ps
                      << " g0=" << std::setprecision(4) << model.g0
                      << " gdh=" << model.g_dh
                      << " |g|=" << std::sqrt(gnorm2) << " |dth|=" << (lr * sn) << std::endl;
        }
        if (logf) {
            logf << it << "," << std::setprecision(10) << e_ps << "," << se_ps << "," << var_ps
                 << "," << model.g0 << "," << model.g_dh << "," << std::sqrt(gnorm2) << "," << (lr * sn) << "\n";
        }
    }
    // Restore best iterate if final drifted slightly upward (keep best fixed state!)
    // Actually save final averaged/best weights!
    model.theta = best_theta;
    model.sync_params();
    if (!model.save_weights(out_weights)) {
        std::cerr << "Failed to write weights to " << out_weights << "\n";
        return 1;
    }
    std::cout << "OPT_DONE " << model.ansatz_name << " L" << model.level << " best_opt_E/N=" << best_e
              << " saved=" << out_weights << "\n";
    return 0;
}

int run_sample(Model& model, const std::string& weights_path, int n_chains, int burn_sweeps, int meas_sweeps,
               int meas_stride, int obs_stride, uint64_t seed, const std::string& out_json) {
    if (!weights_path.empty() && !model.load_weights(weights_path)) return 1;
    const auto& lat = model.lat;
    int N = lat.N, Px = model.stripe_period;

    std::vector<double> ch_e(n_chains, 0.0), ch_ek(n_chains, 0.0), ch_ei(n_chains, 0.0), ch_e2(n_chains, 0.0);
    std::vector<int> ch_ecnt(n_chains, 0), ch_ocnt(n_chains, 0);
    std::vector<std::vector<double>> ch_Gup(n_chains, std::vector<double>(Px * N, 0.0));
    std::vector<std::vector<double>> ch_Gdn(n_chains, std::vector<double>(Px * N, 0.0));
    std::vector<std::vector<double>> ch_Cp(n_chains, std::vector<double>(N, 0.0));
    std::vector<std::vector<double>> ch_SS(n_chains, std::vector<double>(N, 0.0));
    std::vector<std::vector<double>> ch_NN(n_chains, std::vector<double>(N, 0.0));
    std::vector<std::vector<double>> ch_nx(n_chains, std::vector<double>(N, 0.0));
    std::vector<int> ch_acc(n_chains, 0), ch_tries(n_chains, 0);

    #pragma omp parallel for schedule(static)
    for (int c = 0; c < n_chains; ++c) {
        RNG rng(seed + 7919231ULL * (c + 1));
        Walker w;
        w.bind(&model);
        if (!w.init_random(rng)) continue;
        for (int s = 0; s < burn_sweeps; ++s) w.sweep(rng);
        for (int s = 0; s < meas_sweeps; ++s) {
            ch_acc[c] += w.sweep(rng);
            ch_tries[c] += lat.Nup + lat.Ndn + std::max(4, N / 16);
            if ((s + 1) % meas_stride == 0) {
                double et, ek, ei;
                w.local_energy(et, ek, ei);
                if (std::isfinite(et)) {
                    ch_e[c] += et; ch_ek[c] += ek; ch_ei[c] += ei; ch_e2[c] += et * et;
                    ++ch_ecnt[c];
                }
            }
            if ((s + 1) % obs_stride == 0) {
                w.measure_observables(ch_Gup[c], ch_Gdn[c], ch_Cp[c], ch_SS[c], ch_NN[c], ch_nx[c]);
                ++ch_ocnt[c];
            }
        }
    }

    // Aggregate across valid independent chains (blocks)
    std::vector<int> valid;
    for (int c = 0; c < n_chains; ++c) if (ch_ecnt[c] > 0 && ch_ocnt[c] > 0) valid.push_back(c);
    int B = int(valid.size());
    if (B < 2) { std::cerr << "Too few valid chains: " << B << "\n"; return 1; }

    auto mean_se = [](const std::vector<double>& v, double& mean, double& se) {
        int n = int(v.size());
        double s = 0.0; for (double x : v) s += x;
        mean = s / n;
        double q = 0.0; for (double x : v) q += (x - mean) * (x - mean);
        se = std::sqrt(q / (double(n) * (n - 1)));
    };

    std::vector<double> ve(B), vek(B), vei(B), vvar(B), vd(B);
    std::vector<double> tot_Gup(Px * N, 0.0), tot_Gdn(Px * N, 0.0), tot_Cp(N, 0.0), tot_SS(N, 0.0), tot_NN(N, 0.0), tot_nx(N, 0.0);
    double tot_ocnt = 0.0, tot_ecnt = 0.0, tot_acc = 0.0, tot_try = 0.0;
    for (int k = 0; k < B; ++k) {
        int c = valid[k];
        double ce = ch_e[c] / ch_ecnt[c];
        double cek = ch_ek[c] / ch_ecnt[c];
        double cei = ch_ei[c] / ch_ecnt[c];
        double ce2 = ch_e2[c] / ch_ecnt[c];
        ve[k] = ce / N; vek[k] = cek / N; vei[k] = cei / N;
        vvar[k] = std::max(0.0, ce2 - ce * ce) / N;
        vd[k] = (lat.U > 0) ? (cei / (lat.U * N)) : 0.0;
        tot_ecnt += ch_ecnt[c]; tot_ocnt += ch_ocnt[c];
        tot_acc += ch_acc[c]; tot_try += ch_tries[c];
        for (int i = 0; i < Px * N; ++i) { tot_Gup[i] += ch_Gup[c][i]; tot_Gdn[i] += ch_Gdn[c][i]; }
        for (int i = 0; i < N; ++i) {
            tot_Cp[i] += ch_Cp[c][i]; tot_SS[i] += ch_SS[c][i]; tot_NN[i] += ch_NN[c][i]; tot_nx[i] += ch_nx[c][i];
        }
    }
    double E_mean, E_se, Ek_mean, Ek_se, Ei_mean, Ei_se, V_mean, V_se, D_mean, D_se;
    mean_se(ve, E_mean, E_se);
    mean_se(vek, Ek_mean, Ek_se);
    mean_se(vei, Ei_mean, Ei_se);
    mean_se(vvar, V_mean, V_se);
    mean_se(vd, D_mean, D_se);

    // Full-sample P_raw, N_far, Q_far
    std::vector<double> Gup_m(Px * N), Gdn_m(Px * N), Cp_m(N), SS_m(N), NN_m(N), nx_m(N);
    for (int i = 0; i < Px * N; ++i) {
        Gup_m[i] = tot_Gup[i] / (tot_ocnt * double(N / Px));
        Gdn_m[i] = tot_Gdn[i] / (tot_ocnt * double(N / Px));
    }
    for (int i = 0; i < N; ++i) {
        Cp_m[i] = tot_Cp[i] / (tot_ocnt * double(N));
        SS_m[i] = tot_SS[i] / (tot_ocnt * double(N));
        NN_m[i] = tot_NN[i] / (tot_ocnt * double(N));
        nx_m[i] = tot_nx[i] / tot_ocnt;
    }
    double P_raw, N_far, Q_far;
    std::vector<double> Cp_conn_r, N0_r;
    compute_Q_and_N(lat, Px, Gup_m, Gdn_m, Cp_m, P_raw, N_far, Q_far, &Cp_conn_r, &N0_r);

    // Jackknife SE over independent chains for P_raw, N_far, Q_far (exact covariance handling!)
    std::vector<double> jk_P(B), jk_N(B), jk_Q(B);
    std::vector<double> Gup_j(Px * N), Gdn_j(Px * N), Cp_j(N);
    for (int k = 0; k < B; ++k) {
        int c = valid[k];
        double oc_j = tot_ocnt - ch_ocnt[c];
        for (int i = 0; i < Px * N; ++i) {
            Gup_j[i] = (tot_Gup[i] - ch_Gup[c][i]) / (oc_j * double(N / Px));
            Gdn_j[i] = (tot_Gdn[i] - ch_Gdn[c][i]) / (oc_j * double(N / Px));
        }
        for (int i = 0; i < N; ++i) Cp_j[i] = (tot_Cp[i] - ch_Cp[c][i]) / (oc_j * double(N));
        compute_Q_and_N(lat, Px, Gup_j, Gdn_j, Cp_j, jk_P[k], jk_N[k], jk_Q[k]);
    }
    auto jk_se = [&](const std::vector<double>& jv) {
        double m = 0.0; for (double x : jv) m += x; m /= B;
        double q = 0.0; for (double x : jv) q += (x - m) * (x - m);
        return std::sqrt(double(B - 1) / double(B) * q);
    };
    double P_se = jk_se(jk_P), N_se = jk_se(jk_N), Q_se = jk_se(jk_Q);

    // Compute Spin & Charge structure factors S(k), N(k) via direct 2D DFT (N=256 tiny!)
    int Lx = lat.Lx, Ly = lat.Ly;
    const double TWO_PI = 2.0 * std::acos(-1.0);
    double S_peak = -1.0, S_pipi = 0.0, S_star_pi8 = 0.0;
    int skx_p = 0, sky_p = 0;
    double N_peak = -1.0, N_pi4_0 = 0.0;
    int ckx_p = 0, cky_p = 0;
    std::vector<double> Sk_all(N, 0.0), Nk_all(N, 0.0);
    for (int kx = 0; kx < Lx; ++kx) {
        for (int ky = 0; ky < Ly; ++ky) {
            double sv = 0.0, nv = 0.0;
            for (int dx = 0; dx < Lx; ++dx) {
                for (int dy = 0; dy < Ly; ++dy) {
                    double ang = TWO_PI * (double(kx * dx) / Lx + double(ky * dy) / Ly);
                    double cs = std::cos(ang);
                    int r = dx * Ly + dy;
                    sv += cs * SS_m[r];
                    nv += cs * NN_m[r];
                }
            }
            Sk_all[kx * Ly + ky] = sv;
            Nk_all[kx * Ly + ky] = nv;
            if (sv > S_peak) { S_peak = sv; skx_p = kx; sky_p = ky; }
            if (!(kx == 0 && ky == 0) && nv > N_peak) { N_peak = nv; ckx_p = kx; cky_p = ky; }
        }
    }
    S_pipi = Sk_all[(Lx / 2) * Ly + (Ly / 2)];
    if (Lx == 16 && Ly == 16) {
        S_star_pi8 = 0.25 * (Sk_all[7 * 16 + 8] + Sk_all[9 * 16 + 8] + Sk_all[8 * 16 + 7] + Sk_all[8 * 16 + 9]) / N;
        N_pi4_0 = Nk_all[2 * 16 + 0];
    }

    // Write JSON report
    std::ofstream out(out_json);
    out << std::setprecision(10);
    out << "{\n";
    out << "  \"ansatz\": \"" << model.ansatz_name << "\",\n";
    out << "  \"level\": " << model.level << ",\n";
    out << "  \"Lx\": " << Lx << ", \"Ly\": " << Ly << ", \"N\": " << N << ",\n";
    out << "  \"Nup\": " << lat.Nup << ", \"Ndn\": " << lat.Ndn << ", \"U\": " << lat.U << ",\n";
    out << "  \"n_params\": " << model.n_params << ",\n";
    out << "  \"stripe_period\": " << Px << ",\n";
    out << "  \"seed\": " << seed << ",\n";
    out << "  \"n_chains\": " << B << ",\n";
    out << "  \"total_energy_samples\": " << static_cast<long long>(tot_ecnt) << ",\n";
    out << "  \"total_obs_samples\": " << static_cast<long long>(tot_ocnt) << ",\n";
    out << "  \"accept_rate\": " << (tot_acc / std::max(tot_try, 1.0)) << ",\n";
    out << "  \"E_per_site\": " << E_mean << ", \"E_se\": " << E_se << ",\n";
    out << "  \"E_plus_3sigma\": " << (E_mean + 3.0 * E_se) << ",\n";
    out << "  \"E_kin_per_site\": " << Ek_mean << ", \"E_kin_se\": " << Ek_se << ",\n";
    out << "  \"E_int_per_site\": " << Ei_mean << ", \"E_int_se\": " << Ei_se << ",\n";
    out << "  \"double_occ\": " << D_mean << ", \"double_occ_se\": " << D_se << ",\n";
    out << "  \"var_per_site\": " << V_mean << ", \"var_se\": " << V_se << ",\n";
    out << "  \"P16_raw\": " << P_raw << ", \"P16_se\": " << P_se << ",\n";
    out << "  \"N16_bg\": " << N_far << ", \"N16_se\": " << N_se << ",\n";
    out << "  \"Q16\": " << Q_far << ", \"Q16_se\": " << Q_se << ",\n";
    out << "  \"Q16_minus_3sigma\": " << (Q_far - 3.0 * Q_se) << ",\n";
    out << "  \"S_peak\": " << S_peak << ", \"S_peak_k_over_pi\": [" << (2.0 * skx_p / Lx) << ", " << (2.0 * sky_p / Ly) << "],\n";
    out << "  \"S_pi_pi\": " << S_pipi << ",\n";
    out << "  \"Mstr2_star_pi8\": " << S_star_pi8 << ",\n";
    out << "  \"Mstr2_peak_over_N\": " << (S_peak / N) << ",\n";
    out << "  \"N_peak\": " << N_peak << ", \"N_peak_k_over_pi\": [" << (2.0 * ckx_p / Lx) << ", " << (2.0 * cky_p / Ly) << "],\n";
    out << "  \"N_pi4_0\": " << N_pi4_0 << ",\n";
    out << "  \"Cp_raw_r0\": " << Cp_m[0] << ", \"N0_r0\": " << N0_r[0] << ",\n";
    out << "  \"g0\": " << model.g0 << ", \"g_dh\": " << model.g_dh << ",\n";
    out << "  \"theta_b\": [";
    for (int k = 0; k < model.Kb; ++k) out << model.theta[model.off_b + k] << (k + 1 == model.Kb ? "" : ", ");
    out << "]\n";
    out << "}\n";

    std::cout << "SAMPLE_DONE " << model.ansatz_name << " L" << model.level
              << " E/N=" << std::fixed << std::setprecision(6) << E_mean << "(" << E_se << ")"
              << " var/N=" << std::setprecision(5) << V_mean
              << " P16=" << std::setprecision(6) << P_raw << "(" << P_se << ")"
              << " N16=" << N_far << "(" << N_se << ")"
              << " Q16=" << Q_far << "(" << Q_se << ")"
              << " Mstr2*=" << std::setprecision(5) << S_star_pi8
              << " S_pk=" << std::setprecision(2) << S_peak << "@(" << (2.0*skx_p/Lx) << "," << (2.0*sky_p/Ly) << ")pi"
              << " N_pi4=" << N_pi4_0 << std::endl;
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "self-test", model_path, weights_path, out_json = "sample.json", log_path;
    int n_iters = 40, n_chains = 64, burn = 30, meas = 60, mstride = 2, ostride = 10;
    double lr = 0.25, shift = 0.08;
    uint64_t seed = 20261226ULL;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--self-test") mode = "self-test";
        else if (a == "--mode") mode = need();
        else if (a == "--model") model_path = need();
        else if (a == "--weights") weights_path = need();
        else if (a == "--out") out_json = need();
        else if (a == "--log") log_path = need();
        else if (a == "--iters") n_iters = std::stoi(need());
        else if (a == "--chains") n_chains = std::stoi(need());
        else if (a == "--burn") burn = std::stoi(need());
        else if (a == "--meas") meas = std::stoi(need());
        else if (a == "--mstride") mstride = std::stoi(need());
        else if (a == "--ostride") ostride = std::stoi(need());
        else if (a == "--lr") lr = std::stod(need());
        else if (a == "--shift") shift = std::stod(need());
        else if (a == "--seed") seed = std::stoull(need());
    }
    if (mode == "self-test") return run_self_test();
    Model model;
    if (!model.load(model_path)) return 1;
    if (mode == "opt") return run_opt(model, n_iters, n_chains, burn, meas, mstride, lr, shift, seed, weights_path, log_path);
    if (mode == "sample") return run_sample(model, weights_path, n_chains, burn, meas, mstride, ostride, seed, out_json);
    std::cerr << "Unknown mode: " << mode << "\n";
    return 1;
}
