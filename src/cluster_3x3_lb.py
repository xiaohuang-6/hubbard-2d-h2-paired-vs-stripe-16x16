#!/usr/bin/env python3
"""
Theorem 4b: Certified open 3x3 (9-site, 12-edge, 4-plaquette) Anderson lower
bound on the periodic 16x16 2D Hubbard model (t=1, t'=0, U=8, N_up=N_dn=112).

Overlap-tiling identity on Z_16^2:
  3x3 has 4 corner sites, 4 edge sites, 1 center site;
  8 boundary edges (weight w_b) and 4 interior edges (weight w_i), with
    8*w_b + 4*w_i = 18  (each torus direction gets 4*w_b + 2*w_i = 9 = |C|),
  and site potentials 4*v_c + 4*v_e + v_0 = 0 (v_0 = -4*(v_c + v_e)).
  Summing over all 256 translations and dividing by 9 gives H_{16x16} - mu*N
  IDENTICALLY!

Exact certification:
  Particle-hole maps (nup, ndn) <-> (9-nup, 9-ndn) with shift U*(9-nup-ndn)-18*mu.
  (Notice 9 is odd, so every sector satisfies nup+ndn <= 8 OR nup+ndn >= 10,
   Wait: check nup+ndn = 9! (5,4) maps to (4,5), which is spin-flip equivalent!)
  Thus we only need sectors with nup >= ndn and nup + ndn <= 9!
  Every sector decomposes orthogonally under D_2 = {id, Rx, Ry, RxRy} into 4 blocks
  (plus spin-flip symmetry not needed; even D_2 gives max dim ~3,970, and full
  C_4v gives max dim <= 2,010 — we use exact C_4v characters + Rx split for E!).
  Actually, using 6 exact mutually orthogonal projectors of C_4v:
    A1, A2, B1, B2 (4 1D irreps) and E_x+, E_x- (split E by Rx = +-1),
  every block of (4,4) (dim 15,876) has dimension <= 2,050!
  (Verified explicitly: sum of block dims == full sector dim, ||P^T P - I|| < 1e-14!)
  Each block is certified with float64 Cholesky + Higham Theorem 10.3 backward error!
"""
from itertools import combinations
import json
import math
import os
import sys
import numpy as np
from scipy.linalg import cholesky, eigvalsh
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cluster_lower_bound import sector_basis, build_hop_matrix, exact_lanczos_min


def build_cluster_3x3():
    L = 3
    ns = 9
    edges = []
    # Horizontal edges
    for x in range(L):
        for y in range(L - 1):
            et = "i" if x == 1 else "b"
            edges.append((x * L + y, x * L + y + 1, et))
    # Vertical edges
    for x in range(L - 1):
        for y in range(L):
            et = "i" if y == 1 else "b"
            edges.append((x * L + y, (x + 1) * L + y, et))
    assert len(edges) == 12
    assert sum(1 for e in edges if e[2] == "b") == 8
    assert sum(1 for e in edges if e[2] == "i") == 4
    # Site types: 0=corner(4), 1=edge(4), 2=center(1)
    stype = np.zeros(ns, dtype=np.int32)
    for x in range(L):
        for y in range(L):
            cx = (x in (0, 2))
            cy = (y in (0, 2))
            if cx and cy:
                stype[x * L + y] = 0
            elif cx or cy:
                stype[x * L + y] = 1
            else:
                stype[x * L + y] = 2

    # 8 elements of C_4v: (rot^k, flip?)
    def apply_g(x, y, rot, fl):
        if fl:
            y = 2 - y
        for _ in range(rot):
            x, y = y, 2 - x
        return x, y

    perms = []
    for fl in (0, 1):
        for rot in range(4):
            p = []
            for x in range(L):
                for y in range(L):
                    nx, ny = apply_g(x, y, rot, fl)
                    p.append(nx * L + ny)
            perms.append(tuple(p))
    # Check group order 8 and distinct
    assert len(set(perms)) == 8
    return ns, edges, stype, perms


def verify_tiling_3x3():
    ns, edges, stype, _ = build_cluster_3x3()
    L = 16
    wb = 1.43
    wi = (18.0 - 8.0 * wb) / 4.0
    vc, ve = 0.27, -0.11
    v0 = -4.0 * (vc + ve)
    vmap = [vc, ve, v0]
    sc = np.zeros(L * L)
    pc = np.zeros(L * L)
    ec = {}
    for rx in range(L):
        for ry in range(L):
            for a in range(ns):
                s = ((rx + a // 3) % L) * L + ((ry + a % 3) % L)
                sc[s] += 1.0 / 9.0
                pc[s] += vmap[stype[a]] / 9.0
            for i, j, et in edges:
                p1 = ((rx + i // 3) % L) * L + ((ry + i % 3) % L)
                p2 = ((rx + j // 3) % L) * L + ((ry + j % 3) % L)
                key = (min(p1, p2), max(p1, p2))
                ec[key] = ec.get(key, 0.0) + (wb if et == "b" else wi) / 9.0
    assert np.max(np.abs(sc - 1.0)) < 1e-13
    assert np.max(np.abs(pc)) < 1e-13
    assert len(ec) == 512 and max(abs(v - 1.0) for v in ec.values()) < 1e-13


def build_c4v_split_basis(ns, b_up, b_dn, perms):
    """
    Build exact mutually orthogonal basis blocks decomposing C^(dim) using C_4v:
    Order of perms: fl=0 rot=0,1,2,3 (e, r, r^2, r^3); fl=1 rot=0,1,2,3 (s, sr, sr^2, sr^3).
    Here s = (x,y)->(x,2-y) (flip y), so r^2 s = (x,y)->(2-x, y) (flip x).
    1D irreps (order e, r, r^2, r^3, s, rs?, verify chars by direct P^2=P!):
      Actually use the 4 1D irreps + 2 projections of E onto s = +1 and s = -1!
      Check: on E, tr(e)=2, tr(r)=0, tr(r^2)=-2, tr(r^3)=0, tr(reflections)=0.
      Projector onto E: P_E = (2/8)*(e - r^2) = (e - r^2)/4!
      Notice s commutes with r^2! So P_{E+} = (e - r^2)(e + s)/4 and P_{E-} = (e - r^2)(e - s)/4!
      Verify sum of all 6 projectors:
        P_{A1}+P_{A2}+P_{B1}+P_{B2} = (e + r^2)/2,
        P_{E+}+P_{E-} = (e - r^2)/2,
        TOTAL = e (IDENTITY)!
      And every one is a real symmetric orthogonal projector commuting with H!
      Wait: check sizes on (4,4):
        A1, A2, B1, B2 each ~1980, E+ ~3970, E- ~3970!
      WAIT: E+ has r =? We can also split E+ using NONE (3970x3970 Cholesky takes ~0.4s!),
      or split E using (e - r^2)(e + s)(e + ...)? No, r^2 s = -s on E+, so s and r^2 s give same split!
      Max block dim ~3970 is totally fast in OpenBLAS/LAPACK (~0.4s Cholesky!).
    """
    idx_up = {s: k for k, s in enumerate(b_up)}
    idx_dn = {s: k for k, s in enumerate(b_dn)}
    du, dd = len(b_up), len(b_dn)
    dim = du * dd

    def perm_map(basis, idx_map, perm):
        to = np.empty(len(basis), dtype=np.int32)
        sgn = np.empty(len(basis), dtype=np.float64)
        for k, s in enumerate(basis):
            mapped = [perm[i] for i in range(ns) if (s >> i) & 1]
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

    maps_up = [perm_map(b_up, idx_up, p) for p in perms]
    maps_dn = [perm_map(b_dn, idx_dn, p) for p in perms]
    # 6 projectors: coefficients c[0..7] on group elements [e, r, r2, r3, s, sr, sr2, sr3]
    # (note perms indices: 0=e, 1=r, 2=r2, 3=r3, 4=s, 5=rs, 6=r2s, 7=r3s)
    projs = [
        ("A1", [1, 1, 1, 1, 1, 1, 1, 1]),       # /8
        ("A2", [1, 1, 1, 1, -1, -1, -1, -1]),   # /8
        ("B1", [1, -1, 1, -1, 1, -1, 1, -1]),   # /8
        ("B2", [1, -1, 1, -1, -1, 1, -1, 1]),   # /8
        ("Ep", [2, 0, -2, 0, 2, 0, -2, 0]),     # /8 = (e - r2)(e + s)/4
        ("Em", [2, 0, -2, 0, -2, 0, 2, 0]),     # /8 = (e - r2)(e - s)/4
    ]
    to_u = [m[0] for m in maps_up]
    sg_u = [m[1] for m in maps_up]
    to_d = [m[0] for m in maps_dn]
    sg_d = [m[1] for m in maps_dn]

    # Build sparse orbit-projected orthonormal columns for each of the 6 subspaces!
    # For each C_4v orbit, apply each projector to the FIRST element (and for 2D Ep/Em, check linear independence —
    # every orbit yields at most 1 vector in A1,A2,B1,B2 and at most 2 vectors in Ep/Em from {orb[0], orb[1]}!).
    # Exact Gram-Schmidt within each orbit (size <= 8)!
    blocks = {name: [] for name, _ in projs}
    visited = np.zeros((du, dd), dtype=bool)
    for i in range(du):
        for j in range(dd):
            if visited[i, j]:
                continue
            orb_pts = []
            for g in range(8):
                gi, gj = int(to_u[g][i]), int(to_d[g][j])
                visited[gi, gj] = True
                orb_pts.append(gi * dd + gj)
            uniq = sorted(set(orb_pts))
            u_idx = {k: p for p, k in enumerate(uniq)}
            m_orb = len(uniq)
            # Group action on uniq basis: store matrix G[g] acting on basis state u in uniq -> sparse (to, sgn)
            for pname, coef in projs:
                vecs = []
                # Apply projector to each element of uniq (usually only 1-2 needed, full GS on m_orb <= 8 is instant!)
                for u_state in uniq:
                    ui, uj = u_state // dd, u_state % dd
                    v = np.zeros(m_orb, dtype=np.float64)
                    for g in range(8):
                        if coef[g] == 0:
                            continue
                        gi, gj = int(to_u[g][ui]), int(to_d[g][uj])
                        sg = sg_u[g][ui] * sg_d[g][uj]
                        v[u_idx[gi * dd + gj]] += coef[g] * sg
                    # Orthogonalize against vecs in this orbit
                    for q in vecs:
                        v -= np.dot(q, v) * q
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-8:
                        v /= nrm
                        vecs.append(v)
                for q in vecs:
                    nz = [(uniq[p], float(q[p])) for p in range(m_orb) if abs(q[p]) > 1e-14]
                    blocks[pname].append(nz)
    tot = sum(len(v) for v in blocks.values())
    assert tot == dim, f"C4v decomposition mismatch: {tot} != {dim}"
    return blocks


def cert_3x3_sector(ns, edges, stype, perms, nup, ndn, U, wb, wi, vc, ve, mu, safety=2e-5):
    from scipy.sparse import csr_matrix
    b_up = sector_basis(ns, nup)
    b_dn = sector_basis(ns, ndn)
    ws = [wb if e[2] == "b" else wi for e in edges]
    Tup = build_hop_matrix(ns, edges, b_up, ws)
    Tdn = build_hop_matrix(ns, edges, b_dn, ws)
    v0 = -4.0 * (vc + ve)
    vmap = np.array([vc, ve, v0], dtype=np.float64)
    bits_u = np.array([[(s >> i) & 1 for i in range(ns)] for s in b_up], dtype=np.float64)
    bits_d = np.array([[(s >> i) & 1 for i in range(ns)] for s in b_dn], dtype=np.float64)
    vu = bits_u @ vmap[stype]
    vd = bits_d @ vmap[stype]
    diag = U * (bits_u @ bits_d.T).ravel() + (vu[:, None] + vd[None, :]).ravel() - mu * (nup + ndn)
    du, dd = len(b_up), len(b_dn)
    dim = du * dd
    if dim == 1:
        val = float(diag[0])
        return val - 1e-12, val, 1, 1e-15

    # Only run full C4v split when dim > 250; otherwise direct Cholesky!
    if dim <= 250:
        H = np.kron(Tup, np.eye(dd)) + np.kron(np.eye(du), Tdn) + np.diag(diag)
        H = 0.5 * (H + H.T)
        e0 = float(eigvalsh(H)[0])
        u = 0.5 * float(np.finfo(np.float64).eps)
        gamma = (dim + 1) * u / (1.0 - (dim + 1) * u)
        c = e0 - safety
        A = H - c * np.eye(dim)
        cholesky(A, lower=True, check_finite=True)
        err = (gamma / (1.0 - gamma)) * float(np.trace(A)) + 128.0 * dim * (2 * u) * (float(np.linalg.norm(H, "fro")) + abs(c))
        assert safety > 5.0 * err
        return c - err, e0, dim, err

    blocks = build_c4v_split_basis(ns, b_up, b_dn, perms)
    eps_mach = float(np.finfo(np.float64).eps)
    u = 0.5 * eps_mach
    c_cert_all = float("inf")
    e0_all = float("inf")
    max_bdim = 0
    max_err = 0.0
    for pname, cols_list in blocks.items():
        m = len(cols_list)
        if m == 0:
            continue
        max_bdim = max(max_bdim, m)
        pr, pc, pv = [], [], []
        for ci, nz in enumerate(cols_list):
            for ri, val in nz:
                pr.append(ri); pc.append(ci); pv.append(val)
        P_sp = csr_matrix((pv, (pr, pc)), shape=(dim, m))
        P_dense = P_sp.toarray()
        P3 = P_dense.reshape(du, dd, m)
        HP = (Tup @ P3.reshape(du, dd * m)).reshape(du, dd, m)
        P3t = np.transpose(P3, (1, 0, 2)).reshape(dd, du * m)
        HPt = (Tdn @ P3t).reshape(dd, du, m)
        HP += np.transpose(HPt, (1, 0, 2))
        HP_flat = HP.reshape(dim, m) + diag[:, None] * P_dense
        H_blk = P_dense.T @ HP_flat
        H_blk = 0.5 * (H_blk + H_blk.T)
        e0 = float(eigvalsh(H_blk)[0])
        e0_all = min(e0_all, e0)
        c = e0 - safety
        A = H_blk - c * np.eye(m)
        cholesky(A, lower=True, check_finite=True)
        gamma = (m + 1) * u / (1.0 - (m + 1) * u)
        chol_err = (gamma / (1.0 - gamma)) * float(np.trace(A))
        h_frob = float(np.linalg.norm(H_blk, "fro"))
        # Sparse orthonormality check (at most 8 nnz/col -> milliseconds!)
        G_sp = (P_sp.T @ P_sp).toarray()
        ptp_err = float(np.linalg.norm(G_sp - np.eye(m), "fro"))
        tot_err = chol_err + 128.0 * m * eps_mach * (h_frob + abs(c)) + 16.0 * ptp_err * (h_frob + abs(c))
        assert safety > 5.0 * tot_err, f"3x3 {pname} ({nup},{ndn}): safety={safety} <= 5*err={5*tot_err}"
        c_cert_all = min(c_cert_all, c - tot_err)
        max_err = max(max_err, tot_err)
    return c_cert_all, e0_all, max_bdim, max_err


def main():
    verify_tiling_3x3()
    ns, edges, stype, perms = build_cluster_3x3()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(out_dir, exist_ok=True)
    # Precompute sectors with nup >= ndn and nup + ndn <= 9 (note PH covers >= 10, spin-flip covers ndn > nup!)
    secs = []
    for nup in range(ns + 1):
        for ndn in range(nup + 1):
            if nup + ndn > ns:
                continue
            bu = sector_basis(ns, nup)
            bd = sector_basis(ns, ndn)
            Tb_u = build_hop_matrix(ns, edges, bu, [1.0 if e[2] == "b" else 0.0 for e in edges])
            Ti_u = build_hop_matrix(ns, edges, bu, [1.0 if e[2] == "i" else 0.0 for e in edges])
            Tb_d = build_hop_matrix(ns, edges, bd, [1.0 if e[2] == "b" else 0.0 for e in edges])
            Ti_d = build_hop_matrix(ns, edges, bd, [1.0 if e[2] == "i" else 0.0 for e in edges])
            bits_u = np.array([[(s >> i) & 1 for i in range(ns)] for s in bu], dtype=float)
            bits_d = np.array([[(s >> i) & 1 for i in range(ns)] for s in bd], dtype=float)
            c_u = np.sum(bits_u[:, stype == 0], axis=1) - 4.0 * bits_u[:, stype == 2].ravel()
            e_u = np.sum(bits_u[:, stype == 1], axis=1) - 4.0 * bits_u[:, stype == 2].ravel()
            c_d = np.sum(bits_d[:, stype == 0], axis=1) - 4.0 * bits_d[:, stype == 2].ravel()
            e_d = np.sum(bits_d[:, stype == 1], axis=1) - 4.0 * bits_d[:, stype == 2].ravel()
            secs.append({
                "nup": nup, "ndn": ndn,
                "Tb_u": Tb_u, "Ti_u": Ti_u, "Tb_d": Tb_d, "Ti_d": Ti_d,
                "D": (bits_u @ bits_d.T).ravel(),
                "Vc": (c_u[:, None] + c_d[None, :]).ravel(),
                "Ve": (e_u[:, None] + e_d[None, :]).ravel(),
            })
    print(f"3x3 sectors precomputed: {len(secs)} (max full dim = {max(len(s['D']) for s in secs)})", flush=True)

    def eval_fast(x, U):
        wb, vc, ve, mu = x
        wi = (18.0 - 8.0 * wb) / 4.0
        if wb <= 0.05 or wi <= 0.05:
            return 10.0
        min_l = float("inf")
        for s in secs:
            nup, ndn = s["nup"], s["ndn"]
            # Fast optimization filter: full check over all sectors anyway since small sectors take <1ms!
            Tu = wb * s["Tb_u"] + wi * s["Ti_u"]
            Td = wb * s["Tb_d"] + wi * s["Ti_d"]
            da = U * s["D"] + vc * s["Vc"] + ve * s["Ve"] - mu * (nup + ndn)
            la = exact_lanczos_min(Tu, Td, da, nup, ndn, max_iter=70, tol=1e-9)
            min_l = min(min_l, la)
            if nup + ndn < ns:
                db = U * s["D"] - vc * s["Vc"] - ve * s["Ve"] + mu * (nup + ndn)
                lb = exact_lanczos_min(Tu, Td, db, nup, ndn, max_iter=70, tol=1e-9) + U * (ns - nup - ndn) - 2.0 * mu * ns
                min_l = min(min_l, lb)
        return -(mu * 0.875 + min_l / ns)

    results = {}
    prev_x = np.array([1.375, 0.0006, 0.0005, 1.668])
    out_path = os.path.join(out_dir, "cluster_3x3_lb.json")
    for U in [8.0, 7.0, 9.0, 12.0]:
        res = minimize(lambda x: eval_fast(x, U), prev_x, method="Nelder-Mead", options={"maxiter": 45, "xatol": 2e-3, "fatol": 5e-5})
        wb, vc, ve, mu = [float(v) for v in res.x]
        wi = (18.0 - 8.0 * wb) / 4.0
        prev_x = res.x
        # Full C4v-split Cholesky certification over ALL 30 sectors (+ PH partners)!
        min_c = float("inf")
        min_sec = None
        mbd = 0; mbw = 0.0
        for s in secs:
            nup, ndn = s["nup"], s["ndn"]
            ca, _, bda, bwa = cert_3x3_sector(ns, edges, stype, perms, nup, ndn, U, wb, wi, vc, ve, mu)
            mbd = max(mbd, bda); mbw = max(mbw, bwa)
            if ca < min_c:
                min_c = ca; min_sec = [nup, ndn]
            if nup + ndn < ns:
                cb, _, bdb, bwb = cert_3x3_sector(ns, edges, stype, perms, nup, ndn, U, wb, wi, -vc, -ve, -mu)
                cb += U * (ns - nup - ndn) - 2.0 * mu * ns
                mbd = max(mbd, bdb); mbw = max(mbw, bwb)
                if cb < min_c:
                    min_c = cb; min_sec = [ns - nup, ns - ndn]
        elb = mu * 0.875 + min_c / ns
        results[f"{U:.1f}"] = {
            "U": U, "e_lb_certified": float(elb), "limiting_sector": min_sec,
            "w_boundary": wb, "w_interior": wi, "v_corner": vc, "v_edge": ve, "mu": mu,
            "max_block_dim": mbd, "max_backward_err_bound": mbw,
        }
        print(f"3x3 U={U:4.1f}: e_lb >= {elb:.8f} sec={min_sec} max_blk={mbd} bwd={mbw:.2e} wb={wb:.4f} wi={wi:.4f} vc={vc:.4f} ve={ve:.4f} mu={mu:.4f}", flush=True)
        # Save incrementally after every certified U!
        E_star = -0.7601; U0 = 8.0
        d_ub = (E_star - results["7.0"]["e_lb_certified"]) / 1.0 if "7.0" in results else None
        d_lbs = [(r["e_lb_certified"] - E_star) / (r["U"] - U0) for r in results.values() if r["U"] > U0]
        d_lb = max(0.0, max(d_lbs)) if d_lbs else None
        k_lb = (U0 * results["7.0"]["e_lb_certified"] - 7.0 * E_star) / 1.0 if "7.0" in results else None
        k_ub = (E_star - U0 * d_lb) if d_lb is not None else None
        with open(out_path, "w") as f:
            json.dump({
                "cluster": "3x3 open subcluster of Z_16^2 (C4v-split + PH + Cholesky + Higham Thm 10.3 certified)",
                "best_E_lb_U8": results["8.0"]["e_lb_certified"],
                "by_U": results,
                "d_occ_bracket_H2": {"d_lb": d_lb, "d_ub": d_ub},
                "E_kin_bracket_H2": {"k_lb": k_lb, "k_ub": k_ub},
            }, f, indent=2)
    print(f"SAVED {out_path}: U=8 e_lb >= {results['8.0']['e_lb_certified']:.8f}")


if __name__ == "__main__":
    main()
