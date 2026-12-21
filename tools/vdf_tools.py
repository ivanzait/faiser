"""
VDF tools for Vlasiator bulk files and the adaptive Hermite transform.

  reading   get_vdf_parameters, build_cube, get_sparse_threshold, get_inner_boundary_cells,
            get_cellid_at_coords, get_nearest_vdf_cellid
  grid      velocity_axis, get_vdf_bounding_box, apply_bounding_box
  moments   get_drift_velocity_cube, get_thermal_velocity_cube
  Hermite   hermite_basis, adaptive_transform, coeffs_into_cube, cesaro_coeffs, reconstruct_vdf_adaptive
  checks    reconstruction_metrics

Cubes follow cube[iz, iy, ix] on a cubic velocity mesh of vlen cells per axis with cell centres
-vlim + dv/2 + i*dv (see velocity_axis). Velocities are in m/s.
"""

import os
import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


################################
########  VDF READER  #########
################################

def load_sparse_vdf(cellid, reader, vlim, dv, pop="proton"):
    vdf = reader.read_velocity_cells(cellid, pop)
    vcellids = np.fromiter(vdf.keys(), dtype=np.int64)
    order = np.argsort(vcellids)                      # reproducible ordering
    vcellids = vcellids[order]
    f = np.fromiter(vdf.values(), dtype=np.float64)[order]
    v = reader.get_velocity_cell_coordinates(vcellids)
    ijk = np.round((v + vlim - dv / 2) / dv).astype(np.int32)
    return {"v": v, "ijk": ijk, "f": np.clip(f, 0.0, None)}

def get_vdf_parameters(reader):    
    extents = reader.get_velocity_mesh_size(pop="proton")
    nx = int(extents[0] * 4)
    vx_min, vy_min, vz_min, vx_max, vy_max, vz_max = reader.get_velocity_mesh_extent(pop="proton")
    dvx = (vx_max - vx_min) / nx
    dv  = dvx   # must be cubic
    vxmin = vx_min
    vlim, vlen = abs(vxmin), nx
    return vlim, vlen, dv


def get_cellid_at_coords(reader, coords=None):
    """
    Return the spatial cellid at given [x, y, z] coordinates.
    If coords is None, uses the center of the simulation box.
    """
    if coords is None:
        xmin, ymin, zmin, xmax, ymax, zmax = reader.get_spatial_mesh_extent()
        coords = [(xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2]
    return int(reader.get_cellid(coords))


def get_nearest_vdf_cellid(reader, coords=None, pop="proton"):
    """
    Return the cellid with a stored VDF closest to given [x, y, z]
    coordinates. If coords is None, uses the center of the simulation box.
    """
    if coords is None:
        xmin, ymin, zmin, xmax, ymax, zmax = reader.get_spatial_mesh_extent()
        coords = [(xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2]
    coords = np.asarray(coords, dtype=float)

    cids_w_vdf = np.atleast_1d(reader.read(mesh="SpatialGrid", tag="CELLSWITHBLOCKS", name=pop))
    vdf_coords = reader.get_cell_coordinates(cids_w_vdf)
    dist2 = np.sum((vdf_coords - coords[np.newaxis, :]) ** 2, axis=1)
    nearest = int(cids_w_vdf[np.argmin(dist2)])
    return nearest


def velocity_axis(vlim, vlen, dv):
    return -vlim + dv / 2.0 + np.arange(vlen) * dv

def get_sparse_threshold(reader, pop="proton"):
    cfg = reader.get_config()
    return float(cfg[f'{pop}_sparse']['minValue'][0])


def get_inner_boundary_cells(reader):
    """
    Spatial cell ids inside the inner boundary (the copysphere radius around its centre). Their VDFs
    are boundary conditions, not physics, and global runs skip them.
    """
    cfg = reader.get_config()
    boundary_cfg = cfg['copysphere']
    r_min = float(boundary_cfg['radius'][0])
    center = (float(boundary_cfg['centerX'][0]),
             float(boundary_cfg['centerY'][0]),
             float(boundary_cfg['centerZ'][0]))
    cellids = reader.read_variable('CellID')
    cellids = np.asarray(cellids)
    coords = reader.get_cell_coordinates(cellids)
    r = np.linalg.norm(coords - np.asarray(center), axis=1)
    return cellids[r < r_min].astype(np.int64)



def build_cube(cellid, reader, vlim, vlen, dv):
    """
    Dense VDF of one spatial cell: cube[iz, iy, ix] of shape (vlen, vlen, vlen), float32.

    Only the velocity cells stored in the file are filled; dropped blocks stay 0. Stored values below the
    sparsity threshold (the halo) are kept as they are, and tiny negatives (~ -1e-20) occur.
    """
    vdf = reader.read_velocity_cells(cellid, "proton")

    vcellids = np.fromiter(vdf.keys(), dtype=np.int64)
    vcoords  = reader.get_velocity_cell_coordinates(vcellids)
    vx, vy, vz = vcoords[:, 0], vcoords[:, 1], vcoords[:, 2]
    fvals = np.fromiter(vdf.values(), dtype=np.float32)

    cube = np.zeros((vlen, vlen, vlen), dtype=np.float32)

    ix = np.round((vx + vlim - dv / 2) / dv).astype(np.int32)
    iy = np.round((vy + vlim - dv / 2) / dv).astype(np.int32)
    iz = np.round((vz + vlim - dv / 2) / dv).astype(np.int32)

    # clip to valid range
    mask = (ix >= 0) & (ix < vlen) & (iy >= 0) & (iy < vlen) & (iz >= 0) & (iz < vlen)
    cube[iz[mask], iy[mask], ix[mask]] = fvals[mask]
    return cube


def get_vdf_bounding_box(cube, vlim, vlen):   
    mask = cube > 0 
    if not mask.any():
        return None
    iz_idx, iy_idx, ix_idx = np.nonzero(mask)
    idx_bounds = tuple((int(i.min()), int(i.max())) for i in (iz_idx, iy_idx, ix_idx))
    dv = 2 * vlim / vlen
    v_ax = velocity_axis(vlim, vlen, dv)
    vel_bounds = tuple((float(v_ax[lo]), float(v_ax[hi])) for lo, hi in idx_bounds)
    return {'idx': idx_bounds, 'vel': vel_bounds, 'n_active': int(mask.sum())}


def apply_bounding_box(cube, idx_bounds):
    out = np.zeros_like(cube)
    (iz0, iz1), (iy0, iy1), (ix0, ix1) = idx_bounds
    out[iz0:iz1 + 1, iy0:iy1 + 1, ix0:ix1 + 1] = cube[iz0:iz1 + 1, iy0:iy1 + 1, ix0:ix1 + 1]
    return out


def apply_block_mask(rec, sp_th, width=1, wid=4, detect=None):
    """
    Copy of `rec` keeping only the velocity cells Vlasiator's sparsity rule would keep, applied to `rec` itself:
    a wid^3 block has content if any of its cells is >= sp_th, and every block within `width` blocks of a content
    block (blockAddWidthV) is kept whole, sub-threshold halo included; all other cells are set to 0. The rule's
    other part, blocks kept because a neighbouring SPATIAL cell has content there, cannot be reproduced from one
    cell. Needs vlen divisible by wid (blocks start at index 0, as in Vlasiator).

    detect: optional cube used only to decide which blocks have content (e.g. a smoothed reconstruction with
    less ringing); the mask is then applied to `rec`. Default: rec itself.
    """
    nb = rec.shape[0] // wid
    src = rec if detect is None else detect
    content = (src.reshape(nb, wid, nb, wid, nb, wid) >= sp_th).any(axis=(1, 3, 5))
    keep = np.zeros_like(content)
    padded = np.pad(content, width)
    r = range(2 * width + 1)
    for dz in r:                                     # dilation by `width` blocks in all 26 directions
        for dy in r:
            for dx in r:
                keep |= padded[dz:dz + nb, dy:dy + nb, dx:dx + nb]
    cell_keep = np.repeat(np.repeat(np.repeat(keep, wid, 0), wid, 1), wid, 2)
    return np.where(cell_keep, rec, 0)



################################
######## HERMITE TOOLS #########
################################




def hermite_basis(v_ax, order, vth, u):
    """
    Orthonormal Hermite functions sampled on `v_ax`, shape (order, len(v_ax)):

        phi_n(v) = H_n(x) exp(-x^2/2) / sqrt(2^n n! sqrt(pi) vth),   x = (v - u) / vth,

    with H_n the physicists' Hermite polynomials (H_n = 2x H_{n-1} - 2(n-1) H_{n-2}). They satisfy
    int phi_n phi_m dv = delta_nm in the continuum; on the grid this holds only while the oscillations
    of phi_n are resolved, i.e. vth spans several cells dv.
    """
    x = (v_ax - u) / vth
    H = np.zeros((order, len(x)))
    H[0] = np.exp(-0.5 * x**2)
    if order > 1:
        H[1] = 2 * x * np.exp(-0.5 * x**2)
    for n in range(2, order):
        H[n] = 2 * x * H[n - 1] - 2 * (n - 1) * H[n - 2]
    norm = np.array([math.sqrt((2**n) * math.factorial(n) * math.sqrt(math.pi) * vth)
                     for n in range(order)])
    return H / norm[:, None]


def get_drift_velocity_cube(cube, vlim, vlen):
    """
    Bulk velocity [ux, uy, uz] [m/s]: first moment of the cube over the density n = sum(f) dv^3.
    """
    dv   = 2 * vlim / vlen
    v_ax = velocity_axis(vlim, vlen, dv)
    n    = cube.sum() * dv**3
    ux   = np.einsum('zyx,x->', cube, v_ax) * dv**3 / n
    uy   = np.einsum('zyx,y->', cube, v_ax) * dv**3 / n
    uz   = np.einsum('zyx,z->', cube, v_ax) * dv**3 / n
    return np.array([ux, uy, uz])


def get_thermal_velocity_cube(cube, vlim, vlen, u, anisotropic=False):
    """
    Isotropic thermal speed sqrt((Pxx + Pyy + Pzz) / (3 n)) [m/s] about the drift u = [ux, uy, uz],
    from the 1D projections of the cube onto each velocity axis. anisotropic=True returns the per-axis
    speeds [sqrt(Pxx / n), sqrt(Pyy / n), sqrt(Pzz / n)] instead, ordered like u.

    For a VDF with several populations this is their overall spread, not the width of any one of them,
    and the Hermite basis built on it is correspondingly wide.
    """
    dv   = 2 * vlim / vlen
    v_ax = velocity_axis(vlim, vlen, dv)
    n  = cube.sum() * dv**3
    # cube[iz, iy, ix]: sum over the two axes NOT being profiled
    proj_x = cube.sum(axis=(0, 1))   # -> (vlen,), indexed like v_ax for x
    proj_y = cube.sum(axis=(0, 2))   # -> (vlen,), indexed like v_ax for y
    proj_z = cube.sum(axis=(1, 2))   # -> (vlen,), indexed like v_ax for z
    Pxx = np.sum(proj_x * (v_ax - u[0])**2) * dv**3
    Pyy = np.sum(proj_y * (v_ax - u[1])**2) * dv**3
    Pzz = np.sum(proj_z * (v_ax - u[2])**2) * dv**3

    if anisotropic:
        return np.sqrt(np.array([Pxx, Pyy, Pzz]) / n)
    return np.sqrt((Pxx + Pyy + Pzz) / (3 * n))









###########################################################################
########## ADAPTIVE  HERMITE : PARSEVAL CHECK FOR TRUNCATION  #############
###########################################################################


def adaptive_transform(vdf, vlim, vlen, vth, u,
                       max_order=14,
                       tolerance=0.15,
                       sqrt_f=True,
                       ):
    """
    Adaptive Hermite transform of a VDF cube, level by level, with a Parseval stopping rule.

    Coefficients C[l, m, n] = sum vdf * Hz[l] * Hy[m] * Hx[n] * dv^3 (index order z, y, x, like the
    cube) are computed in levels s = l + m + n (tetrahedral truncation; levels 0..N-1 hold
    N(N+1)(N+2)/6 coefficients). After each level

        delta_s = sqrt(1 - sum C^2 / (sum vdf^2 dv^3))

    is the relative L2 error of the truncated series (Parseval). The loop stops at the first s > 2 with
    delta_s < tolerance, or at max_order; higher levels are never computed.

    sqrt_f=True expands g = sqrt(f) instead of f, with the basis scaled to sqrt(2)*vth (the width of the
    square root of a Maxwellian); reconstruct_vdf_adaptive(..., sqrt_f=True) squares the result back.
    The reconstruction is then non-negative, ringing outside the support drops from ~eps*f_max to
    ~eps^2*f_max, and delta measures the density misfit (int g^2 = n). Pass the physical vth in both
    modes; the scaling is done here. Coefficients from the two modes are not interchangeable.

    vth is a scalar (one basis scale) or [vth_x, vth_y, vth_z] (a scale per axis, ordered like u).

    Cost: the contraction is split into axis passes, each cached the first time it is needed,
        Px[n]    = sum_x vdf * Hx[n]         (vlen, vlen)   O(vlen^3), once per n
        Pxy[n,m] = sum_y Px[n] * Hy[m]       (vlen,)        O(vlen^2)
        C[l,m,n] = sum_z Pxy[n,m] * Hz[l] * dv^3            O(vlen)
    so a cell that stops early pays only for the levels it reached.

    Caveats: delta is an L2 measure dominated by the peak, so it says little about the tails. When vth
    is only ~1-2 dv (cold VDFs) the sampled basis is not orthonormal and delta can drop to 0 spuriously.

    Returns
        coeffs      {(l, m, n): C} for every level up to the stopping one
        order_used  number of levels computed (s + 1); the `order` for reconstruct_vdf_adaptive
        deltas      {s: delta_s}
    """
    vth = np.broadcast_to(np.asarray(vth, dtype=float), 3)
    if sqrt_f:
        vdf = np.sqrt(np.clip(vdf, 0, None))    # Vlasiator cubes have tiny negatives (~-1e-20)
        vth = np.sqrt(2) * vth

    dv   = 2.0 * vlim / vlen
    v_ax = velocity_axis(vlim, vlen, dv)

    # Precompute all basis functions
    Hx = hermite_basis(v_ax, max_order , vth[0], u[0])
    Hy = hermite_basis(v_ax, max_order , vth[1], u[1])
    Hz = hermite_basis(v_ax, max_order , vth[2], u[2])

    dv_vol = dv ** 3
    coeffs, deltas = {}, {}
    P_total = float(np.sum(vdf**2) * dv_vol)
    P_accum = 0.0

    Px_cache = {}    # n -> sum_x vdf[z,y,x] * Hx[n,x], shape (vlen, vlen)
    Pxy_cache = {}   # (n, m) -> sum_y Px[n][z,y] * Hy[m,y], shape (vlen,)

    def get_Px(n):
        row = Px_cache.get(n)
        if row is None:
            row = np.einsum('zyx,x->zy', vdf, Hx[n])
            Px_cache[n] = row
        return row

    def get_Pxy(n, m):
        key = (n, m)
        row = Pxy_cache.get(key)
        if row is None:
            row = np.einsum('zy,y->z', get_Px(n), Hy[m])
            Pxy_cache[key] = row
        return row

    for s in range(max_order):
        for l in range(s + 1):
            for m in range(s + 1 - l):
                n = s - l - m
                c = float(np.dot(get_Pxy(n, m), Hz[l]) * dv_vol)
                coeffs[(l, m, n)] = c
                P_accum += c * c
        delta = np.sqrt(max(0.0, 1.0 - P_accum / P_total))   # Parseval delta
        deltas[s] = delta
        if s > 2 and delta < tolerance:
            return coeffs, s + 1, deltas

    return coeffs, s + 1, deltas




def coeffs_into_cube(coeffs, hermite_order):
    """
    Dense (hermite_order,)*3 array from a {(l, m, n): c} dict, zero where a coefficient is absent.
    """
    h_cube = np.zeros([hermite_order, hermite_order, hermite_order])
    for k, v in coeffs.items():
        h_cube[k] = v
    return h_cube


def cesaro_coeffs(coeffs, order, k=1):
    """
    Riesz-type mean of the Hermite series: level s = l + m + n is weighted by ((order - s) / order)**k, levels
    s >= order by 0. k=1 is the Cesaro (Fejer) mean, the average of the partial sums over levels 0..order-1;
    k=0 is the plain truncated series; larger k (any real k >= 0) smooths more. Suppresses the Gibbs ringing of the
    truncated series at the cost of smoothing it. `coeffs` is a {(l, m, n): c} dict or a dense (order,)*3 array;
    the result has the same form. With sqrt_f the weights act on the sqrt(f) series, so reconstruct as usual
    afterwards.
    """
    weight = lambda s: np.where(s < order, (np.clip(order - s, 0, None) / order) ** k, 0.0)
    if isinstance(coeffs, dict):
        return {key: c * float(weight(sum(key))) for key, c in coeffs.items()}
    l, m, n = np.indices(coeffs.shape)
    return coeffs * weight(l + m + n)


def riesz_order(coeffs, order, delta, vth, dv):
    """
    Riesz order k of the hybrid inverse (cesaro_coeffs(..., k=k)) from the stored data and the mesh step dv:
        k = 1 + 2 min(1, eps / eps_res)
    between k = 1 (Cesaro) for a Maxwellian, whose series is level 0 only, and k = 3 for a beam whose thermal speed
    is the mesh step: the colder the structure, the more energy the series holds at its cutoff and the stronger
    its ringing, which a higher k damps.
        eps     = (E_{N-2} + E_{N-1}) / (2 n)      energy of the last two levels (E_s = sum of c^2 over level s),
                                                    relative to the stored density n = sum c^2 / (1 - delta^2)
        eps_res = 4 sqrt(2/pi) sqrt(N) r^3 exp(-2 N r^2),  r = dv / vth
                                                    the same for a Maxwellian beam of thermal speed dv (WKB: level s
                                                    holds the wavenumbers q with 2 vth^2 q^2 + xi^2 = 2 s + 3)
    `coeffs` is a {(l, m, n): c} dict or a dense (order,)*3 array, as in cesaro_coeffs; N = order; vth is the stored
    (isotropic) thermal velocity of f.
    """
    if order < 2:
        return 1.0
    E = np.zeros(order)
    if isinstance(coeffs, dict):
        for key, c in coeffs.items():
            if sum(key) < order:
                E[sum(key)] += c * c
    else:
        lvl = np.add.outer(np.add.outer(np.arange(coeffs.shape[0]), np.arange(coeffs.shape[1])),
                           np.arange(coeffs.shape[2]))
        np.add.at(E, lvl[lvl < order], np.asarray(coeffs)[lvl < order] ** 2)
    n = E.sum() / (1.0 - delta ** 2)
    r = dv / vth
    eps = 0.5 * (E[-2] + E[-1]) / n
    eps_res = 4.0 * np.sqrt(2.0 / np.pi) * np.sqrt(order) * r ** 3 * np.exp(-2.0 * order * r ** 2)
    return 1.0 + 2.0 * min(1.0, eps / eps_res)


def reconstruct_vdf_adaptive(coeffs, vlim, vlen, order, vth, u, sqrt_f=True):
    """
    VDF cube from a coefficient dict: f[z, y, x] = sum C[l, m, n] Hz[l](z) Hy[m](y) Hx[n](x), done as
    one einsum over the dense coefficient cube.

    `order`, `vth`, `u` and `sqrt_f` must match the adaptive_transform call that produced `coeffs`
    (order = its order_used, or the side of a zero-padded dense spectrum). sqrt_f=True rebuilds
    g = sqrt(f) on the sqrt(2)*vth basis and returns g**2, which is non-negative. vth: scalar or per axis
    [vth_x, vth_y, vth_z], as in adaptive_transform.
    """
    vth = np.broadcast_to(np.asarray(vth, dtype=float), 3)
    if sqrt_f:
        vth = np.sqrt(2) * vth
    dv = 2.0 * vlim / vlen
    v_ax = velocity_axis(vlim, vlen, dv)
    Hx, Hy, Hz = (hermite_basis(v_ax, order, vth[i], u[i]) for i in range(3))
    h_cube = coeffs_into_cube(coeffs, order)
    rec = np.einsum('lmn,nx,my,lz->zyx', h_cube, Hx, Hy, Hz, optimize=True)
    return rec**2 if sqrt_f else rec



################################
########    CHECKS     #########
################################

def reconstruction_metrics(cube, rec, sp_th, dv, n_coeffs=None):
    """
    How well `rec` reproduces `cube`. Both cubes are cube[iz, iy, ix] on the same mesh.

    Returns a dict:
        n_orig, n_rec      densities sum(f) dv^3 [m^-3]
        l2_err             ||rec - cube|| / ||cube||, relative L2 error in f-space
    and, if n_coeffs (number of Hermite coefficients kept) is given:
        stored_cells       non-zero cells of `cube`: the velocity cells Vlasiator stored for this VDF
        n_coeffs           n_coeffs
        compression        stored_cells / n_coeffs (u, vth and the box, 10 more numbers, are not counted)
    """
    #core = cube >= sp_th
    #pos = rec[rec > 0].sum()
    ##dlog = np.abs(np.log10(np.maximum(rec[core], 1e-300) / cube[core]))
    out = {
        'n_orig':          float(cube.sum() * dv**3),
        'n_rec':           float(rec.sum() * dv**3),
        'l2_err':          float(np.linalg.norm(rec - cube) / np.linalg.norm(cube)),
        
        #'neg_mass_frac':   float(abs(rec[rec < 0].sum()) / pos) if pos > 0 else 0.0,
        #'core_cells':      int(core.sum()),
        #'dlog_median':     float(np.median(dlog)) if dlog.size else 0.0,
        #'dlog_p90':        float(np.percentile(dlog, 90)) if dlog.size else 0.0,
    }
    if n_coeffs is not None:
        stored = int(np.count_nonzero(cube))
        out.update(stored_cells=stored, n_coeffs=int(n_coeffs), compression=stored / n_coeffs)
    return out



########################################
########    READER HERMITE     #########
########################################

def canonical_keys(order):
    """(l, m, n) of the coefficients of shells 0..order-1 in file order."""
    return [(l, m, s - l - m) for s in range(order) for l in range(s + 1) for m in range(s + 1 - l)]

def n_coeffs(order):
    """Number of coefficients per cell, same convention as canonical_keys."""
    return np.array([len(canonical_keys(int(N))) for N in np.atleast_1d(order)], dtype=np.int64)

def read_spectra(reader, pop="proton"):
    """All Hermite data of one bulk_compressed file, read once."""
    ids    = np.atleast_1d(reader.read(name=pop, tag="CELLSWITHHERMITE")).astype(np.int64)
    order  = np.atleast_1d(reader.read(name=pop, tag="HERMITEORDER")).astype(np.int64)
    meta   = np.asarray(reader.read(name=pop, tag="HERMITEMETA"), dtype=np.float64).reshape(-1, 5)
    coeffs = np.asarray(reader.read(name=pop, tag="HERMITECOEFFS"), dtype=np.float64).ravel()

    start = np.concatenate([[0], np.cumsum(n_coeffs(order))])
    assert start[-1] == coeffs.size, f"{reader.file_name}: coefficient count mismatch"

    return {"ids": ids, "order": order, "u": meta[:, :3], "vth": meta[:, 3], "delta": meta[:, 4],
            "coeffs": coeffs, "start": start, "row": {int(c): k for k, c in enumerate(ids)}}


def get_cell_spectra(S, cellid):
    """Spectrum of one spatial cell."""
    k = S["row"][int(cellid)]
    N = int(S["order"][k])
    return {"N": N, "u": S["u"][k], "vth": S["vth"][k], "delta": S["delta"][k],
            "lmn": np.array(canonical_keys(N)),              # (K,3)
            "c":   S["coeffs"][S["start"][k]:S["start"][k + 1]]}   # (K,)








