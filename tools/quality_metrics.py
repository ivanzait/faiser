"""
Reconstruction quality of one VDF: original cube vs reconstruction, both cube[iz, iy, ix] on the same mesh.

    moments(cube, v, dv)                    n, u[3], vth (isotropic, sqrt(tr P / 3n m))
    tensor_moments(f, v, dv)                n, V[3], P (3x3 pressure tensor per unit mass)
    block_occupancy(cube, wid=4)            boolean (nb, nb, nb): blocks with any non-zero cell
    cell_quality(orig, rec, v, dv)          dict of the metrics below
    recon_metrics(orig, rec, v, dv)         dn, du, dT, dP, l2_core, l2_tail, extra, missing

Metrics (one number per cell):
    dn          n_rec / n - 1                              density
    du          |u_rec - u| / vth                          bulk velocity, in units of the original thermal speed
    dT          vth_rec^2 / vth^2 - 1                      temperature (trace of the pressure)
    l2          ||rec - orig|| / ||orig||                  relative L2 error of f
    extra       blocks of rec not in orig / blocks of orig (velocity space the reconstruction creates)
    missing     blocks of orig not in rec / blocks of orig (velocity space the reconstruction loses)
    peak        max rec / max orig - 1
recon_metrics adds
    dP          ||P_rec - P|| / ||P||                      pressure tensor (Frobenius)
    l2_core     ||rec - orig|| / ||orig|| over orig >= CORE f_max
    l2_tail     the same over orig < CORE f_max (relative to the original's tail norm)
"""
import numpy as np

QUALITY_KEYS = ('dn', 'du', 'dT', 'l2', 'extra', 'missing', 'peak')
RECON_KEYS = ('dn', 'du', 'dT', 'dP', 'l2_core', 'l2_tail', 'extra', 'missing')
CORE = 1e-3             # core / tail split of the L2 error, in units of the original's f_max (metric definition)


def moments(cube, v, dv):
    """(n, u[ux, uy, uz], vth) of cube[iz, iy, ix] with cell-centre axis v (same on all axes)."""
    n = cube.sum()
    fx, fy, fz = cube.sum(axis=(0, 1)), cube.sum(axis=(0, 2)), cube.sum(axis=(1, 2))
    u = np.array([fx @ v, fy @ v, fz @ v]) / n
    w2 = (fx @ (v - u[0]) ** 2 + fy @ (v - u[1]) ** 2 + fz @ (v - u[2]) ** 2) / n
    return n * dv ** 3, u, np.sqrt(w2 / 3.0)


def tensor_moments(f, v, dv):
    """n, V (x, y, z) and P (3x3, per unit mass, rows / columns x, y, z) of cube[iz, iy, ix]."""
    dv3 = dv ** 3
    n = f.sum() * dv3
    fx, fy, fz = f.sum(axis=(0, 1)), f.sum(axis=(0, 2)), f.sum(axis=(1, 2))
    V = np.array([fx @ v, fy @ v, fz @ v]) * dv3 / n
    wx, wy, wz = v - V[0], v - V[1], v - V[2]
    P = np.empty((3, 3))
    P[0, 0], P[1, 1], P[2, 2] = fx @ wx ** 2 * dv3, fy @ wy ** 2 * dv3, fz @ wz ** 2 * dv3
    P[0, 1] = P[1, 0] = np.einsum('zyx,y,x->', f, wy, wx) * dv3
    P[0, 2] = P[2, 0] = np.einsum('zyx,z,x->', f, wz, wx) * dv3
    P[1, 2] = P[2, 1] = np.einsum('zyx,z,y->', f, wz, wy) * dv3
    return n, V, P


def block_occupancy(cube, wid=4):
    nb = cube.shape[0] // wid
    return (cube.reshape(nb, wid, nb, wid, nb, wid) != 0).any(axis=(1, 3, 5))


def cell_quality(orig, rec, v, dv, wid=4):
    n0, u0, vth0 = moments(orig, v, dv)
    n1, u1, vth1 = moments(rec, v, dv)
    b0, b1 = block_occupancy(orig, wid), block_occupancy(rec, wid)
    nb0 = max(int(b0.sum()), 1)
    return dict(dn=n1 / n0 - 1.0,
                du=float(np.linalg.norm(u1 - u0) / vth0),
                dT=vth1 ** 2 / vth0 ** 2 - 1.0,
                l2=float(np.linalg.norm(rec - orig) / np.linalg.norm(orig)),
                extra=(b1 & ~b0).sum() / nb0,
                missing=(b0 & ~b1).sum() / nb0,
                peak=rec.max() / orig.max() - 1.0)


def recon_metrics(orig, rec, v, dv):
    """cell_quality's dn, du, dT, extra, missing plus dP and the L2 error split into core and tail (RECON_KEYS)."""
    q = cell_quality(orig, rec, v, dv)
    core = orig >= CORE * orig.max()
    rel = lambda m: float(np.linalg.norm((rec - orig)[m]) / np.linalg.norm(orig[m]))
    P0, P1 = tensor_moments(orig, v, dv)[2], tensor_moments(rec, v, dv)[2]
    return dict(dn=q['dn'], du=q['du'], dT=q['dT'], dP=float(np.linalg.norm(P1 - P0) / np.linalg.norm(P0)),
                l2_core=rel(core), l2_tail=rel(~core), extra=q['extra'], missing=q['missing'])
