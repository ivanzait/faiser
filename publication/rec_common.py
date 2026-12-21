"""Shared code of the reconnection scripts (rec_vdf_recon.py, rec_fields.py, rec_maps.py, rec_tables.py): magnetic
reconnection (2D Harris sheet in the x-z plane), original run vs the Cesaro+rescale Hermite round-trip run.

The round-trip run replaces every VDF by its Hermite round trip (forward transform with max order 33 and tolerance
0.005, hybrid reconstruction rescaled to the stored density; vlasiator_hermite hermite_cesaro f02fbd7d) on the step
before each bulk write, so its bulk file i holds round-tripped VDFs. Bulk file 0 is the initial state, before any round
trip. The spectra run writes only the forward transform (bulk_compressed.N.vlsv) and evolves as the original. File i
of the runs is at nearly, not exactly, the same t (dynamic dt): the actual t is shown.

Geometry: B0 along x, sheet normal along z; Ey is the out-of-plane reconnection field, Ez the Hall field. Flux function
A with Bz = dA/dx, Bx = -dA/dz, followed along the sheet centre (Bx = 0 in each column): the X-point is the minimum of A
along the sheet, the O-point its maximum, the reconnected flux Phi = A_O - A_X, and dPhi/dt = Ey(X) - Ey(O).
B0 and the sheet density n (for vA, B0 vA and Omega_ci) are read from the cfg of the original run.
"""
import os, glob
import numpy as np
from common import RUNDIR
import analysator as pt

RUNS    = {'original': f'{RUNDIR}/RECONNECTION/reconnection_original',                # label -> run directory; first = reference
           'round trip': f'{RUNDIR}/RECONNECTION/reconnection_rescale'}               # Cesaro+rescale Hermite round trip
SPECTRA = f'{RUNDIR}/RECONNECTION/reconnection_spectra'
PERF_RUNS = {'original': (f'{RUNDIR}/RECONNECTION/reconnection_original', None),     # label -> (run directory, Hermite timer)
             'hybrid round trip': (f'{RUNDIR}/RECONNECTION/reconnection_roundtrip', 'Hermite round trip'),
             'Cesaro+rescale round trip': (f'{RUNDIR}/RECONNECTION/reconnection_rescale', 'Hermite round trip'),
             'spectra (forward only)': (SPECTRA, 'hermite-transform')}
FILE        = 45          # bulk file of the VDF and map figures
JET_FRACTION = 0.75       # jet VDF cell: downstream of the |Vx| maximum on the sheet, where |Vx| = this x the maximum
MU0, MP, QE, KB = 4e-7 * np.pi, 1.67262192e-27, 1.602176634e-19, 1.380649e-23
STYLES  = (dict(color='k', lw=1.2), dict(color='C1', lw=1.0, ls='--'))


################################
########    READING    #########
################################

def read_cfg(rundir):
    """{(section, key): value} of the run's cfg, first occurrence of each key."""
    out, sec = {}, ''
    with open(os.path.join(rundir, os.path.basename(rundir) + '.cfg')) as fh:
        for line in fh:
            line = line.split('#')[0].strip()
            if line.startswith('['):
                sec = line.strip('[]')
            elif '=' in line:
                k, v = (s.strip() for s in line.split('=', 1))
                out.setdefault((sec, k), v)
    return out


def scales(cfg):
    """B0 [T], vA [m/s], B0 vA [V/m], Omega_ci [1/s] of the Harris sheet."""
    b0, n = float(cfg['Reconnection', 'Bx0']), float(cfg['proton_Reconnection', 'n'])
    va = b0 / np.sqrt(MU0 * n * MP)
    return dict(b0=b0, va=va, e0=b0 * va, omega=QE * b0 / MP)


def n_bulk(rundir):
    return len(glob.glob(os.path.join(rundir, 'bulk.*.vlsv')))


def read_fields(rundir, i):
    """Moments and fields of bulk file i on the (z, x) grid, with t, cell ids, cell size and extent [km]."""
    r = pt.vlsvfile.VlsvReader(os.path.join(rundir, f'bulk.{i:07d}.vlsv'))
    ids = np.asarray(r.read_variable('CellID'))
    o = np.argsort(ids)
    nx, ny, nz = (int(n) for n in r.get_spatial_mesh_size())
    assert ny == 1, 'expects a run in the x-z plane'
    grid = lambda a: np.asarray(a)[o].reshape((nz, nx) + np.shape(a)[1:])
    ext = np.asarray(r.get_spatial_mesh_extent(), dtype=float)
    d = {k: grid(r.read_variable(v)) for k, v in (('rho', 'proton/vg_rho'), ('V', 'proton/vg_v'), ('B', 'vg_b_vol'),
                                                  ('E', 'vg_e_vol'), ('P', 'vg_pressure'))}
    d.update(t=float(r.read_parameter('time')), ids=grid(ids), dx=(ext[3] - ext[0]) / nx, dz=(ext[5] - ext[2]) / nz,
             extent=(ext[0] / 1e3, ext[3] / 1e3, ext[2] / 1e3, ext[5] / 1e3))
    return d


################################
######   RECONNECTION   ########
################################

def cumtrapz(f, h, axis):
    """Cumulative trapezoid from index 0, same shape as f."""
    return h * (np.cumsum(f, axis=axis) - 0.5 * (np.take(f, [0], axis=axis) + f))


def sheet(f):
    """Flux function A(z, x) and per column the sheet centre: row j and weight w (Bx = 0 between rows j and j+1)."""
    bx, bz = f['B'][..., 0], f['B'][..., 2]
    a = cumtrapz(bz[0], f['dx'], 0)[None, :] - cumtrapz(bx, f['dz'], 0)
    nz, nx = bx.shape
    j, w = np.full(nx, nz // 2 - 1), np.full(nx, 0.5)
    for i in range(nx):
        s = np.nonzero((bx[:-1, i] <= 0) & (bx[1:, i] > 0))[0]             # Bx: - below, + above the sheet
        if s.size:
            j[i] = s[np.argmin(np.abs(s + 0.5 - nz / 2))]
            w[i] = -bx[j[i], i] / (bx[j[i] + 1, i] - bx[j[i], i])
    return a, j, w


def on_sheet(q, j, w):
    cols = np.arange(len(j))
    return (1 - w) * q[j, cols] + w * q[j + 1, cols]


def reconnection(f):
    """Reconnected flux A_O - A_X [Wb/m] and Ey at the X- and O-points [V/m] of one snapshot."""
    a, j, w = sheet(f)
    ac, ec = on_sheet(a, j, w), on_sheet(f['E'][..., 1], j, w)
    ix, io = int(np.argmin(ac)), int(np.argmax(ac))
    return ac[io] - ac[ix], ec[ix], ec[io]


def locations(f):
    """{name: (row, column)} of the three VDF cells (see rec_vdf_recon.py)."""
    a, j, w = sheet(f)
    ac = on_sheet(a, j, w)
    ix, io = int(np.argmin(ac)), int(np.argmax(ac))
    nz, nx = a.shape
    row = j + (w >= 0.5)                                                   # sheet-centre cell of each column
    side = (ix + 1 + np.arange((io - ix - 1) % nx)) % nx                   # columns from X to O on the +x side
    vx = np.abs(f['V'][row[side], side, 0])
    down = np.arange(np.argmax(vx), len(side))                             # from the |Vx| maximum towards O
    ij = side[down[np.argmax(vx[down] <= JET_FRACTION * vx.max())]]
    return {'inflow': ((row[ix] + nz - 1) // 2, ix), 'X-point': (row[ix], ix), 'jet': (row[ij], ij)}


def centres(f, rc):
    """(x, z) [km] of the centre of cell (row, column)."""
    x0, _, z0, _ = f['extent']
    return x0 + (rc[1] + 0.5) * f['dx'] / 1e3, z0 + (rc[0] + 0.5) * f['dz'] / 1e3


def axes_km(f):
    """Cell-centre coordinates x, z [km] of the (z, x) grid."""
    x0, _, z0, _ = f['extent']
    nz, nx = f['rho'].shape
    return x0 + (np.arange(nx) + 0.5) * f['dx'] / 1e3, z0 + (np.arange(nz) + 0.5) * f['dz'] / 1e3


def field_lines(ax, f, color='k', levels=14):
    """Contours of the flux function A of snapshot f (levels: a number or the contour values)."""
    a, _, _ = sheet(f)
    ax.contour(*axes_km(f), a, levels=levels, colors=color, linewidths=0.35)


################################
#######    VDF MOMENTS    ######
################################

def moments(d):
    """n [m^-3], V = (Vx, Vy, Vz) [m/s] and scalar T [K] of a dense VDF cube f[vz, vy, vx] from load()."""
    w = d['cube'] * d['dv'] ** 3
    v = d['v'] * 1e3
    vx, vy, vz = v[None, None, :], v[None, :, None], v[:, None, None]
    n = w.sum()
    V = np.array([(w * c).sum() / n for c in (vx, vy, vz)])
    T = MP * (w * ((vx - V[0]) ** 2 + (vy - V[1]) ** 2 + (vz - V[2]) ** 2)).sum() / (3 * KB * n)
    return n, V, T


def moment_errors(d, labels):
    """Round trip vs original: dn/n [%], |dV| [km/s], dT/T [%]."""
    (n0, v0, t0), (n1, v1, t1) = (moments(d[k]) for k in labels)
    return 100 * (n1 / n0 - 1), np.linalg.norm(v1 - v0) / 1e3, 100 * (t1 / t0 - 1)
