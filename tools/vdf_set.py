"""
Loader for VDF sets exported by runners/export_vdf_set.py (Vlasiator's sparse block format), numpy only.

Gives the VDFs in the conventions of tools/vdf_tools.py: dense cube[iz, iy, ix] of shape (vlen, vlen, vlen) on the
cubic mesh (vlim, vlen, dv), identical to vdf_tools.build_cube, and per-VDF fields named as in the Hermite database
of runners/run_multi_cell.py (cellids, coords, v_means, v_ths).

    from tools.vdf_set import load_vdf_set, dense_cube, iter_cubes
    d = load_vdf_set('tsi_vdf_set.npz')
    cube = dense_cube(d, 13)                                        # float32, like vt.build_cube
    coeffs, N, deltas = vt.adaptive_transform(cube.astype(float), d['vlim'], d['vlen'], d['v_ths'][13],
                                              d['v_means'][13], max_order=33, tolerance=0.005, sqrt_f=True)
"""
import numpy as np

WID = 4


def load_vdf_set(path):
    """
    dict with
        n_vdfs, vlim, vlen, dv, sp_th                     mesh (cubic, symmetric about 0) and sparsity threshold
        cellids, coords (N, 3) [m], v_means (N, 3) [m/s], v_ths (N,) [m/s], n (N,) [m^-3], t (N,) [s], bulk_files (N,)
        run, README                                       source run and format description
    and the raw block arrays (n_blocks, block_offset, block_ids, values) used by dense_cube.
    """
    with np.load(path) as f:
        raw = {k: f[k] for k in f.files}
    nb = raw['n_blocks'].astype(np.int64)
    mesh_min, dv3 = raw['mesh_min'].astype(np.float64), raw['dv'].astype(np.float64)
    if not (np.all(nb == nb[0]) and np.allclose(dv3, dv3[0]) and np.allclose(mesh_min, mesh_min[0])):
        raise ValueError(f'{path}: velocity mesh is not cubic (n_blocks {nb}, dv {dv3}, min {mesh_min}); '
                         'vdf_tools needs the same mesh on all axes')
    vlen, dv, vlim = int(WID * nb[0]), float(dv3[0]), float(-mesh_min[0])
    if not np.isclose(vlim, vlen * dv / 2):
        raise ValueError(f'{path}: velocity mesh is not symmetric about 0 (min {-vlim}, extent {vlen * dv})')
    return dict(n_vdfs=len(raw['cellid']), vlim=vlim, vlen=vlen, dv=dv, sp_th=float(raw['sp_th']),
                cellids=raw['cellid'].astype(np.int64), coords=raw['xyz'], v_means=raw['u'], v_ths=raw['vth'],
                n=raw['n'], t=raw['t'], bulk_files=raw['bulk_file'], run=str(raw['run']), README=str(raw['README']),
                n_blocks=nb, block_offset=raw['block_offset'], block_ids=raw['block_ids'], values=raw['values'])


def dense_cube(d, k):
    """VDF k as cube[iz, iy, ix], float32, shape (vlen, vlen, vlen); zero outside its stored blocks."""
    nbx, nby, nbz = d['n_blocks']
    s = slice(int(d['block_offset'][k]), int(d['block_offset'][k + 1]))
    b = d['block_ids'][s].astype(np.int64)
    bx, by, bz = b % nbx, (b // nbx) % nby, b // (nbx * nby)
    blocks = np.zeros((nbz, nby, nbx, WID, WID, WID), np.float32)          # [bz, by, bx, k, j, i]
    blocks[bz, by, bx] = d['values'][s].reshape(-1, WID, WID, WID)
    return blocks.transpose(0, 3, 1, 4, 2, 5).reshape(nbz * WID, nby * WID, nbx * WID)


def iter_cubes(d):
    """(k, cube) for every VDF of the set."""
    for k in range(d['n_vdfs']):
        yield k, dense_cube(d, k)
