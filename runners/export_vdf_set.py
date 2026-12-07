"""Export a set of VDFs from Vlasiator bulk files to one .npz in Vlasiator's own sparse block format.

    python3 runners/export_vdf_set.py                                    # TSI defaults below
    python3 runners/export_vdf_set.py --run two_stream_original --files 0 20 27 40 60 --cells 32 96 160 224 \\
            --out plots/vdf_sets/tsi_vdf_set.npz

On turso: `module load Python/3.12.16`. The .npz needs only numpy to read (see README inside it).

Every VDF is stored as Vlasiator stores it: the global ids of its velocity blocks and the 64 values of each block.
The blocks of all VDFs are concatenated; VDF k owns rows block_offset[k]:block_offset[k + 1].
"""
import os, sys, argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import analysator as pt
from tools import vdf_tools as vt

RUN_DIR = '/home/ivanzait/proj/RUNS'
WID = 4

README = """VDF set in Vlasiator's sparse velocity-block format (numpy only needed).

Velocity mesh (same for all VDFs): blocks of WID^3 = 4x4x4 cells, n_blocks = [nbx, nby, nbz] blocks per axis,
mesh_min = [vx_min, vy_min, vz_min] [m/s], dv = [dvx, dvy, dvz] [m/s]. sp_th = sparsity threshold (proton_sparse
minValue) [s^3 m^-6].

VDF k (k = 0 .. n-1): rows block_offset[k] : block_offset[k+1] of
    block_ids   uint32 (nblocks_total,)      global block id  b = bx + nbx * (by + nby * bz)
    values      float32 (nblocks_total, 64)  f [s^3 m^-6] of the 64 cells of the block, cell index c = i + 4*(j + 4*k)
                                             (i along vx fastest), as Vlasiator's BLOCKVARIABLE
Cell (i, j, k) of block b has velocity
    v_x = mesh_min[0] + (4*bx + i + 0.5) * dv[0]   (likewise y with by, j and z with bz, k)
Blocks not listed are empty (f = 0); values inside listed blocks may be below sp_th (the halo) or slightly negative.

Per VDF: run, bulk_file (bulk index), t [s], cellid, xyz [m] (spatial cell centre), and its moments from the cells
n [m^-3], u [m/s] (3), vth [m/s] = sqrt((Pxx + Pyy + Pzz) / (3 n)) (the isotropic thermal speed of Vlasiator's Hermite
output).

Dense cube f[iz, iy, ix] of shape (4*nbz, 4*nby, 4*nbx):
    def dense(d, k):
        nbx, nby, nbz = d['n_blocks']
        cube = np.zeros((4 * nbz, 4 * nby, 4 * nbx), np.float32)
        s = slice(d['block_offset'][k], d['block_offset'][k + 1])
        b = d['block_ids'][s].astype(np.int64)
        bx, by, bz = b % nbx, (b // nbx) % nby, b // (nbx * nby)
        vals = d['values'][s].reshape(-1, 4, 4, 4)          # [block, k, j, i]
        for n in range(len(b)):
            cube[4*bz[n]:4*bz[n]+4, 4*by[n]:4*by[n]+4, 4*bx[n]:4*bx[n]+4] = vals[n]
        return cube
"""


def blocks_of_cell(reader, cellid, n_cells_per_block=WID ** 3):
    """(block ids, values (nblocks, 64)) of one spatial cell, from its stored velocity cells."""
    vdf = reader.read_velocity_cells(int(cellid), 'proton')
    vcid = np.fromiter(vdf.keys(), dtype=np.int64)
    val = np.fromiter(vdf.values(), dtype=np.float32)
    bid, local = vcid // n_cells_per_block, vcid % n_cells_per_block
    blocks, row = np.unique(bid, return_inverse=True)
    values = np.zeros((len(blocks), n_cells_per_block), np.float32)
    values[row, local] = val
    return blocks.astype(np.uint32), values


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', default='two_stream_original', help=f'run folder or name in {RUN_DIR}')
    p.add_argument('--files', type=int, nargs='+', default=[0, 20, 27, 40, 60], help='bulk file indices')
    p.add_argument('--cells', type=int, nargs='+', default=[32, 96, 160, 224], help='spatial cell ids')
    p.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots',
                                                  'vdf_sets', 'tsi_vdf_set.npz'))
    a = p.parse_args()
    run = a.run if os.sep in a.run else os.path.join(RUN_DIR, a.run)

    ids, vals, meta = [], [], []
    mesh = None
    for i in a.files:
        reader = pt.vlsvfile.VlsvReader(os.path.join(run, f'bulk.{i:07d}.vlsv'))
        t = float(reader.read_parameter('time'))
        nb = np.asarray(reader.get_velocity_mesh_size(pop='proton')[:3], dtype=np.int64)
        ext = np.asarray(reader.get_velocity_mesh_extent(pop='proton'), dtype=np.float64)
        this = dict(n_blocks=nb, mesh_min=ext[:3], dv=(ext[3:] - ext[:3]) / (WID * nb),
                    sp_th=vt.get_sparse_threshold(reader))
        if mesh is None:
            mesh = this
        elif not all(np.allclose(mesh[k], this[k]) for k in mesh):
            sys.exit(f'bulk {i}: velocity mesh differs from the first file')
        vlim, vlen, dv = vt.get_vdf_parameters(reader)
        for c in a.cells:
            b, v = blocks_of_cell(reader, c)
            cube = vt.build_cube(c, reader, vlim, vlen, dv).astype(np.float64)
            u = vt.get_drift_velocity_cube(cube, vlim, vlen)
            ids.append(b)
            vals.append(v)
            meta.append(dict(bulk_file=i, t=t, cellid=c, xyz=reader.get_cell_coordinates(c), n=cube.sum() * dv ** 3,
                             u=u, vth=vt.get_thermal_velocity_cube(cube, vlim, vlen, u)))
            print(f'  bulk {i:3d}  t = {t:6.2f} s  cell {c:4d}  {len(b):6d} blocks  n = {meta[-1]["n"]:.4g} m^-3')

    counts = np.array([len(b) for b in ids])
    out = dict(README=README, run=run, WID=WID, **mesh,
               block_offset=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
               block_ids=np.concatenate(ids), values=np.concatenate(vals),
               **{k: np.array([m[k] for m in meta]) for k in meta[0]})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f'{len(meta)} VDFs, {counts.sum()} blocks -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
