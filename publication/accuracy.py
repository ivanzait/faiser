"""Accuracy of a Hermite roundtrip run against its original run at one moment: fields and VDFs.

    python3 publication/accuracy.py --orig RECONNECTION/reconnection_original --rt RECONNECTION/reconnection_roundtrip
    python3 publication/accuracy.py --orig TSI/two_stream_original --rt TSI/two_stream_hermite_roundtrip --file 30
    python3 publication/accuracy.py --plot-only plots/metrics/accuracy_reconnection_original_vs_reconnection_roundtrip_f45.npz

On turso: `module load Python/3.12.16`; for many cells use publication/run_accuracy.sh on a compute node.

Both runs are read at bulk file --file (default: the last file both have; the times must agree).
Fields (all cells): relative L2 norms of the differences, ||X_rt - X_orig|| / ||X_orig|| over the whole box and all
components, for B (vg_b_vol), E (vg_e_vol), rho and V of the protons.
VDFs: cells with a stored VDF in both runs, every --x-stride-th cell along x and all cells along y and z;
per cell tools/quality_metrics.cell_quality(original, roundtrip): dn, du (in vth), dT, l2, extra and missing blocks,
peak. The cells are split over --nproc processes.

Output plots/metrics/accuracy_<orig>_vs_<rt>_f<file>:
    .npz   field norms and per-cell metrics with cell ids and coordinates
    .png   histograms of the per-cell metrics with the field norms, and the metrics against x (1D) or as x-z maps (2D)
"""
import os, sys, glob, argparse
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from multiprocessing import Pool
import warnings
import numpy as np
warnings.filterwarnings('ignore', category=RuntimeWarning)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import analysator as pt
from tools import vdf_tools as vt
from tools.quality_metrics import cell_quality, QUALITY_KEYS

RUN_DIR = '/home/ivanzait/proj/RUNS'
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots', 'metrics')
FIELDS = {'B': 'vg_b_vol', 'E': 'vg_e_vol', 'rho': 'proton/vg_rho', 'V': 'proton/vg_v'}


def rundir(name):
    return name if os.path.isdir(name) else os.path.join(RUN_DIR, name)


def bulk(run, i):
    return os.path.join(run, f'bulk.{i:07d}.vlsv')


def read_sorted(reader, var):
    order = np.argsort(reader.read_variable('CellID'))
    return np.asarray(reader.read_variable(var), dtype=np.float64)[order]


def field_norms(ro, rr):
    """{name: ||X_rt - X_orig|| / ||X_orig||} over all cells and components."""
    out = {}
    for name, var in FIELDS.items():
        a, b = read_sorted(ro, var), read_sorted(rr, var)
        out[name] = float(np.linalg.norm(b - a) / np.linalg.norm(a))
    return out


def select_cells(reader, x_stride):
    """VDF cells with x index divisible by x_stride (all y, z), sorted."""
    cells = np.sort(np.atleast_1d(reader.read(mesh='SpatialGrid', tag='CELLSWITHBLOCKS', name='proton'))
                    .astype(np.int64))
    xmin, _, _, xmax, _, _ = reader.get_spatial_mesh_extent()
    nx = reader.get_spatial_mesh_size()[0]
    ix = np.floor((reader.get_cell_coordinates(cells)[:, 0] - xmin) / ((xmax - xmin) / nx)).astype(int)
    return cells[ix % x_stride == 0]


def process_cells(job):
    """Per-cell metrics of one chunk of cells: {metric: array}."""
    f_orig, f_rt, cells = job
    ro, rr = pt.vlsvfile.VlsvReader(f_orig), pt.vlsvfile.VlsvReader(f_rt)
    vlim, vlen, dv = vt.get_vdf_parameters(ro)
    v = vt.velocity_axis(vlim, vlen, dv)
    out = {k: np.full(len(cells), np.nan) for k in QUALITY_KEYS}
    for j, c in enumerate(cells):
        a = vt.build_cube(int(c), ro, vlim, vlen, dv).astype(np.float64)
        b = vt.build_cube(int(c), rr, vlim, vlen, dv).astype(np.float64)
        if a.any() and b.any():
            for k, val in cell_quality(a, b, v, dv).items():
                out[k][j] = val
    print(f'  {len(cells)} cells done', flush=True)
    return out


def compute(a):
    orig, rt = rundir(a.orig), rundir(a.rt)
    if a.file is None:
        idx = lambda d: {int(f.split('.')[-2]) for f in glob.glob(os.path.join(d, 'bulk.*.vlsv'))}
        a.file = max(idx(orig) & idx(rt))
    ro, rr = pt.vlsvfile.VlsvReader(bulk(orig, a.file)), pt.vlsvfile.VlsvReader(bulk(rt, a.file))
    t_o, t_r = float(ro.read_parameter('time')), float(rr.read_parameter('time'))
    if abs(t_o - t_r) > 1e-3 * max(1.0, abs(t_o)):
        sys.exit(f'bulk {a.file}: t = {t_o} in {orig}, {t_r} in {rt}')

    norms = field_norms(ro, rr)
    cells = np.intersect1d(select_cells(ro, a.x_stride), select_cells(rr, a.x_stride))
    print(f'bulk {a.file}, t = {t_o:.3f} s: {len(cells)} VDF cells (x stride {a.x_stride}) on {a.nproc} processes')
    chunks = [c for c in np.array_split(cells, a.nproc) if len(c)]
    jobs = [(bulk(orig, a.file), bulk(rt, a.file), c) for c in chunks]
    if a.nproc > 1:
        with Pool(a.nproc) as pool:
            res = pool.map(process_cells, jobs)
    else:
        res = [process_cells(j) for j in jobs]

    nx, ny, nz = ro.get_spatial_mesh_size()
    return dict(bulk_file=a.file, t=t_o, orig=orig, rt=rt, x_stride=a.x_stride, grid=np.array([nx, ny, nz]),
                cellid=cells, xyz=ro.get_cell_coordinates(cells),
                **{f'norm_{k}': v for k, v in norms.items()},
                **{k: np.concatenate([r[k] for r in res]) for k in QUALITY_KEYS})


LABELS = {'dn': r'$\Delta n/n$', 'du': r'$|\Delta \mathbf{u}|/v_{th}$', 'dT': r'$\Delta T/T$',
          'l2': r'$\|\Delta f\|_2/\|f\|_2$', 'extra': 'extra blocks / blocks', 'missing': 'missing blocks / blocks',
          'peak': r'$f_{max}$ ratio $-$ 1'}
SIGNED = ('dn', 'dT', 'peak')


def summary(d):
    print(f'\nfields, ||X_rt - X_orig|| / ||X_orig||: ' +
          ', '.join(f'{k} {float(d["norm_" + k]):.3g}' for k in FIELDS))
    print(f'{"metric":10s} {"median":>10s} {"p90":>10s} {"max":>10s}   (absolute values over the cells)')
    for k in QUALITY_KEYS:
        x = np.abs(d[k][np.isfinite(d[k])])
        print(f'{k:10s} {np.median(x):10.3g} {np.percentile(x, 90):10.3g} {x.max():10.3g}')


def plot(d, out):
    two_d = int(d['grid'][2]) > 1
    keys = QUALITY_KEYS
    fig = plt.figure(figsize=(20, 4 + 2.6 * len(keys)) if two_d else (20, 12), constrained_layout=True)
    gs = fig.add_gridspec(len(keys) if two_d else 2, 2 if two_d else len(keys), width_ratios=[1, 3] if two_d else None)
    x, z = d['xyz'][:, 0] / 1e3, d['xyz'][:, 2] / 1e3
    for row, k in enumerate(keys):
        val = d[k]
        ok = np.isfinite(val)
        # histogram of |metric| on log bins
        ax = fig.add_subplot(gs[row, 0] if two_d else gs[0, row])
        av = np.abs(val[ok])
        pos = av[av > 0]
        if pos.size:
            ax.hist(pos, bins=np.logspace(np.log10(pos.min()), np.log10(pos.max()) + 1e-9, 40), color='C0')
            ax.set_xscale('log')
        ax.set(title=f'|{LABELS[k]}|: median {np.median(av):.2g}, max {av.max():.2g}', ylabel='cells')
        # against x (1D) or x-z map (2D)
        ax = fig.add_subplot(gs[row, 1] if two_d else gs[1, row])
        if k in SIGNED:
            lim = np.nanmax(np.abs(val))
            norm, cmap = Normalize(-lim, lim), 'RdBu_r'
        else:
            norm, cmap = (LogNorm(pos.min(), pos.max()) if pos.size else None), 'magma'
        if two_d:
            ux, uz = np.unique(x), np.unique(z)
            grid = np.full((len(uz), len(ux)), np.nan)
            grid[np.searchsorted(uz, z), np.searchsorted(ux, x)] = val
            im = ax.pcolormesh(ux, uz, grid, cmap=cmap, norm=norm, shading='nearest')
            ax.set(ylabel='z [km]', title=f'{LABELS[k]} (every {int(d["x_stride"])}th cell in x)')
            plt.colorbar(im, ax=ax, pad=0.01)
        else:
            ax.plot(x, val, '.-')
            ax.set(title=LABELS[k], yscale='linear' if k in SIGNED else 'log')
        ax.set_xlabel('x [km]')
    norms = ', '.join(f'{k} {float(d["norm_" + k]):.2g}' for k in FIELDS)
    fig.suptitle(f'{os.path.basename(str(d["rt"]))} vs {os.path.basename(str(d["orig"]))}, bulk {int(d["bulk_file"])}, '
                 f't = {float(d["t"]):.2f} s;   fields ||X_rt - X_orig|| / ||X_orig||: {norms}')
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print('saved ->', out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--orig', help=f'original run (folder or name in {RUN_DIR})')
    p.add_argument('--rt', help='roundtrip run')
    p.add_argument('--file', type=int, default=None, help='bulk file index (default: the last one of both runs)')
    p.add_argument('--x-stride', type=int, default=20, help='every n-th cell along x (all cells along y, z)')
    p.add_argument('--nproc', type=int, default=4)
    p.add_argument('--out', default=None, help='output path without extension')
    p.add_argument('--plot-only', default=None, metavar='NPZ', help='redraw from a saved npz')
    a = p.parse_args()

    if a.plot_only:
        d = dict(np.load(a.plot_only, allow_pickle=True))
        out = a.out or a.plot_only[:-4]
    else:
        if not (a.orig and a.rt):
            p.error('--orig and --rt are required unless --plot-only')
        d = compute(a)
        name = f'accuracy_{os.path.basename(rundir(a.orig))}_vs_{os.path.basename(rundir(a.rt))}_f{d["bulk_file"]}'
        out = a.out or os.path.join(OUT_DIR, name)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        np.savez(out + '.npz', **d)
        print('saved ->', out + '.npz')
    summary(d)
    plot(d, out + '.png')


if __name__ == '__main__':
    main()
