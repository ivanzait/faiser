"""Reconstruction quality of stored Hermite spectra against the original run, for every bulk file and VDF cell.

    python3 publication/reconstruction_quality.py --orig TSI/two_stream_original --spectra TSI/two_stream_hermite_spectra
    python3 publication/reconstruction_quality.py --orig RECONNECTION/reconnection_large_original \\
            --spectra RECONNECTION/reconnection_large_spectra --file-stride 5 --cell-stride 4 --nproc 8
    python3 publication/reconstruction_quality.py --plot-only plots/metrics/two_stream_hermite_spectra_plain.npz

On turso: `module load Python/3.12.16` (the installed analysator package).

The spectra run writes only the forward transform (bulk_compressed.N.vlsv) and does not feed it back, so its
dynamics are those of the original run: file N of both runs is the same state (the script checks the times).
For each VDF cell present in both files the stored spectrum is reconstructed (--mode plain: f = g^2 of the
truncated series; hybrid: the Vlasiator roundtrip, Riesz contour of order vdf_tools.riesz_order, density rescaled;
both then pass Vlasiator's block mask at sp_th)
and compared with the original VDF (tools/quality_metrics.py):
    dn, du (in vth), dT     the three moments
    l2                      relative L2 error of f
    extra, missing          velocity blocks created / lost, as a fraction of the original's blocks
    peak                    peak ratio - 1
plus the stored order, Parseval delta and the compression ratio (dense block bytes 64 x 4 B per stored block of the
original vs float32 coefficient bytes, summed over the cells of the file).

Output: <out>.npz with arrays [file, cell] and <out>.png with the median, 10-90 % band and maximum over the cells
against time. Default out: plots/metrics/<spectra run>_<mode>.
"""
import os, sys, glob, argparse
os.environ.setdefault('OMP_NUM_THREADS', '1')        # one thread per worker process; parallel over files
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from multiprocessing import Pool
import warnings
import numpy as np
warnings.filterwarnings('ignore', category=RuntimeWarning)     # all-NaN slices: metrics that are exactly 0 on a log axis
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import analysator as pt
from tools import vdf_tools as vt
from tools.hermite_spectra import SpectraFile
from tools.quality_metrics import cell_quality, block_occupancy, QUALITY_KEYS

RUN_DIR = '/home/ivanzait/proj/RUNS'
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots', 'metrics')
PER_CELL = QUALITY_KEYS + ('order', 'delta', 'coeff_bytes', 'block_bytes')


def rundir(name):
    return name if os.path.isdir(name) and os.sep in name else os.path.join(RUN_DIR, name)


def file_indices(spectra_dir):
    return sorted(int(f.split('.')[-2]) for f in glob.glob(os.path.join(spectra_dir, 'bulk_compressed.*.vlsv')))


def process_file(job):
    """Metrics of every selected cell of file i: dict of arrays over the cells."""
    i, orig_dir, spec_dir, cell_stride, mode = job
    spec = SpectraFile(os.path.join(spec_dir, f'bulk_compressed.{i:07d}.vlsv'))
    orig = pt.vlsvfile.VlsvReader(os.path.join(orig_dir, f'bulk.{i:07d}.vlsv'))
    t_orig = float(orig.read_parameter('time'))
    if abs(t_orig - spec.time) > 1e-6 * max(1.0, abs(t_orig)):
        raise RuntimeError(f'file {i}: t = {t_orig} in the original, {spec.time} in the spectra run')
    vlim, vlen, dv = vt.get_vdf_parameters(orig)
    sp_th = vt.get_sparse_threshold(orig)
    v = vt.velocity_axis(vlim, vlen, dv)
    with_blocks = np.atleast_1d(orig.read(mesh='SpatialGrid', tag='CELLSWITHBLOCKS', name='proton')).astype(np.int64)
    cells = np.intersect1d(spec.ids, with_blocks)[::cell_stride]

    out = {k: np.empty(len(cells)) for k in PER_CELL}
    for j, c in enumerate(cells):
        cube = vt.build_cube(int(c), orig, vlim, vlen, dv).astype(np.float64)
        rec = spec.reconstruct(int(c), vlim, vlen, sp_th=sp_th, mode=mode)
        for k, val in cell_quality(cube, rec, v, dv).items():
            out[k][j] = val
        kk = spec.index[int(c)]
        out['order'][j], out['delta'][j] = spec.order[kk], spec.delta[kk]
        out['coeff_bytes'][j] = spec.coeff_bytes[kk]
        out['block_bytes'][j] = block_occupancy(cube).sum() * 64 * 4
    print(f'  file {i:4d}  t = {spec.time:8.3f}  {len(cells)} cells  median l2 {np.median(out["l2"]):.3g}', flush=True)
    return i, spec.time, cells, orig.get_cell_coordinates(cells), out


def compute(a):
    orig_dir, spec_dir = rundir(a.orig), rundir(a.spectra)
    files = file_indices(spec_dir)[::a.file_stride]
    if not files:
        sys.exit(f'no bulk_compressed files in {spec_dir}')
    print(f'{spec_dir} vs {orig_dir}: {len(files)} files, cell stride {a.cell_stride}, mode {a.mode}')
    jobs = [(i, orig_dir, spec_dir, a.cell_stride, a.mode) for i in files]
    if a.nproc > 1:
        with Pool(a.nproc) as pool:
            res = pool.map(process_file, jobs)
    else:
        res = [process_file(j) for j in jobs]
    res.sort(key=lambda r: r[0])

    ncell = max(len(r[2]) for r in res)
    pad = lambda x: np.pad(np.asarray(x, dtype=float), (0, ncell - len(x)), constant_values=np.nan)
    data = dict(files=np.array([r[0] for r in res]), t=np.array([r[1] for r in res]),
                cellid=np.array([pad(r[2]) for r in res]),
                xyz=np.array([np.pad(r[3], ((0, ncell - len(r[3])), (0, 0)), constant_values=np.nan) for r in res]),
                **{k: np.array([pad(r[4][k]) for r in res]) for k in PER_CELL},
                orig=orig_dir, spectra=spec_dir, mode=a.mode)
    return data


PANELS = [('order', 'stored order $N$', False), ('delta', r'Parseval $\delta$', True),
          ('ratio', 'compression ratio', False),
          ('dn', r'$|\Delta n|/n$', True), ('du', r'$|\Delta \mathbf{u}|/v_{th}$', True),
          ('dT', r'$|\Delta T|/T$', True),
          ('l2', r'$\|\Delta f\|_2/\|f\|_2$', True), ('extra', 'extra blocks / blocks', True),
          ('missing', 'missing blocks / blocks', True)]


def plot(data, out):
    t = data['t']
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, constrained_layout=True)
    for ax, (key, label, log) in zip(axes.flat, PANELS):
        if key == 'ratio':
            ax.plot(t, np.nansum(data['block_bytes'], 1) / np.nansum(data['coeff_bytes'], 1), 'k-')
            total = np.nansum(data['block_bytes']) / np.nansum(data['coeff_bytes'])
            ax.set_title(f'{label} (all files: {total:.2f})')
        else:
            x = np.abs(data[key])
            if log:
                x = np.where(x > 0, x, np.nan)
            lo, med, hi = np.nanpercentile(x, [10, 50, 90], axis=1)
            ax.fill_between(t, lo, hi, color='C0', alpha=0.3, lw=0, label='10-90 %')
            ax.plot(t, med, 'C0-', label='median')
            ax.plot(t, np.nanmax(x, 1), 'C3:', label='max')
            ax.set_title(label)
        if log:
            ax.set_yscale('log')
        ax.grid(alpha=0.3)
    axes[0, 1].legend(fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel('t [s]')
    fig.suptitle(f'{os.path.basename(str(data["spectra"]))} vs {os.path.basename(str(data["orig"]))}, '
                 f'reconstruction {data["mode"]}, {np.isfinite(data["l2"][0]).sum()} cells per file')
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print('saved ->', out)


def summary(data):
    print(f'\n{"metric":10s} {"median":>10s} {"p90":>10s} {"max":>10s}   (over all files and cells, absolute values)')
    for k in QUALITY_KEYS + ('delta', 'order'):
        x = np.abs(data[k][np.isfinite(data[k])])
        print(f'{k:10s} {np.median(x):10.3g} {np.percentile(x, 90):10.3g} {x.max():10.3g}')
    print(f'compression (dense block bytes / coefficient bytes, all files): '
          f'{np.nansum(data["block_bytes"]) / np.nansum(data["coeff_bytes"]):.2f}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--orig', help=f'original run (folder or name in {RUN_DIR})')
    p.add_argument('--spectra', help='spectra-only run with bulk_compressed files')
    p.add_argument('--mode', default='plain', choices=('plain', 'hybrid'))
    p.add_argument('--file-stride', type=int, default=1)
    p.add_argument('--cell-stride', type=int, default=1)
    p.add_argument('--nproc', type=int, default=4, help='worker processes (one bulk file each)')
    p.add_argument('--out', default=None, help='output path without extension')
    p.add_argument('--plot-only', default=None, metavar='NPZ', help='redraw from a saved npz')
    a = p.parse_args()

    if a.plot_only:
        data = dict(np.load(a.plot_only, allow_pickle=True))
        out = a.out or a.plot_only[:-4]
    else:
        if not (a.orig and a.spectra):
            p.error('--orig and --spectra are required unless --plot-only')
        data = compute(a)
        out = a.out or os.path.join(OUT_DIR, f'{os.path.basename(rundir(a.spectra).rstrip("/"))}_{a.mode}')
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        np.savez(out + '.npz', **data)
        print('saved ->', out + '.npz')
    summary(data)
    plot(data, out + '.png')


if __name__ == '__main__':
    main()
