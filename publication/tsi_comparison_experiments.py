"""Two-stream (counter-streaming proton beams along B) run with the Hermite roundtrip vs the original run.

    python3 publication/tsi_comparison_experiments.py

On turso: `module load Python/3.12.16` and use the installed analysator package (`import analysator`); the old clone
in ~/analysator does not work with the current matplotlib.

The runs use the same cfg except [Asterix] hermite_roundtrip (and t_max). The two round trips use the hybrid
reconstruction (Cesaro contour and block mask, plain core, Cesaro halo); 'Cesaro+rescale' also rescales each VDF to the
stored density sum(c^2)/(1 - delta^2) (vlasiator_hermite hermite_cesaro f02fbd7d; 'hybrid' is the binary before that,
6bd38497). Every figure goes to PLOTDIR:
  tsi_timeseries.png      dB_perp^2, E^2, total mass, T_par / T_perp, velocity blocks, mean Hermite order vs t
  tsi_error_growth.png    difference of each run from REF vs t, per bulk file: relative L2 norm over x of rho, T_par,
                          T_perp (divided by the norm of REF at that time) and of Vx, By (divided by the largest norm of
                          REF over the run, as they start near 0), and the relative change of the total block count
  tsi_xt.png              x-t maps of By, rho, Vx, one row per run
  tsi_phase_space.png     f(x, vx) integrated over vy, vz at the bulk files FILES, one row per run
  tsi_vdf_cell<C>_f<I>    1D cuts and projections of the VDF of cell CELL in bulk file VDF_FILE, both runs
Runs may have different lengths: the time series use every bulk file of each run, the snapshots only files that
exist in all runs. File i of the runs is at nearly, not exactly, the same time (dynamic dt): the actual t is shown.
"""
import os, re, sys, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import analysator as pt
from tools import vdf_tools as vt
from plot_routines import plot_tools
plt.rcParams['text.usetex'] = False

RUNDIR  = '/home/ivanzait/proj/RUNS'
RUNS    = {'original': f'{RUNDIR}/TSI/two_stream_original',              # label -> run directory
           'hybrid roundtrip': f'{RUNDIR}/TSI/two_stream_hermite_roundtrip',
           'Cesaro+rescale roundtrip': f'{RUNDIR}/TSI/two_stream_hermite_rescale'}
REF      = 'original'      # reference run of the error-growth figure
FILES    = [0, 3, 6, 10]   # bulk files for the phase-space snapshots
CELL     = 64              # cell id for the VDF figure
VDF_FILE = 10              # bulk file for the VDF figure
PLOTDIR  = os.path.join(os.path.dirname(__file__), '..', 'plots', 'publication')
KB, MP   = 1.380649e-23, 1.67262192e-27


################################
########    READING    #########
################################

def bulk_files(rundir):
    return sorted(glob.glob(os.path.join(rundir, 'bulk.*.vlsv')))


def bulk_file(rundir, i):
    return os.path.join(rundir, f'bulk.{i:07d}.vlsv')


def read_snapshot(reader):
    """Spatial profiles of one bulk file, cells sorted by id (= by x in this 1D run)."""
    order = np.argsort(reader.read_variable('CellID'))
    vg = lambda name: np.asarray(reader.read_variable(name))[order]
    fg = lambda name: np.asarray(reader.read_fsgrid_variable(name)).reshape(-1, 3)
    rho, v, pdiag = vg('proton/vg_rho'), vg('proton/vg_v'), vg('proton/vg_ptensor_diagonal')
    return dict(t=float(reader.read_parameter('time')),
                x=np.array([reader.get_cell_coordinates(c)[0] for c in np.sort(reader.read_variable('CellID'))]),
                rho=rho, v=v, blocks=vg('proton/vg_blocks'),
                t_par=pdiag[:, 0] / (rho * KB),                         # B0 along x
                t_perp=0.5 * (pdiag[:, 1] + pdiag[:, 2]) / (rho * KB),
                b=fg('fg_b'), e=fg('fg_e'))


def read_run(rundir):
    """Every bulk file of a run as a list of read_snapshot dicts."""
    return [read_snapshot(pt.vlsvfile.VlsvReader(f)) for f in bulk_files(rundir)]


def hermite_orders(rundir):
    """(t, mean Hermite order over cells) from the (HERMITE-RT) lines of logfile.txt; empty without the roundtrip."""
    pat = re.compile(r'\(HERMITE-RT\) tstep \d+ t ([-\d.eE+]+) \w+: (?:\w+, )?\d+ cells, mean order ([\d.]+)')
    with open(os.path.join(rundir, 'logfile.txt')) as fh:
        rows = [tuple(map(float, m.groups())) for m in map(pat.search, fh) if m]
    return np.array(rows).reshape(-1, 2).T


def reduced_vx(reader, cellid, vlim, vlen, dv):
    """f(vx) integrated over vy, vz [s m^-4] from the stored velocity cells of one spatial cell."""
    vdf = reader.read_velocity_cells(cellid, 'proton')
    vcells = np.fromiter(vdf.keys(), dtype=np.int64)
    f = np.fromiter(vdf.values(), dtype=np.float64)
    ix = np.round((reader.get_velocity_cell_coordinates(vcells)[:, 0] + vlim - dv / 2) / dv).astype(int)
    ok = (ix >= 0) & (ix < vlen)
    return np.bincount(ix[ok], weights=f[ok] * dv * dv, minlength=vlen)


def phase_space(reader):
    """(x, vx axis, f(x, vx)) of one bulk file, rows = cells sorted by id."""
    vlim, vlen, dv = vt.get_vdf_parameters(reader)
    cells = np.sort(reader.read_variable('CellID'))
    fxv = np.array([reduced_vx(reader, int(c), vlim, vlen, dv) for c in cells])
    x = np.array([reader.get_cell_coordinates(c)[0] for c in cells])
    return x, vt.velocity_axis(vlim, vlen, dv), fxv


################################
########    FIGURES    #########
################################

def fig_timeseries(series, orders):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    ax = ax.ravel()
    for label, snaps in series.items():
        t = np.array([s['t'] for s in snaps])
        mass0 = snaps[0]['rho'].sum()
        ax[0].semilogy(t, [np.mean(s['b'][:, 1] ** 2 + s['b'][:, 2] ** 2) * 1e18 for s in snaps], label=label)
        ax[1].semilogy(t, [np.mean(np.sum(s['e'] ** 2, axis=1)) for s in snaps], label=label)
        ax[2].plot(t, [s['rho'].sum() / mass0 - 1 for s in snaps], label=label)
        l, = ax[3].plot(t, [np.mean(s['t_par']) / 1e6 for s in snaps], label=f'{label}, $T_\\parallel$')
        ax[3].plot(t, [np.mean(s['t_perp']) / 1e6 for s in snaps], ls='--', color=l.get_color(),
                   label=f'{label}, $T_\\perp$')
        ax[4].semilogy(t, [s['blocks'].sum() for s in snaps], label=label)
        if orders[label].size:
            ax[5].plot(*orders[label], label=label)
    ax[0].set(title=r'$\langle \delta B_y^2 + \delta B_z^2 \rangle$', ylabel='nT$^2$')
    ax[1].set(title=r'$\langle |E|^2 \rangle$', ylabel='V$^2$/m$^2$')
    ax[2].set(title='total mass, relative change', ylabel=r'$M/M_0 - 1$')
    ax[3].set(title=r'mean temperature ($B_0 \parallel x$)', ylabel='MK')
    ax[4].set(title='velocity blocks, all cells', ylabel='blocks')
    ax[5].set(title='Hermite roundtrip: mean order over cells', ylabel='order')
    for a in ax:
        a.set_xlabel('t [s]')
        a.legend(fontsize=8)
    return fig


def fig_error_growth(series, ref=REF):
    """Difference of every run from `ref` per bulk file (file i of both runs, nearly the same t)."""
    signed = (('Vx', lambda s: s['v'][:, 0]), ('By', lambda s: s['b'][:, 1]))
    positive = ((r'$\rho$', lambda s: s['rho']), (r'$T_\parallel$', lambda s: s['t_par']),
                (r'$T_\perp$', lambda s: s['t_perp']))
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    ax = ax.ravel()
    base = series[ref]
    for label, snaps in series.items():
        if label == ref:
            continue
        pairs = list(zip(snaps, base))                       # file i of the run with file i of ref
        t = [s['t'] for s, _ in pairs]
        for j, (name, get) in enumerate(positive):
            ax[j].semilogy(t, [np.linalg.norm(get(s) - get(r)) / np.linalg.norm(get(r)) for s, r in pairs], label=label)
        for j, (name, get) in enumerate(signed):
            scale = max(np.linalg.norm(get(r)) for r in base)
            ax[3 + j].semilogy(t, [np.linalg.norm(get(s) - get(r)) / scale for s, r in pairs], label=label)
        ax[5].plot(t, [s['blocks'].sum() / r['blocks'].sum() - 1 for s, r in pairs], label=label)
    for j, (name, _) in enumerate(positive):
        ax[j].set(title=f'{name}: relative L2 difference from {ref}')
    for j, (name, _) in enumerate(signed):
        ax[3 + j].set(title=f'{name}: L2 difference from {ref} / max$_t$ L2 norm of {ref}')
    ax[5].set(title=f'velocity blocks, all cells: relative change from {ref}')
    for a in ax:
        a.set_xlabel('t [s]')
        a.legend(fontsize=8)
    return fig


def fig_xt(series):
    quantities = (('By [nT]', lambda s: s['b'][:, 1] * 1e9, 'RdBu_r'),
                  (r'$\rho$ [cm$^{-3}$]', lambda s: s['rho'] / 1e6, 'viridis'),
                  ('Vx [km/s]', lambda s: s['v'][:, 0] / 1e3, 'RdBu_r'))
    fig, ax = plt.subplots(len(series), 3, figsize=(15, 4 * len(series)), constrained_layout=True, squeeze=False)
    tmax = min(series[k][-1]['t'] for k in series)                   # common time range
    for col, (name, get, cmap) in enumerate(quantities):
        common = {k: [s for s in snaps if s['t'] <= tmax] for k, snaps in series.items()}   # colour range from these
        maps = {k: np.array([get(s) for s in snaps]) for k, snaps in common.items()}
        lim = max(np.abs(m).max() for m in maps.values())
        vmin, vmax = (-lim, lim) if cmap == 'RdBu_r' else (min(m.min() for m in maps.values()),
                                                           max(m.max() for m in maps.values()))
        for row, (label, snaps) in enumerate(common.items()):
            a = ax[row, col]
            x = snaps[0]['x'] / 1e3
            t = [s['t'] for s in snaps]
            im = a.pcolormesh(x, t, maps[label], cmap=cmap, vmin=vmin, vmax=vmax, shading='nearest')
            a.set(title=f'{label}: {name}', xlabel='x [km]', ylabel='t [s]', ylim=(0, tmax))
        fig.colorbar(im, ax=list(ax[:, col]), location='bottom', shrink=0.8)
    return fig


def fig_phase_space(runs, files, decades=6):
    fig, ax = plt.subplots(len(runs), len(files), figsize=(4 * len(files), 3.5 * len(runs)),
                           constrained_layout=True, squeeze=False, sharex=True, sharey=True)
    norm = None
    for row, (label, rundir) in enumerate(runs.items()):
        for col, i in enumerate(files):
            reader = pt.vlsvfile.VlsvReader(bulk_file(rundir, i))
            x, vx, fxv = phase_space(reader)
            if norm is None:                                       # first panel sets the colour range for all
                norm = LogNorm(fxv.max() * 10.0 ** -decades, fxv.max())
            a = ax[row, col]
            im = a.pcolormesh(x / 1e3, vx / 1e3, np.where(fxv > 0, fxv, np.nan).T, norm=norm, cmap='Spectral_r',
                              shading='nearest')
            a.set(title=f'{label}, t = {reader.read_parameter("time"):.1f} s', ylim=(-800, 800))
            if row == len(runs) - 1:
                a.set_xlabel('x [km]')
            if col == 0:
                a.set_ylabel('vx [km/s]')
    fig.colorbar(im, ax=ax.ravel().tolist(), label=r'$\int f\, dv_y dv_z$ [s m$^{-4}$]', shrink=0.8)
    return fig


def fig_vdf(runs, cellid, i):
    """1D cuts and projections of one cell in every run, via plot_routines.plot_tools."""
    cubes, labels = [], []
    for label, rundir in runs.items():
        reader = pt.vlsvfile.VlsvReader(bulk_file(rundir, i))
        vlim, vlen, dv = vt.get_vdf_parameters(reader)
        cubes.append(vt.build_cube(cellid, reader, vlim, vlen, dv).astype(np.float64))
        labels.append(f'{label}, t = {reader.read_parameter("time"):.1f} s')
    sp_th = vt.get_sparse_threshold(reader)
    return {'cuts_1D': plot_tools.vdf_figure(cubes, vlim, labels, dim=1, sp_th=sp_th),
            'projections': plot_tools.vdf_2d(cubes, vlim, labels, reduce='sum')}


def save(fig, name):
    out = os.path.join(PLOTDIR, name)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f'saved -> {out}')


def main():
    os.makedirs(PLOTDIR, exist_ok=True)
    n_common = min(len(bulk_files(d)) for d in RUNS.values())
    files = [i for i in FILES if i < n_common]
    print(f'{n_common} bulk files in every run; snapshots at files {files}, VDF of cell {CELL} at file {VDF_FILE}')

    series = {label: read_run(d) for label, d in RUNS.items()}
    orders = {label: hermite_orders(d) for label, d in RUNS.items()}
    save(fig_timeseries(series, orders), 'tsi_timeseries.png')
    save(fig_error_growth(series), 'tsi_error_growth.png')
    save(fig_xt(series), 'tsi_xt.png')
    save(fig_phase_space(RUNS, files), 'tsi_phase_space.png')
    if VDF_FILE < n_common:
        for name, fig in fig_vdf(RUNS, CELL, VDF_FILE).items():
            fig.suptitle(f'two-stream, cell {CELL}, bulk file {VDF_FILE}')
            save(fig, f'tsi_vdf_cell{CELL}_f{VDF_FILE}_{name}.png')


if __name__ == '__main__':
    main()
