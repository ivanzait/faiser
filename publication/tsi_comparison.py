"""Two-stream (counter-streaming proton beams along B): VDFs of the original run and of the Cesaro+rescale Hermite
round-trip run at a few times.

    python3 publication/tsi_comparison.py [--files 1 30 60] [--cell 64]

On turso: `module load Python/3.12.16` and use the installed analysator package (`import analysator`).
The time series, error growth, x-t maps, phase space and the earlier VDF figures are in tsi_comparison_experiments.py.

The round-trip run replaces every VDF by its Hermite round trip (forward transform with max order 80 and tolerance
0.003, hybrid reconstruction rescaled to the stored density; vlasiator_hermite hermite_cesaro f02fbd7d) on the step
before each bulk write, so its bulk file i holds round-tripped VDFs. Bulk file 0 is the initial state, before any round
trip. File i of the two runs is at nearly, not exactly, the same t (dynamic dt): the actual t is shown.

One row per bulk file, spatial cell CELL:
  1  original: f on the vx-vy slice through the peak of the original VDF, log scale from the sparsity threshold sp_th
     to the maximum of the original on the slice, so the coloured region is what lies above sp_th
  2  Cesaro+rescale round trip: the same slice and colour scale
  3  cut along vx through the peak of the original, both runs, sp_th dotted
Velocity window of a row: the stored extent (kept blocks, halo included) of both VDFs on the slice.
Output: PLOTDIR/tsi_vdf_recon.png and .pdf.

Fields and growth rate (every bulk file of both runs; B0 is along x, so By, Bz are the perturbation):
  1  <dB_perp^2> = <By^2 + Bz^2> (box mean) vs t, log, with the exponential fitted over the fit window
  2  <|E|^2>, idem
  3  <|dV|^2> = <|V - <V>|^2>
  4  local growth rate gamma(t) = 1/2 d ln<dB_perp^2>/dt, fit window shaded
  5  profile error of B_perp = (By, Bz) and of E in %: ||X_rec - X_orig|| / ||X_orig|| over x at each bulk file
  6  the same for rho, V, T_par, T_perp
gamma = half the least-squares slope of ln<dB_perp^2> (or ln<|E|^2>) over the fit window: from the minimum of
<dB_perp^2> of the original (after the initial transient) to the first file where it reaches 1 % of its peak; the same
files for both runs, each with its own t. File i of the two runs can be up to ~0.1 s apart; in the exponential phase
this alone gives a profile error of order gamma * dt. Output: PLOTDIR/tsi_fields.png and .pdf.
"""
import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import analysator as pt
from tools import vdf_tools as vt
from tsi_comparison_experiments import read_run
plt.rcParams['text.usetex'] = False

RUNDIR  = '/home/ivanzait/proj/RUNS'
RUNS    = {'original': f'{RUNDIR}/TSI/two_stream_original',                  # label -> run directory; first = reference
           'Cesaro+rescale round trip': f'{RUNDIR}/TSI/two_stream_hermite_rescale'}
FILES   = [1, 30, 60]   # bulk files, one row each
CELL    = 64            # spatial cell id
LINEAR_END = 0.01       # fit window ends where <dB_perp^2> first reaches this fraction of its peak
PLOTDIR = os.path.join(os.path.dirname(__file__), '..', 'plots', 'publication')


def load(rundir, i, cellid):
    """Dense VDF of one cell of bulk file i with its velocity mesh, sp_th and t."""
    reader = pt.vlsvfile.VlsvReader(os.path.join(rundir, f'bulk.{i:07d}.vlsv'))
    vlim, vlen, dv = vt.get_vdf_parameters(reader)
    cube = vt.build_cube(cellid, reader, vlim, vlen, dv).astype(np.float64)
    return dict(cube=cube, v=vt.velocity_axis(vlim, vlen, dv) / 1e3, dv=dv, sp_th=vt.get_sparse_threshold(reader),
                t=float(reader.read_parameter('time')))


def window(slices, v):
    """(vx range, vy range) [km/s] of the stored cells (f != 0) of all slices, half a cell outside the outer cells."""
    stored = np.any([s != 0 for s in slices], axis=0)
    iy, ix = np.nonzero(stored)
    half = 0.5 * (v[1] - v[0])
    return (v[ix.min()] - half, v[ix.max()] + half), (v[iy.min()] - half, v[iy.max()] + half)


def figure(rows, cellid):
    labels = list(RUNS)
    fig, ax = plt.subplots(len(rows), 3, figsize=(16, 4.6 * len(rows)), constrained_layout=True, squeeze=False,
                           gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for r, (i, data) in enumerate(rows.items()):
        ref = data[labels[0]]
        v, sp_th = ref['v'], ref['sp_th']
        iz, iy, ix = np.unravel_index(np.argmax(ref['cube']), ref['cube'].shape)
        slices = [data[k]['cube'][iz] for k in labels]                        # f[iy, ix] at vz of the peak
        norm = LogNorm(sp_th, slices[0].max())
        cmap = plt.get_cmap('Spectral_r').copy()
        cmap.set_under('white')
        xlim, ylim = window(slices, v)
        for c, (k, s) in enumerate(zip(labels, slices)):
            a = ax[r, c]
            im = a.pcolormesh(v, v, np.where(s > 0, s, np.nan), norm=norm, cmap=cmap, shading='nearest')
            a.set(title=f'{k}, t = {data[k]["t"]:.2f} s', xlabel='vx [km/s]', ylabel='vy [km/s]', xlim=xlim,
                  ylim=ylim, aspect='equal')
        fig.colorbar(im, ax=ax[r, 1], label=r'f [s$^3$ m$^{-6}$]', extend='min')

        a = ax[r, 2]
        for k, style in zip(labels, (dict(color='k', lw=2.0), dict(color='C1', lw=1.4, ls='--'))):
            cut = data[k]['cube'][iz, iy, :]
            a.semilogy(v, np.where(cut > 0, cut, np.nan), label=k, **style)
        a.axhline(sp_th, color='k', ls=':', lw=1.0, label='sparsity threshold')
        a.set(title=f'cut along vx at (vy, vz) = ({v[iy]:.0f}, {v[iz]:.0f}) km/s', xlabel='vx [km/s]',
              ylabel=r'f [s$^3$ m$^{-6}$]', xlim=xlim)
        a.legend(fontsize=8, loc='upper right')
    fig.suptitle(f'two-stream, cell {cellid}: original vs Cesaro+rescale Hermite round trip')
    return fig


def field_series(snaps):
    """Box means vs t of one run: <dB_perp^2>, <|E|^2>, <|dV|^2>."""
    t = np.array([s['t'] for s in snaps])
    db2 = np.array([np.mean(s['b'][:, 1] ** 2 + s['b'][:, 2] ** 2) for s in snaps])
    e2 = np.array([np.mean(np.sum(s['e'] ** 2, axis=1)) for s in snaps])
    dv2 = np.array([np.mean(np.sum((s['v'] - s['v'].mean(axis=0)) ** 2, axis=1)) for s in snaps])
    return dict(t=t, db2=db2, e2=e2, dv2=dv2)


def fit_window(db2):
    """File indices (first, last) of the linear phase: minimum of db2 to the first file at LINEAR_END of its peak."""
    k0 = int(np.argmin(db2))
    k1 = k0 + int(np.argmax(db2[k0:] >= LINEAR_END * db2.max()))
    return k0, k1


def growth_rate(t, w, k0, k1):
    """(gamma, intercept) of w ~ exp(2 gamma t + b) fitted over files k0..k1."""
    slope, b = np.polyfit(t[k0:k1 + 1], np.log(w[k0:k1 + 1]), 1)
    return 0.5 * slope, b


def profile_errors(snaps, ref):
    """Relative L2 errors over x of each field, file i of the run against file i of ref."""
    pairs = list(zip(snaps, ref))
    get = {'B_perp': lambda s: s['b'][:, 1:], 'E': lambda s: s['e'], 'rho': lambda s: s['rho'], 'V': lambda s: s['v'],
           'T_par': lambda s: s['t_par'], 'T_perp': lambda s: s['t_perp']}
    return {k: np.array([np.linalg.norm(f(s) - f(r)) / np.linalg.norm(f(r)) for s, r in pairs]) for k, f in get.items()}


def fields_figure(series, err, k0, k1, gammas):
    labels = list(series)
    styles = (dict(color='k', lw=2.0), dict(color='C1', lw=1.4, ls='--'))
    fig, ax = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    ax = ax.ravel()
    t0, t1 = series[labels[0]]['t'][[k0, k1]]
    for k, st in zip(labels, styles):
        f = series[k]
        for j, (name, w) in enumerate((('db2', f['db2']), ('e2', f['e2']), ('dv2', f['dv2']))):
            ax[j].semilogy(f['t'], w, label=k + (f', $\\gamma$ = {gammas[k][name]:.4f} s$^{{-1}}$'
                                                 if name in gammas[k] else ''), **st)
            if name in gammas[k]:
                g, b = gammas[k][name + '_fit']
                tt = f['t'][k0:k1 + 1]
                ax[j].semilogy(tt, np.exp(2 * g * tt + b), color=st['color'], lw=0.8, ls=':')
        gl = 0.5 * np.gradient(np.log(f['db2']), f['t'])
        ax[3].plot(f['t'], gl, label=k, **st)
        lo, hi = gl[k0:].min(), gl[k0:].max()                       # before k0: the initial transient, off scale
        ax[3].set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    t = series[labels[0]]['t'][:len(next(iter(err.values())))]
    for name, c in (('B_perp', 'C0'), ('E', 'C3')):
        ax[4].semilogy(t, 100 * err[name], color=c, label=name.replace('_perp', r'$_\perp$'))
    for name, c in (('rho', 'C0'), ('V', 'C2'), ('T_par', 'C3'), ('T_perp', 'C4')):
        ax[5].semilogy(t, 100 * err[name], color=c,
                       label={'rho': r'$\rho$', 'V': 'V', 'T_par': r'$T_\parallel$', 'T_perp': r'$T_\perp$'}[name])
    for a in ax[:4]:
        a.axvspan(t0, t1, color='0.9', zorder=0)
    rel = gammas[labels[1]]['db2'] / gammas[labels[0]]['db2'] - 1
    ax[0].set(title=r'$\langle \delta B_\perp^2 \rangle = \langle B_y^2 + B_z^2 \rangle$' +
              f'  ($\\gamma$ differs by {100 * rel:+.2f} %)', ylabel='T$^2$')
    ax[1].set(title=r'$\langle |E|^2 \rangle$', ylabel='V$^2$ m$^{-2}$')
    ax[2].set(title=r'$\langle |V - \langle V \rangle|^2 \rangle$', ylabel='m$^2$ s$^{-2}$')
    ax[3].set(title=r'local growth rate $\frac{1}{2}\, d \ln \langle \delta B_\perp^2 \rangle / dt$', ylabel='s$^{-1}$')
    ax[4].set(title=r'field profile error $\|X_{rec} - X_{orig}\| / \|X_{orig}\|$', ylabel='%')
    ax[5].set(title=r'moment profile error $\|X_{rec} - X_{orig}\| / \|X_{orig}\|$', ylabel='%')
    for a in ax:
        a.set_xlabel('t [s]')
        a.legend(fontsize=8)
    fig.suptitle(f'two-stream: original vs Cesaro+rescale Hermite round trip (shaded: fit window, '
                 f'{t0:.1f}-{t1:.1f} s)')
    return fig


def fields(out_dir):
    labels = list(RUNS)
    snaps = {k: read_run(d) for k, d in RUNS.items()}
    n = min(len(s) for s in snaps.values())
    series = {k: field_series(s[:n]) for k, s in snaps.items()}
    k0, k1 = fit_window(series[labels[0]]['db2'])
    gammas = {}
    for k, f in series.items():
        gammas[k] = {}
        for name in ('db2', 'e2'):
            g, b = growth_rate(f['t'], f[name], k0, k1)
            gammas[k][name], gammas[k][name + '_fit'] = g, (g, b)
    err = profile_errors(snaps[labels[1]][:n], snaps[labels[0]][:n])
    dt = np.abs(series[labels[1]]['t'] - series[labels[0]]['t'])
    print(f'\n{n} bulk files; fit window files {k0}-{k1} (t = {series[labels[0]]["t"][k0]:.2f}-'
          f'{series[labels[0]]["t"][k1]:.2f} s); largest time offset between the runs {dt.max():.3f} s')
    for name, what in (('db2', '<dB_perp^2>'), ('e2', '<|E|^2>')):
        g0, g1 = gammas[labels[0]][name], gammas[labels[1]][name]
        print(f'gamma from {what:12s}: {labels[0]} {g0:.5f} 1/s, {labels[1]} {g1:.5f} 1/s, '
              f'difference {100 * (g1 / g0 - 1):+.2f} %')
    for i in range(0, n, 10):
        print(f'file {i:3d} t = {series[labels[0]]["t"][i]:5.1f} s  ' +
              '  '.join(f'{k} {100 * v[i]:.3g} %' for k, v in err.items()))
    fig = fields_figure(series, err, k0, k1, gammas)
    for ext in ('png', 'pdf'):
        out = os.path.join(out_dir, f'tsi_fields.{ext}')
        fig.savefig(out, dpi=150)
        print(f'saved -> {out}')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--files', type=int, nargs='+', default=FILES)
    p.add_argument('--cell', type=int, default=CELL)
    args = p.parse_args()

    rows = {i: {k: load(d, i, args.cell) for k, d in RUNS.items()} for i in args.files}
    for i, data in rows.items():
        for k, d in data.items():
            n = d['cube'].sum() * d['dv'] ** 3
            print(f'file {i:3d} {k:26s} t = {d["t"]:6.2f} s  n = {n / 1e6:.6f} cm^-3  '
                  f'f_max = {d["cube"].max():.3e}  stored cells = {(d["cube"] != 0).sum()}')
    os.makedirs(PLOTDIR, exist_ok=True)
    fig = figure(rows, args.cell)
    for ext in ('png', 'pdf'):
        out = os.path.join(PLOTDIR, f'tsi_vdf_recon.{ext}')
        fig.savefig(out, dpi=150)
        print(f'saved -> {out}')
    plt.close(fig)
    fields(PLOTDIR)


if __name__ == '__main__':
    main()
