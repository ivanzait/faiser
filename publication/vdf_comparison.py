"""VDF of one spatial cell, baseline run vs Hermite roundtrip run: 2D projection and three 1D cuts.

    python3 publication/vdf_comparison.py [bulk file index] [cell id]

On turso: `module load Python/3.12.16` (the installed analysator package; ~/analysator is too old for matplotlib).

One row per run: column 1 is f integrated over vz on the vx-vy plane, columns 2-4 are 1D cuts along vx, vy, vz
through the peak of the baseline VDF (for the two beams along x the vx cut crosses both beams, the vy and vz cuts
cross the beam with the peak). The same velocity cell is used in every run, so the cuts compare like with like.
Rows after the first also show the baseline in grey. The cuts are |f| on a log scale with sp_th dotted.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import analysator as pt
from tools import vdf_tools as vt
plt.rcParams['text.usetex'] = False

RUNDIR   = '/home/ivanzait/proj/RUNS'
RUNS     = {'baseline':   f'{RUNDIR}/TSI/two_stream_original',          # first run = the reference
            'round trip': f'{RUNDIR}/TSI/two_stream_hermite_roundtrip'}
FILE     = 4         # bulk file index
CELL     = 32        # spatial cell id
VLIM_KM  = 600       # plotted velocity range [km/s]
DECADES  = 10        # colour range of the 2D panels below the baseline peak
PLOTDIR  = os.path.join(os.path.dirname(__file__), '..', 'plots', 'publication')


def load(rundir, i, cellid):
    """(cube in m/s mesh, vlim, dv, sp_th, t, x) for one cell of bulk file i."""
    reader = pt.vlsvfile.VlsvReader(os.path.join(rundir, f'bulk.{i:07d}.vlsv'))
    vlim, vlen, dv = vt.get_vdf_parameters(reader)
    cube = vt.build_cube(cellid, reader, vlim, vlen, dv).astype(np.float64)
    return dict(cube=cube, vlim=vlim, dv=dv, sp_th=vt.get_sparse_threshold(reader),
                t=float(reader.read_parameter('time')), x=reader.get_cell_coordinates(cellid)[0])


def cuts(cube, peak):
    """Cuts along vx, vy, vz through the velocity cell `peak` = (iz, iy, ix)."""
    iz, iy, ix = peak
    return cube[iz, iy, :], cube[iz, :, ix], cube[:, iy, ix]


def figure(data, cellid, i):
    ref = data[next(iter(data))]
    v = vt.velocity_axis(ref['vlim'], ref['cube'].shape[0], ref['dv']) / 1e3          # km/s
    peak = np.unravel_index(np.argmax(ref['cube']), ref['cube'].shape)
    proj_ref = ref['cube'].sum(axis=0) * ref['dv']                                    # int f dvz on (vy, vx)
    norm = LogNorm(proj_ref.max() * 10.0 ** -DECADES, proj_ref.max())
    ref_cuts = cuts(np.abs(ref['cube']), peak)
    f_max = max(c.max() for c in ref_cuts)
    names = ('vx', 'vy', 'vz')
    other = {'vx': 'vy, vz', 'vy': 'vx, vz', 'vz': 'vx, vy'}
    at = {'vx': (peak[1], peak[0]), 'vy': (peak[2], peak[0]), 'vz': (peak[2], peak[1])}

    fig, ax = plt.subplots(len(data), 4, figsize=(20, 4.6 * len(data)), constrained_layout=True, squeeze=False,
                           gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1]))
    for row, (label, d) in enumerate(data.items()):
        proj = d['cube'].sum(axis=0) * d['dv']
        a = ax[row, 0]
        im = a.pcolormesh(v, v, np.where(proj > 0, proj, np.nan), norm=norm, cmap='Spectral_r', shading='nearest')
        a.set(title=f'{label}: cell {cellid} at x = {d["x"] / 1e3:.0f} km, t = {d["t"]:.2f} s',
              xlabel='vx [km/s]', ylabel='vy [km/s]', xlim=(-VLIM_KM, VLIM_KM), ylim=(-VLIM_KM, VLIM_KM),
              aspect='equal')
        for col, (name, c) in enumerate(zip(names, cuts(np.abs(d['cube']), peak)), start=1):
            a = ax[row, col]
            if row > 0:
                a.semilogy(v, ref_cuts[col - 1], color='0.6', lw=2.5, label=next(iter(data)))
            a.semilogy(v, c, color='C0', lw=1.2, label=label)
            a.axhline(d['sp_th'], color='k', ls=':', lw=0.8, label='sp_th')
            vals = ', '.join(f'{v[k]:.0f}' for k in at[name])
            a.set(title=f'{label}: cut along {name} at ({other[name]}) = ({vals}) km/s', xlabel=f'{name} [km/s]',
                  xlim=(-VLIM_KM, VLIM_KM), ylim=(d['sp_th'] * 1e-6, f_max * 5))
            if col == 1:
                a.set_ylabel('|f| [s$^3$ m$^{-6}$]')
            a.legend(fontsize=8, loc='upper right')
    fig.colorbar(im, ax=list(ax[:, 0]), location='bottom', shrink=0.8, label=r'$\int f\, dv_z$ [s$^2$ m$^{-5}$]')
    fig.suptitle(f'two-stream, bulk.{i:07d}: grey = {next(iter(data))} in the rows below it')
    return fig


def main(i=FILE, cellid=CELL):
    data = {label: load(d, i, cellid) for label, d in RUNS.items()}
    for label, d in data.items():
        n = d['cube'].sum() * d['dv'] ** 3
        print(f'{label:12s} t = {d["t"]:.3f} s  n = {n / 1e6:.5f} cm^-3  stored cells = {(d["cube"] != 0).sum()}')
    os.makedirs(PLOTDIR, exist_ok=True)
    out = os.path.join(PLOTDIR, f'vdf_comparison_f{i}_cell{cellid}.png')
    fig = figure(data, cellid, i)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f'saved -> {out}')


if __name__ == '__main__':
    args = [int(a) for a in sys.argv[1:3]]
    main(*args)
