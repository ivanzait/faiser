"""rec_vdf_recon: reconnection VDFs at characteristic locations, original vs round trip, at one bulk file.

    python3 publication/rec_vdf_recon.py [--file 45]

On turso: `module load Python/3.12.16` and use the installed analysator package. Runs and geometry: rec_common.py.

On top, Vx of the original with contours of A and the three cells; one row per cell
  inflow   at the X-point's x, halfway between the sheet centre and the top of the box
  X-point  sheet-centre cell at the minimum of A
  jet      sheet-centre cell between the X-point and the O-point on the +x side, downstream of the largest |Vx|, where
           |Vx| has dropped to JET_FRACTION of that maximum
  (cells chosen in the original; the round trip is shown in the same cells)
  columns: 1  original: f on the vx-vz slice through the peak of the original VDF, log scale from the sparsity
              threshold sp_th to the maximum of the original on the slice
           2  round trip: the same slice and colour scale
           3, 4  cuts along vx and along vz through the peak of the original, both runs, sp_th dotted
  Velocity window of a row: the stored extent of both VDFs on the slice.
Prints per cell: position, t, density, f_max and stored cells of both runs, and the moment errors of the round trip.
Output: PLOTDIR/rec_vdf_recon.png and .pdf.
"""
import argparse
import numpy as np
from common import PAGE, load, window, letter, save
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
from rec_common import RUNS, FILE, STYLES, read_fields, locations, centres, field_lines, moment_errors


def vdf_figure(f, locs, data):
    labels = list(RUNS)
    n = len(locs)
    fig = plt.figure(figsize=(PAGE, 2.1 + 1.85 * n), constrained_layout=True)
    gs = fig.add_gridspec(n + 1, 4, height_ratios=[1.15] + [1] * n, width_ratios=[1.5, 1.5, 1, 1])
    fdist = r'$f$ [s$^3$ m$^{-6}$]'

    m = fig.add_subplot(gs[0, 0:2])
    vx = f['V'][..., 0] / 1e3
    lim = np.abs(vx).max()
    im = m.imshow(vx, origin='lower', extent=f['extent'], cmap='RdBu_r', vmin=-lim, vmax=lim)
    field_lines(m, f)
    for name, rc in locs.items():
        x, z = centres(f, rc)
        m.plot(x, z, 'o', mfc='none', mec='k', mew=1.0, ms=5)
        m.annotate(name, (x, z), xytext=(4, 4), textcoords='offset points', fontsize=7)
    m.set(title=f'original, $t$ = {f["t"]:.1f} s', xlabel='$x$ [km]', ylabel='$z$ [km]', aspect='equal')
    letter(m, 0)
    fig.colorbar(im, ax=m, label='$V_x$ [km/s]', shrink=0.9)

    cmap = plt.get_cmap('Spectral_r').copy()
    cmap.set_under('white')
    pairs = []                                                             # (original, round trip) slice axes per row
    for r, (name, d) in enumerate(data.items()):
        ref = d[labels[0]]
        v, sp_th = ref['v'], ref['sp_th']
        iz, iy, ix = np.unravel_index(np.argmax(ref['cube']), ref['cube'].shape)
        slices = [d[k]['cube'][:, iy, :] for k in labels]                     # f[iz, ix] at vy of the peak
        norm = LogNorm(sp_th, slices[0].max())
        xlim, zlim = window(slices, v)
        pairs.append([])
        for c, (k, s) in enumerate(zip(labels, slices)):
            a = fig.add_subplot(gs[r + 1, c])
            pairs[-1].append(a)
            im = a.pcolormesh(v, v, np.where(s > 0, s, np.nan), norm=norm, cmap=cmap, shading='nearest',
                              rasterized=True)
            a.set(title=f'({"abcdefgh"[r + 1]}) {name}, {k}' if c == 0 else k, xlabel='$v_x$ [km/s]', xlim=xlim,
                  ylim=zlim, aspect='equal', ylabel='$v_z$ [km/s]' if c == 0 else '')
            a.tick_params(labelleft=c == 0)                                 # same vz window as the original
        dn, dv, dt = moment_errors(d, labels)
        text = f'$\\Delta n/n$ = {dn:+.2f} %\n$|\\Delta V|$ = {dv:.2f} km/s\n$\\Delta T/T$ = {dt:+.2f} %'
        a.text(0.03, 0.97, text.replace('-', '−'),                       # typographic minus
               transform=a.transAxes, ha='left', va='top', fontsize=6, linespacing=1.3,
               bbox=dict(boxstyle='square,pad=0.2', fc='white', ec='none', alpha=0.75))
        cb = fig.colorbar(im, ax=a, label=fdist, extend='min')
        cb.locator = LogLocator(numticks=5)
        cb.update_ticks()
        for c, (axis, lo_hi) in enumerate(((2, xlim), (0, zlim))):
            a = fig.add_subplot(gs[r + 1, 2 + c])
            for k, style in zip(labels, STYLES):
                cube = d[k]['cube']
                cut = cube[iz, iy, :] if axis == 2 else cube[:, iy, ix]
                a.semilogy(v, np.where(cut > 0, cut, np.nan), label=k, **style)
            a.axhline(sp_th, color='k', ls=':', lw=0.8, label='sparsity threshold')
            a.set(title='cut along ' + ('$v_x$' if axis == 2 else '$v_z$'), xlim=lo_hi,
                  xlabel=('$v_x$' if axis == 2 else '$v_z$') + ' [km/s]', ylabel='$f$' if c == 0 else '',
                  ylim=(sp_th * 1e-3, 3 * ref['cube'].max()))
            a.yaxis.set_major_locator(LogLocator(numticks=5))
            a.tick_params(labelleft=c == 0)                                 # same f range as the cut along vx
    key = fig.add_subplot(gs[0, 2:4])                                      # legend of the cuts, above them
    key.axis('off')
    key.legend(handles=[Line2D([], [], label=k, **st) for k, st in zip(labels, STYLES)]
               + [Line2D([], [], color='k', ls=':', lw=0.8, label='sparsity threshold')],
               loc='center', frameon=False, handlelength=2.2)
    fill_cells(fig, pairs)
    return fig


def fill_cells(fig, pairs, passes=2):
    """Widen the velocity window of each slice pair (same window on both) to the shape of its grid cell, so that the
    equal-aspect panels fill the cell instead of shrinking; repeated since new tick labels move the cells slightly."""
    width, height = fig.get_size_inches()
    for _ in range(passes):
        fig.canvas.draw()                                                  # constrained layout fixes the cells
        for pair in pairs:
            cell = pair[0].get_position(original=True)
            ratio = cell.height * height / (cell.width * width)            # cell height / width
            (x0, x1), (z0, z1) = pair[0].get_xlim(), pair[0].get_ylim()
            hx, hz = (x1 - x0) / 2, (z1 - z0) / 2
            hx, hz = max(hx, hz / ratio), max(hz, hx * ratio)
            xc, zc = (x0 + x1) / 2, (z0 + z1) / 2
            for a in pair:
                a.set(xlim=(xc - hx, xc + hx), ylim=(zc - hz, zc + hz))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--file', type=int, default=FILE)
    args = p.parse_args()
    labels = list(RUNS)
    fo = read_fields(RUNS[labels[0]], args.file)
    locs = locations(fo)
    data = {name: {k: load(d, args.file, int(fo['ids'][rc])) for k, d in RUNS.items()} for name, rc in locs.items()}
    for name, d in data.items():
        x, z = centres(fo, locs[name])
        for k, v in d.items():
            dens = v['cube'].sum() * v['dv'] ** 3
            print(f'{name:8s} cell {int(fo["ids"][locs[name]]):5d} ({x:6.0f}, {z:5.0f}) km  {k:26s} t = {v["t"]:7.2f} s'
                  f'  n = {dens / 1e6:.5f} cm^-3  f_max = {v["cube"].max():.3e}  stored cells = {(v["cube"] != 0).sum()}')
        dn, dv, dt = moment_errors(d, labels)
        print(f'{name:8s} round trip vs original: dn/n {dn:+.2f} %  |dV| {dv:.2f} km/s  dT/T {dt:+.2f} %')
    save(vdf_figure(fo, locs, data), 'rec_vdf_recon')


if __name__ == '__main__':
    main()
