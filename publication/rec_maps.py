"""rec_maps: reconnection maps of rho, Vx and Ez, original vs round trip and their difference, at one bulk file.

    python3 publication/rec_maps.py [--file 45]

On turso: `module load Python/3.12.16` and use the installed analysator package. Runs and geometry: rec_common.py.

Rows rho, Vx, Ez; columns original, round trip, difference (relative L2 error in the panel); field lines (contours of
A, the same values in every panel) of the run shown, of the original on the differences.
Output: PLOTDIR/rec_maps.png and .pdf.
"""
import argparse
import numpy as np
from common import PAGE, letter, save
import matplotlib.pyplot as plt
from rec_common import RUNS, FILE, read_fields, sheet, field_lines


def maps_figure(fo, fr):
    labels = list(RUNS)
    rows = ((r'$\rho$ [cm$^{-3}$]', lambda s: s['rho'] / 1e6, 'viridis'),
            ('$V_x$ [km/s]', lambda s: s['V'][..., 0] / 1e3, 'RdBu_r'),
            (r'$E_z$ [$\mu$V/m]', lambda s: s['E'][..., 2] * 1e6, 'RdBu_r'))
    fig, ax = plt.subplots(3, 3, figsize=(PAGE, 4.4), sharex=True, sharey=True, constrained_layout=True)
    a0 = sheet(fo)[0]
    levels = np.linspace(a0.min(), a0.max(), 16)[1:-1]                    # the same field-line values in every panel
    for r, (label, get, cmap) in enumerate(rows):
        a, b = get(fo), get(fr)
        lo, hi = (a.min(), a.max()) if cmap == 'viridis' else (-np.abs(a).max(), np.abs(a).max())
        for c, (q, f) in enumerate(((a, fo), (b, fr))):
            im = ax[r, c].imshow(q, origin='lower', extent=fo['extent'], cmap=cmap, vmin=lo, vmax=hi)
            field_lines(ax[r, c], f, 'w' if cmap == 'viridis' else 'k', levels)
        fig.colorbar(im, ax=ax[r, 1], label=label, shrink=0.9)
        diff = b - a
        md = np.abs(diff).max()
        im = ax[r, 2].imshow(diff, origin='lower', extent=fo['extent'], cmap='RdBu_r', vmin=-md, vmax=md)
        field_lines(ax[r, 2], fo, 'k', levels)
        ax[r, 2].text(0.97, 0.93, f'{100 * np.linalg.norm(diff) / np.linalg.norm(a):.1f} %', transform=ax[r, 2].transAxes,
                      ha='right', va='top', fontsize=7, bbox=dict(fc='w', ec='none', alpha=0.8, pad=1.0))
        fig.colorbar(im, ax=ax[r, 2], label=r'$\Delta$' + label, shrink=0.9)
    for c, (title, f) in enumerate(((labels[0], fo), (labels[1], fr), ('difference', None))):
        ax[0, c].set_title(f'{title}, $t$ = {f["t"]:.1f} s' if f else title)
    for i, a in enumerate(ax.ravel()):
        letter(a, i)
    for a in ax[:, 0]:
        a.set_ylabel('$z$ [km]')
    for a in ax[-1]:
        a.set_xlabel('$x$ [km]')
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--file', type=int, default=FILE)
    args = p.parse_args()
    fo, fr = (read_fields(d, args.file) for d in RUNS.values())
    save(maps_figure(fo, fr), 'rec_maps')


if __name__ == '__main__':
    main()
