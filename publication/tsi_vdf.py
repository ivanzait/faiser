"""tsi_vdf: two-stream VDFs at the box centre at t = 1, 25 and 50 s, original run vs the N = 42 Riesz round trip.

    python3 publication/tsi_vdf.py

On turso: `module load Python/3.12.16` and use the installed analysator package.

Runs (same cfg, two_stream_original.cfg: counter-streaming proton beams along B0 = Bx, 256 cells in x):
  original           no compression
  round trip N = 42  every VDF replaced by its Hermite round trip on the step before each bulk write (forward transform
                     with max order 42 and tolerance 0.005; hybrid reconstruction with the Riesz order from the last two
                     shells, rescaled to the stored density); its bulk file i holds round-tripped VDFs, file 0 is the
                     initial state before any round trip
File i of the two runs is at nearly, not exactly, the same t (dynamic dt): each panel shows its own t.

One row per bulk file (FILES). The slices and the cut go through the peak of the original VDF at that file.
  columns 1, 2  f of each run on the vx-vy slice (the same vz plane in both runs), log colour scale from the sparsity
                threshold to the largest f of the original over all files (one colour bar); white = below the threshold
                or not stored
  column 3      f(vx) of both runs along the line through the peak (its vy and vz), sparsity threshold dotted; the same
                f range in every row
Velocity window: the stored extent of all slices, the same in every panel.
Prints per panel: t, density and number of stored velocity cells.
Output: PLOTDIR/tsi_vdf.png and .pdf.
"""
import numpy as np
from common import PAGE, load, window, letter, save
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from tsi_common import TSI, CELL, F_LABEL, peak_index, draw_slice

RUNS = {'original': f'{TSI}/two_stream_original',                        # run label -> run directory
        'round trip N = 42': f'{TSI}/two_stream_riesz_N42'}              # the first run is the reference
FILES = [1, 25, 50]   # bulk files, one row each (one file per second of simulated time)
LINE_STYLES = (dict(color='k', lw=1.2), dict(color='C1', lw=1.0, ls='--'))   # cuts of the first and second run


def read_vdfs():
    """vdfs[file][run label] = the VDF of CELL in that bulk file (dict from common.load: cube, v, dv, sp_th, t)."""
    vdfs = {}
    for i in FILES:
        vdfs[i] = {}
        for label, rundir in RUNS.items():
            vdfs[i][label] = load(rundir, i, CELL)
    return vdfs


def peak_slices(vdfs):
    """slices[file][run label] = f[vy, vx] on the vz plane through the peak of the original VDF at that file."""
    reference = list(RUNS)[0]
    slices = {}
    for i in FILES:
        iz, _, _ = peak_index(vdfs[i][reference]['cube'])
        slices[i] = {label: vdf['cube'][iz] for label, vdf in vdfs[i].items()}
    return slices


def colour_scale(vdfs):
    """Log scale from the sparsity threshold to the largest f of the original over all files."""
    reference = list(RUNS)[0]
    sp_th = vdfs[FILES[0]][reference]['sp_th']
    f_max = max(vdfs[i][reference]['cube'].max() for i in FILES)
    return LogNorm(vmin=sp_th, vmax=f_max)


def draw_cut(ax, v, vdfs_at_file, iy, iz):
    """f(vx) of every run along the line (vy, vz) = (v[iy], v[iz]), and the sparsity threshold; cells that are not
    stored (f = 0) are left out of the log plot."""
    for (label, vdf), style in zip(vdfs_at_file.items(), LINE_STYLES):
        cut = vdf['cube'][iz, iy, :]
        ax.plot(v, np.where(cut > 0, cut, np.nan), label=label, **style)
    sp_th = vdfs_at_file[list(RUNS)[0]]['sp_th']
    ax.axhline(sp_th, color='k', ls=':', lw=0.8, label='sparsity threshold')
    ax.set_yscale('log')


def figure(vdfs):
    labels = list(RUNS)
    v = vdfs[FILES[0]][labels[0]]['v']                                   # velocity axis [km/s], the same in all files
    slices = peak_slices(vdfs)
    norm = colour_scale(vdfs)
    all_slices = [slices[i][label] for i in FILES for label in labels]
    xlim, ylim = window(all_slices, v)

    n_cols = len(labels) + 1                                             # one slice per run, then the cut
    fig, axes = plt.subplots(len(FILES), n_cols, figsize=(PAGE, 5.2), sharex=True, sharey='col',
                             constrained_layout=True, squeeze=False, gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    for row, i in enumerate(FILES):
        for col, label in enumerate(labels):
            ax = axes[row, col]
            image = draw_slice(ax, v, slices[i][label], norm)
            t = vdfs[i][label]['t']
            if row == 0:
                ax.set_title(f'{label}\n$t$ = {t:.1f} s')
            else:
                ax.set_title(f'$t$ = {t:.1f} s')
            ax.set(xlim=xlim, ylim=ylim, aspect='equal')
            if col > 0:
                ax.tick_params(labelleft=False)                          # same vy axis as the first column

        iz, iy, _ = peak_index(vdfs[i][labels[0]]['cube'])
        cut_ax = axes[row, -1]
        draw_cut(cut_ax, v, vdfs[i], iy, iz)
        cut_ax.set(ylim=(0.1 * norm.vmin, 3 * norm.vmax), ylabel=F_LABEL)
        if row == 0:
            cut_ax.set_title('cut along $v_x$\nthrough the peak')
            cut_ax.legend(loc='lower center', frameon=False)

        for col in range(n_cols):
            letter(axes[row, col], row * n_cols + col)

    for ax in axes[-1, :]:
        ax.set_xlabel('$v_x$ [km/s]')
    for ax in axes[:, 0]:
        ax.set_ylabel('$v_y$ [km/s]')
    fig.colorbar(image, ax=axes[:, :len(labels)], label=F_LABEL, extend='min')   # between the slices and the cuts
    return fig


def print_summary(vdfs):
    for i in FILES:
        for label, vdf in vdfs[i].items():
            density = vdf['cube'].sum() * vdf['dv'] ** 3
            stored = np.count_nonzero(vdf['cube'])
            print(f'file {i:2d}  {label:18s}  t = {vdf["t"]:5.2f} s  n = {density / 1e6:.6f} cm^-3  '
                  f'stored cells = {stored}')


def main():
    vdfs = read_vdfs()
    print_summary(vdfs)
    save(figure(vdfs), 'tsi_vdf')


if __name__ == '__main__':
    main()
