"""tsi_final_state: final magnetic field profiles and VDF examples of the two-stream runs, original vs the Hermite
round-trip runs at max order 33, 42 and 80.

    python3 publication/tsi_final_state.py

On turso: `module load Python/3.12.16` and use the installed analysator package.

Runs (same cfg, two_stream_original.cfg: counter-streaming proton beams along B0 = Bx, 256 cells in x), one column each.
In a round-trip run every VDF is replaced by its Hermite round trip on the step before each bulk write (forward
transform, hybrid reconstruction rescaled to the stored density):
  original        no compression
  Riesz N = 33    max order 33, tolerance 0.005, Riesz order from the last two shells (1 to 3)
  Riesz N = 42    max order 42, idem
  Cesaro N = 80   max order 80, tolerance 0.003, Cesaro (Riesz order 1) contour; hermite_cesaro f02fbd7d
File i of the runs is at nearly, not exactly, the same t (dynamic dt): each VDF panel shows its own t.

Top row: By(x) and Bz(x) of every run at bulk file FINAL_FILE (B0 is along x, so By and Bz are the wave field).
Then one row per bulk file of VDF_FILES, one column per run: f of cell CELL on the vx-vy slice through the peak of the
original VDF at that file (the same vz plane in every run), log colour scale from the sparsity threshold to the
largest f of the original over these files (one colour bar); white = below the threshold or not stored. Velocity
window: the stored extent of all slices, the same in every panel.
Prints the relative L2 difference of By and Bz from the original at FINAL_FILE, and t, density and number of stored
velocity cells of every VDF panel.
Output: PLOTDIR/tsi_final_state.png and .pdf.
"""
import os
import numpy as np
from common import PAGE, window, letter, save
import analysator as pt
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from tsi_common import TSI, F_LABEL, read_vdf_row, draw_slice

RUNS = {'original': f'{TSI}/two_stream_original',                        # run label -> run directory
        'Riesz N = 33': f'{TSI}/two_stream_riesz_N33',                   # the first run is the reference
        'Riesz N = 42': f'{TSI}/two_stream_riesz_N42',
        'Cesàro N = 80': f'{TSI}/two_stream_hermite_rescale'}
LINE_STYLES = {'original': dict(color='k', lw=1.2),                      # as in tsi_growth_rate
               'Riesz N = 33': dict(color='C2', lw=1.0, ls='-.'),
               'Riesz N = 42': dict(color='C1', lw=1.0, ls='--'),
               'Cesàro N = 80': dict(color='C0', lw=1.0, ls='--')}
FINAL_FILE = 60        # bulk file of the B profiles (t = 60 s, the end of the runs)
VDF_FILES = [25, 60]   # bulk files of the VDF rows


def read_b_profile(rundir, i):
    """x [10^3 km], By and Bz [nT] on the field-solver grid, and t [s] of bulk file i of a run."""
    reader = pt.vlsvfile.VlsvReader(os.path.join(rundir, f'bulk.{i:07d}.vlsv'))
    b = np.asarray(reader.read_fsgrid_variable('fg_b')).reshape(-1, 3) * 1e9      # [nT], cells along x
    x_min, _, _, x_max, _, _ = reader.get_spatial_mesh_extent()
    dx = (x_max - x_min) / len(b)
    x = (x_min + (np.arange(len(b)) + 0.5) * dx) / 1e6                      # cell centres [10^3 km]
    return dict(x=x, by=b[:, 1], bz=b[:, 2], t=float(reader.read_parameter('time')))


def figure(profiles, vdf_rows):
    labels = list(RUNS)
    reference = labels[0]
    fig = plt.figure(figsize=(PAGE, 6.0), layout='constrained')
    b_fig, vdf_fig = fig.subfigures(2, 1, height_ratios=[2.1, 3.9])     # laid out independently

    # top: B profiles of all runs
    b_axes = list(b_fig.subplots(1, 2))
    for ax, component, name in zip(b_axes, ('by', 'bz'), ('$B_y$', '$B_z$')):
        for label in labels:
            profile = profiles[label]
            ax.plot(profile['x'], profile[component], label=label, **LINE_STYLES[label])
        x = profiles[reference]['x']
        ax.set(xlabel='$x$ [$10^3$ km]', ylabel=f'{name} [nT]', xlim=(x[0], x[-1]))
        ax.set_title(f'{name}, $t$ = {profiles[reference]["t"]:.0f} s')
    handles, names = b_axes[0].get_legend_handles_labels()
    b_fig.legend(handles, names, loc='outside upper center', ncol=len(labels), frameon=False)

    # bottom: VDF rows, one slice per run and file, one colour scale
    first = vdf_rows[VDF_FILES[0]][reference]
    v = first['v']                                                       # velocity axis [km/s], the same in all files
    f_max = max(vdf_rows[i][reference]['f_max'] for i in VDF_FILES)
    norm = LogNorm(vmin=first['sp_th'], vmax=f_max)
    all_slices = [vdf_rows[i][label]['slice'] for i in VDF_FILES for label in labels]
    xlim, ylim = window(all_slices, v)

    grid = vdf_fig.subplots(len(VDF_FILES), len(labels), squeeze=False)
    vdf_axes = list(grid.ravel())
    for row, i in enumerate(VDF_FILES):
        for col, label in enumerate(labels):
            ax = grid[row, col]
            vdf = vdf_rows[i][label]
            image = draw_slice(ax, v, vdf['slice'], norm)
            time = f'$t$ = {vdf["t"]:.1f} s'
            ax.set_title(f'{label}\n{time}' if row == 0 else time)
            ax.set(xlim=xlim, ylim=ylim, aspect='equal')
            if col == 0:
                ax.set_ylabel('$v_y$ [km/s]')
            else:
                ax.tick_params(labelleft=False)                          # same vy axis as the first column
            if row == len(VDF_FILES) - 1:
                ax.set_xlabel('$v_x$ [km/s]')
            else:
                ax.tick_params(labelbottom=False)                        # same vx axis as the last row
    vdf_fig.colorbar(image, ax=vdf_axes, label=F_LABEL, extend='min')

    for k, ax in enumerate(b_axes + vdf_axes):
        letter(ax, k)
    return fig


def print_summary(profiles, vdf_rows):
    reference = profiles[list(RUNS)[0]]
    print(f'B profiles at bulk file {FINAL_FILE}: relative L2 difference from the original')
    for label, profile in profiles.items():
        d_by = np.linalg.norm(profile['by'] - reference['by']) / np.linalg.norm(reference['by'])
        d_bz = np.linalg.norm(profile['bz'] - reference['bz']) / np.linalg.norm(reference['bz'])
        print(f'  {label:14s} t = {profile["t"]:6.2f} s  By {100 * d_by:6.1f} %  Bz {100 * d_bz:6.1f} %')
    for i, row in vdf_rows.items():
        for label, vdf in row.items():
            print(f'file {i:2d}  {label:14s}  t = {vdf["t"]:5.2f} s  n = {vdf["density"] / 1e6:.6f} cm^-3  '
                  f'stored cells = {vdf["stored"]}')


def main():
    profiles = {label: read_b_profile(rundir, FINAL_FILE) for label, rundir in RUNS.items()}
    vdf_rows = {i: read_vdf_row(RUNS, i) for i in VDF_FILES}
    print_summary(profiles, vdf_rows)
    save(figure(profiles, vdf_rows), 'tsi_final_state')


if __name__ == '__main__':
    main()
