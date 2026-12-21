"""tsi_tolerance: the two-stream round-trip runs at a loose tolerance (0.2) against the original and the runs at a tight
tolerance: growth of the instability, the adaptive Hermite order, and the VDFs at the last time of the loose runs.

    python3 publication/tsi_tolerance.py

On turso: `module load Python/3.12.16` and use the installed analysator package.

Runs (same cfg, two_stream_original.cfg: counter-streaming proton beams along B0 = Bx, 256 cells in x). In a round-trip
run every VDF is replaced by its Hermite round trip on the step before each bulk write (forward transform, hybrid
reconstruction rescaled to the stored density); the order of a cell is the first shell where the Parseval error delta
falls below the tolerance, or the max order N if it never does:
  original                       no compression
  Riesz N = 33, 42, tol 0.005    Riesz order from the last two shells (1 to 3); the order stays at the cap
  Cesaro N = 80, tol 0.003       Cesaro (Riesz order 1) contour, hermite_cesaro f02fbd7d; there is no Riesz N = 80 run
                                 at a tight tolerance, so this pair mixes the window and the tolerance
  Riesz N = 33, 42, 80, tol 0.2  as the Riesz runs above; each round trip measures delta on the VDF left by the previous
                                 one, so the order drops at every write. Vlasiator bailed out at t ~ 25 s, when the
                                 VDFs reached the velocity-space walls (cpu_acc_map.cpp:337)

  (a)    <dB_perp^2> = <By^2 + Bz^2> vs t, log, the fitted exponentials dotted over the fit window (shaded); fit window
         and gamma as in tsi_growth_rate, gamma of each run as its difference from the original in the legend
  (b)    mean Hermite order over the cells vs t, from the (HERMITE-RT) lines of logfile.txt (one per round trip)
  (c)-(f) f of cell CELL in bulk file VDF_FILE of the original and the tol 0.2 runs, on the vx-vy slice through the peak
         of the original (the same vz plane in every run); log colour scale from the sparsity threshold to the largest
         f of the original, white = below the threshold or not stored; velocity window: the stored extent of all slices
Prints the fit window, gamma of each run with its difference from the original, the last round trip of each run
(t, mean order), and t, density and number of stored velocity cells of every VDF panel.
Output: PLOTDIR/tsi_tolerance.png and .pdf.
"""
import os, re
import numpy as np
from common import PAGE, window, letter, save
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from tsi_common import TSI, F_LABEL, read_vdf_row, draw_slice
from tsi_growth_rate import read_perturbation, fit_window, growth_rate

RUNS = {'original': f'{TSI}/two_stream_original',                        # run label -> run directory
        'Riesz N = 33, tol 0.005': f'{TSI}/two_stream_riesz_N33',        # the first run is the reference
        'Riesz N = 42, tol 0.005': f'{TSI}/two_stream_riesz_N42',
        'Cesàro N = 80, tol 0.003': f'{TSI}/two_stream_hermite_rescale',
        'Riesz N = 33, tol 0.2': f'{TSI}/two_stream_riesz_N33_tol0.2',
        'Riesz N = 42, tol 0.2': f'{TSI}/two_stream_riesz_N42_tol0.2',
        'Riesz N = 80, tol 0.2': f'{TSI}/two_stream_riesz_N80_tol0.2'}
LINE_STYLES = {'original': dict(color='k', lw=1.2),                      # one colour per max order, as in
               'Riesz N = 33, tol 0.005': dict(color='C2', lw=1.0, ls='--'),   # tsi_growth_rate; tight tolerance
               'Riesz N = 42, tol 0.005': dict(color='C1', lw=1.0, ls='--'),   # dashed, loose tolerance solid
               'Cesàro N = 80, tol 0.003': dict(color='C0', lw=1.0, ls='--'),
               'Riesz N = 33, tol 0.2': dict(color='C2', lw=0.8),
               'Riesz N = 42, tol 0.2': dict(color='C1', lw=0.8),
               'Riesz N = 80, tol 0.2': dict(color='C0', lw=0.8)}
VDF_RUNS = ['original', 'Riesz N = 33, tol 0.2', 'Riesz N = 42, tol 0.2', 'Riesz N = 80, tol 0.2']   # VDF columns
VDF_FILE = 25          # last bulk file written by every tol 0.2 run (t ~ 25 s)
ROUND_TRIP_LINE = re.compile(r'\(HERMITE-RT\) tstep \d+ t (\S+) proton: \d+ cells, mean order (\S+),')


def read_orders(rundir):
    """t [s] and mean Hermite order over the cells of every round trip of a run, from the (HERMITE-RT) lines of its
    logfile.txt."""
    with open(os.path.join(rundir, 'logfile.txt')) as log:
        matches = ROUND_TRIP_LINE.findall(log.read())
    t, order = np.array(matches, dtype=float).T
    return t, order


def gamma_label(label, gamma, gamma_ref):
    """Legend entry: gamma itself for the original, its difference from the original for the other runs."""
    if gamma == gamma_ref:
        return f'{label}, $\\gamma$ = {gamma:.4f} s$^{{-1}}$'
    difference = f'{100 * (gamma / gamma_ref - 1):+.1f}'.replace('-', '−')
    return f'{label}, $\\gamma$ {difference} %'


def figure(series, fit_files, fits, orders, vdf_row):
    reference = list(RUNS)[0]
    first, last = fit_files
    t_ref = series[reference][0]
    gamma_ref = fits[reference][0]
    fig = plt.figure(figsize=(PAGE, 5.4), layout='constrained')
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.9, 2.5])         # laid out independently

    # top left: growth of <dB_perp^2>
    growth_ax, order_ax = top.subplots(1, 2)
    growth_ax.axvspan(t_ref[first], t_ref[last], color='0.9', zorder=0)
    for label, (t, db2) in series.items():
        style = LINE_STYLES[label]
        gamma, b = fits[label]
        growth_ax.semilogy(t, db2, label=gamma_label(label, gamma, gamma_ref), **style)
        t_fit = t[first:last + 1]
        growth_ax.semilogy(t_fit, np.exp(2 * gamma * t_fit + b), color=style['color'], lw=0.6, ls=':')
    growth_ax.set(xlabel='$t$ [s]', ylabel=r'$\langle \delta B_\perp^2 \rangle$ [nT$^2$]', xlim=(0, t_ref[-1]))
    growth_ax.legend(loc='lower right', frameon=False, fontsize=6.5)

    # top right: mean Hermite order of the round-trip runs
    for label, (t, order) in orders.items():
        order_ax.plot(t, order, **LINE_STYLES[label])
    order_ax.set(xlabel='$t$ [s]', ylabel='mean Hermite order', xlim=(0, t_ref[-1]))
    order_ax.set_ylim(0, None)
    for ax in (growth_ax, order_ax):
        ax.grid(alpha=0.3, lw=0.4)

    # bottom: VDF slices at VDF_FILE, one colour scale
    v = vdf_row[reference]['v']                                          # velocity axis [km/s]
    norm = LogNorm(vmin=vdf_row[reference]['sp_th'], vmax=vdf_row[reference]['f_max'])
    xlim, ylim = window([vdf['slice'] for vdf in vdf_row.values()], v)
    vdf_axes = bottom.subplots(1, len(VDF_RUNS))
    for col, (ax, (label, vdf)) in enumerate(zip(vdf_axes, vdf_row.items())):
        image = draw_slice(ax, v, vdf['slice'], norm)
        ax.set_title(f'{label}\n$t$ = {vdf["t"]:.1f} s')
        ax.set(xlim=xlim, ylim=ylim, aspect='equal', xlabel='$v_x$ [km/s]')
        if col == 0:
            ax.set_ylabel('$v_y$ [km/s]')
        else:
            ax.tick_params(labelleft=False)                              # same vy axis as the first column
    bottom.colorbar(image, ax=vdf_axes, label=F_LABEL, extend='min')

    for k, ax in enumerate([growth_ax, order_ax, *vdf_axes]):
        letter(ax, k)
    return fig


def print_summary(series, fit_files, fits, orders, vdf_row):
    reference = list(RUNS)[0]
    first, last = fit_files
    t_ref = series[reference][0]
    gamma_ref = fits[reference][0]
    print(f'fit window: files {first}-{last}, t = {t_ref[first]:.1f}-{t_ref[last]:.1f} s (original)')
    for label, (gamma, _) in fits.items():
        t = series[label][0]
        print(f'{label:26s} gamma = {gamma:.4f} 1/s ({100 * (gamma / gamma_ref - 1):+6.2f} % vs original)  '
              f'{len(t)} bulk files, last t = {t[-1]:.1f} s')
    print('last round trip: t / mean order')
    for label, (t, order) in orders.items():
        print(f'{label:26s} t = {t[-1]:5.2f} s  order {order[-1]:.0f}  ({len(t)} round trips)')
    print(f'VDF of bulk file {VDF_FILE}')
    for label, vdf in vdf_row.items():
        print(f'{label:26s} t = {vdf["t"]:5.2f} s  n = {vdf["density"] / 1e6:.6f} cm^-3  stored cells = {vdf["stored"]}')


def main():
    series = {label: read_perturbation(rundir) for label, rundir in RUNS.items()}
    reference = list(RUNS)[0]
    fit_files = fit_window(series[reference][1])
    fits = {label: growth_rate(t, db2, fit_files) for label, (t, db2) in series.items()}
    orders = {label: read_orders(rundir) for label, rundir in RUNS.items() if label != reference}
    vdf_row = read_vdf_row({label: RUNS[label] for label in VDF_RUNS}, VDF_FILE)
    print_summary(series, fit_files, fits, orders, vdf_row)
    save(figure(series, fit_files, fits, orders, vdf_row), 'tsi_tolerance')


if __name__ == '__main__':
    main()
