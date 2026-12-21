"""tsi_growth_rate: growth of the two-stream instability in the Hermite round-trip runs, and the compression ratio of
the Hermite output on disk.

    python3 publication/tsi_growth_rate.py

On turso: `module load Python/3.12.16` and use the installed analysator package.

Runs (same cfg, two_stream_original.cfg: counter-streaming proton beams along B0 = Bx, 256 cells in x). In a round-trip
run every VDF is replaced by its Hermite round trip on the step before each bulk write (forward transform, hybrid
reconstruction rescaled to the stored density):
  original        no compression
  Cesaro N = 80   max order 80, tolerance 0.003, Cesaro (Riesz order 1) contour; hermite_cesaro f02fbd7d
  Riesz N = 33    max order 33, tolerance 0.005, Riesz order from the last two shells (1 to 3)
  Riesz N = 42    max order 42, tolerance 0.005, idem
A spectra run (SPECTRA) writes the forward transform of every VDF (bulk_compressed.i.vlsv) instead of the VDF itself
and otherwise evolves as the original; there is one per order, with the max order of the round-trip run and tolerance
0.1, where the adaptive order can stop below the cap (at the round-trip runs' tolerances, 0.003 and 0.005, every cell
stays at the cap).
B0 is along x, so By and Bz are the perturbation: <dB_perp^2> = <By^2 + Bz^2>, mean over the field-solver grid.

Growth rate gamma: half the least-squares slope of ln<dB_perp^2> over the fit window, which is set by the original
run: from the minimum of <dB_perp^2> (the end of the initial transient) to the first file where it reaches LINEAR_END
of its peak. The same files are used for every run, each with its own t (dynamic dt).

Compression ratio of bulk file i: size on disk of bulk.i.vlsv of the original / size of bulk_compressed.i.vlsv of the
spectra run. Whole files (fields, moments and metadata included), plotted at t of file i of the original.
Mean order of bulk file i: the Hermite order stored per cell in bulk_compressed.i.vlsv (HERMITEORDER), averaged over
the cells.

  (a)  <dB_perp^2> vs t of the round-trip runs, log, the fitted exponentials dotted over the fit window (shaded), gamma
       in the legend
  (b)  compression ratio vs t (left axis, log) and mean order (right axis, dotted), one colour per max order: the
       colour of the round-trip run with that order
Prints the fit window, gamma of each run with its difference from the original, and the compression ratio and mean
order of files REPORT_FILES, and the compression ratio over all files (sum of the original sizes / sum of the
compressed sizes). A spectra run without output yet is skipped with a note.
Output: PLOTDIR/tsi_growth_rate.png and .pdf.
"""
import os, glob
import numpy as np
from common import COLUMN, RUNDIR, letter, save
import analysator as pt
import matplotlib.pyplot as plt

RUNS = {'original': f'{RUNDIR}/TSI/two_stream_original',                    # run label -> run directory
        'Cesàro N = 80': f'{RUNDIR}/TSI/two_stream_hermite_rescale',         # the first run is the reference
        'Riesz N = 33': f'{RUNDIR}/TSI/two_stream_riesz_N33',
        'Riesz N = 42': f'{RUNDIR}/TSI/two_stream_riesz_N42'}
SPECTRA = {'Cesàro N = 80': f'{RUNDIR}/TSI/two_stream_spectra_N80_tol0.1',  # round-trip run label -> spectra run with
           'Riesz N = 33': f'{RUNDIR}/TSI/two_stream_spectra_N33_tol0.1',   # the same max order, tolerance 0.1
           'Riesz N = 42': f'{RUNDIR}/TSI/two_stream_spectra_N42_tol0.1'}
LINE_STYLES = (dict(color='k', lw=1.2), dict(color='C0', lw=1.0, ls='--'),   # one per run, in the order of RUNS
               dict(color='C2', lw=1.0, ls='-.'), dict(color='C1', lw=1.0, ls='--'))
LINEAR_END = 0.01     # the fit window ends where <dB_perp^2> of the original first reaches this fraction of its peak
REPORT_FILES = [1, 30, 35, 60]   # bulk files whose compression ratio and mean order are printed


################################
######   GROWTH RATE   #########
################################

def read_perturbation(rundir):
    """t [s] and <dB_perp^2> = <By^2 + Bz^2> [nT^2] of every bulk file of a run."""
    t, db2 = [], []
    for path in sorted(glob.glob(os.path.join(rundir, 'bulk.*.vlsv'))):
        reader = pt.vlsvfile.VlsvReader(path)
        b = np.asarray(reader.read_fsgrid_variable('fg_b')).reshape(-1, 3) * 1e9      # [nT]
        t.append(float(reader.read_parameter('time')))
        db2.append(np.mean(b[:, 1] ** 2 + b[:, 2] ** 2))
    return np.array(t), np.array(db2)


def fit_window(db2):
    """(first, last) file of the linear phase: from the minimum of db2 to the first file at LINEAR_END of its peak."""
    first = int(np.argmin(db2))
    last = first + int(np.argmax(db2[first:] >= LINEAR_END * db2.max()))
    return first, last


def growth_rate(t, db2, window):
    """(gamma, b) of the least-squares fit db2 = exp(2 gamma t + b) over the files of the window."""
    first, last = window
    slope, b = np.polyfit(t[first:last + 1], np.log(db2[first:last + 1]), 1)
    return slope / 2, b


################################
######   COMPRESSION   #########
################################

def read_compression(spectra_dir):
    """Per bulk file i of the spectra run: i, the sizes on disk [bytes] of bulk.i.vlsv of the original and of
    bulk_compressed.i.vlsv of the spectra run, and the mean over cells of the stored Hermite order."""
    original_dir = list(RUNS.values())[0]
    files, original, compressed, mean_order = [], [], [], []
    for path in sorted(glob.glob(os.path.join(spectra_dir, 'bulk_compressed.*.vlsv'))):
        i = int(path.split('.')[-2])                                     # bulk_compressed.0000030.vlsv -> 30
        orders = pt.vlsvfile.VlsvReader(path).read(name='proton', tag='HERMITEORDER')
        files.append(i)
        original.append(os.path.getsize(os.path.join(original_dir, f'bulk.{i:07d}.vlsv')))
        compressed.append(os.path.getsize(path))
        mean_order.append(np.mean(orders))
    return dict(files=np.array(files, dtype=int), original=np.array(original, dtype=float),
                compressed=np.array(compressed, dtype=float), mean_order=np.array(mean_order))


################################
########    FIGURE    ##########
################################

def figure(series, window, fits, compression):
    reference = list(RUNS)[0]
    first, last = window
    t_ref = series[reference][0]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN, 3.8), sharex=True, constrained_layout=True)
    top.axvspan(t_ref[first], t_ref[last], color='0.9', zorder=0)

    for (label, (t, db2)), style in zip(series.items(), LINE_STYLES):
        gamma, b = fits[label]
        top.semilogy(t, db2, label=f'{label}, $\\gamma$ = {gamma:.4f} s$^{{-1}}$', **style)
        t_fit = t[first:last + 1]
        top.semilogy(t_fit, np.exp(2 * gamma * t_fit + b), color=style['color'], lw=0.6, ls=':')

    order_ax = bottom.twinx()                                            # right axis: mean Hermite order
    for label, style in zip(RUNS, LINE_STYLES):
        if label not in compression:                                     # the original, or no spectra output yet
            continue
        c = compression[label]
        t = t_ref[c['files']]
        bottom.semilogy(t, c['original'] / c['compressed'], **style)
        order_ax.plot(t, c['mean_order'], color=style['color'], lw=0.8, ls=':')

    top.set_ylabel(r'$\langle \delta B_\perp^2 \rangle$ [nT$^2$]')
    top.legend(loc='lower right', frameon=False)
    bottom.set(xlabel='$t$ [s]', ylabel='compression ratio (disk)')
    order_ax.set_ylabel('mean order (dotted)')
    order_ax.set_ylim(0, None)
    for i, ax in enumerate((top, bottom)):
        ax.grid(alpha=0.3, lw=0.4)
        letter(ax, i)
    return fig


def main():
    series = {label: read_perturbation(rundir) for label, rundir in RUNS.items()}
    reference = list(RUNS)[0]
    window = fit_window(series[reference][1])
    fits = {label: growth_rate(t, db2, window) for label, (t, db2) in series.items()}

    first, last = window
    t_ref = series[reference][0]
    print(f'fit window: files {first}-{last}, t = {t_ref[first]:.1f}-{t_ref[last]:.1f} s (original)')
    gamma_ref = fits[reference][0]
    for label, (gamma, _) in fits.items():
        print(f'{label:14s} gamma = {gamma:.4f} 1/s  ({100 * (gamma / gamma_ref - 1):+.2f} % vs original)')

    print('\ncompression ratio on disk (original bulk.i / bulk_compressed.i of the spectra run) / mean order')
    compression = {}
    for label, spectra_dir in SPECTRA.items():
        c = read_compression(spectra_dir)
        if len(c['files']) == 0:
            print(f'{label:14s} no bulk_compressed files in {spectra_dir} yet, skipped')
            continue
        compression[label] = c
        ratio = dict(zip(c['files'], c['original'] / c['compressed']))
        order = dict(zip(c['files'], c['mean_order']))
        at_files = '  '.join(f'file {i}: {ratio[i]:5.1f} / {order[i]:4.1f}' for i in REPORT_FILES if i in ratio)
        overall = c['original'].sum() / c['compressed'].sum()
        print(f'{label:14s} {len(c["files"])} files  {at_files}  all: {overall:.1f}')
    save(figure(series, window, fits, compression), 'tsi_growth_rate')


if __name__ == '__main__':
    main()
