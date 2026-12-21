"""Cesaro (Fejer) summation and the hybrid inverse of the sqrt(f) Hermite spectrum, on one two-stream VDF.

    python3 publication/plot_inverse1.py

On turso: `module load Python/3.12.16` (the installed analysator package). Output: plots/publication/inverse1.png/pdf.

The VDF of spatial cell CELL in bulk file FILE of the two-stream run is transformed offline (g = sqrt(f), basis scale
sqrt(2) vth about the bulk velocity, levels s = l + m + n until delta_s < TOLERANCE or MAX_ORDER) and reconstructed as
the Vlasiator round trip does (hermite_cell.cpp, hybrid_blocks):
    plain       f_p = g_N^2, the truncated series
    Cesaro      f_C = (sum_s (1 - s/N) c_s H_s)^2, the (C,1) mean of the partial sums
    hybrid      core (f_C >= sp_th): f_p; halo (Vlasiator's block mask of f_C, outside the core): f_C; elsewhere 0
    rescale     hybrid x n / sum(f dv^3), with the density from the stored data alone, n = sum c^2 / (1 - delta^2)
                (Parseval: ||g||^2 = int f dv = n, and delta^2 is the fraction of it the truncated series misses)
The delta noise floor e_delta^2 (e_delta = delta sqrt(n) / sqrt(V), V = 4/3 pi (s sqrt(2N))^3: the missing norm of g
spread over the ball the basis covers) is the level below which the plain series is truncation noise.

Panels: (left) the Fejer weights 1 - s/N; (middle) shell energy of the plain and Cesaro spectra; (right) cut along vx
through the maximum of the original: original, plain, Cesaro, hybrid + rescale and sp_th, core shaded
(e_delta^2 is printed, not drawn).
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import analysator as pt
from tools import vdf_tools as vt

plt.rcParams.update({                                                      # PRL: ~8 pt text at the printed size
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 6.5, 'lines.linewidth': 1.0, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'savefig.dpi': 300,
    'pdf.fonttype': 42})
PAGE = 7.0                # PRL full page width [in]

RUN        = '/home/ivanzait/proj/RUNS/TSI/two_stream_original'
FILE       = 0            # bulk file (t = 0)
CELL       = 32           # spatial cell id
MAX_ORDER  = 33           # order cap, as in the Vlasiator runs
TOLERANCE  = 0.005        # Parseval stopping rule delta_s < TOLERANCE, as in the Vlasiator runs
PLOTDIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots', 'publication')
COLORS     = dict(original='k', plain='C1', cesaro='C0', hybrid='C2')


def transform(cube, vlim, vlen):
    """Forward transform as stored by Vlasiator: coefficients, N, delta_N, u, vth."""
    u = vt.get_drift_velocity_cube(cube, vlim, vlen)
    vth = vt.get_thermal_velocity_cube(cube, vlim, vlen, u)
    coeffs, N, deltas = vt.adaptive_transform(cube, vlim, vlen, vth, u, max_order=MAX_ORDER, tolerance=TOLERANCE,
                                              sqrt_f=True)
    return coeffs, N, deltas[N - 1], u, vth


def shell_energy(coeffs, N):
    """E[s] = sum of c^2 over shell s = l + m + n."""
    E = np.zeros(N)
    for key, c in coeffs.items():
        E[sum(key)] += c * c
    return E


def inverse(coeffs, N, delta, u, vth, vlim, vlen, sp_th):
    """Plain, Cesaro, hybrid and rescaled hybrid cubes, the stored density and the delta noise floor e_delta^2."""
    dv = 2.0 * vlim / vlen
    plain = vt.reconstruct_vdf_adaptive(coeffs, vlim, vlen, N, vth, u, sqrt_f=True)
    ces = vt.reconstruct_vdf_adaptive(vt.cesaro_coeffs(coeffs, N), vlim, vlen, N, vth, u, sqrt_f=True)
    hybrid = np.where(ces >= sp_th, plain, vt.apply_block_mask(ces, sp_th))
    n = sum(c * c for c in coeffs.values()) / (1.0 - delta ** 2)
    scale = n / (hybrid.sum() * dv ** 3)
    s = np.sqrt(2.0) * vth                                                 # basis scale of the sqrt(f) series
    e_delta = delta * np.sqrt(n) / np.sqrt(4.0 / 3.0 * np.pi * (s * np.sqrt(2.0 * N)) ** 3)
    return dict(plain=plain, cesaro=ces, unscaled=hybrid, hybrid=hybrid * scale), n, scale, e_delta ** 2


def spans(mask):
    """(start, stop) index pairs of the runs of True in a 1D mask."""
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def figure(cube, v, dv, sp_th, t, coeffs, N, delta, recs, n, scale):
    fig, ax = plt.subplots(1, 3, figsize=(PAGE, 2.6), constrained_layout=True)
    fig.suptitle(f'Cesàro (Fejér) summation: cell {CELL}, bulk.{FILE:07d} ($t$ = {t:.1f} s), '
                 f'order {N}, tolerance {TOLERANCE}', fontsize=8)

    # Fejer weights
    s = np.arange(N + 1)
    w = 1.0 - s / N
    ax[0].plot(s, w, color=COLORS['cesaro'])
    ax[0].fill_between(s, w, 1.0, color=COLORS['cesaro'], alpha=0.12, lw=0)
    ax[0].text(0.06, 0.08, f'$N$ = {N}', transform=ax[0].transAxes)
    ax[0].set(title=r'weights applied to $C_{lmn}$', xlabel='shell $s = l + m + n$', ylabel='Fejér weight $w_s = 1 - s/N$',
              xlim=(0, N), ylim=(0, 1.02))

    # shell energy, parity-paired (s, s + 1), relative to the stored density
    E = shell_energy(coeffs, N)
    Ec = E * (1.0 - np.arange(N) / N) ** 2
    for e, k, lab in ((E, 'plain', 'plain'), (Ec, 'cesaro', 'Cesàro')):
        p = (e[:-1] + e[1:]) / n
        ax[1].semilogy(np.arange(N - 1), p, color=COLORS[k])
        ax[1].annotate(lab, (0.62 * N, p[int(0.62 * N)]), xytext=(0, 5 if k == 'plain' else -11),
                       textcoords='offset points', color=COLORS[k], ha='center')
    ax[1].set(title=r'shell energy of the $\sqrt{f}$ spectrum', xlabel='shell $s$',
              ylabel=r'$\sum C_{lmn}^2 / n$ over shells $s, s+1$', xlim=(0, N))
    ax[1].text(0.04, 0.05, f'$\\delta_N$ = {delta:.3f}\n' + r'$\sum C_{lmn}^2 = n\,(1 - \delta_N^2)$',
               transform=ax[1].transAxes, ha='left', va='bottom', fontsize=7, linespacing=1.4)

    # cut along vx through the maximum
    iz, iy, ix = np.unravel_index(np.argmax(cube), cube.shape)
    cut = lambda c: np.where(c[iz, iy, :] > 0, c[iz, iy, :], np.nan)
    a = ax[2]
    for j, (i0, i1) in enumerate(spans(recs['cesaro'][iz, iy, :] >= sp_th)):
        a.axvspan(v[i0] - dv / 2, v[i1 - 1] + dv / 2, color='0.92', lw=0, zorder=0,
                  label=r'core ($f_C \geq$ sp_th): plain' if j == 0 else None)
    a.semilogy(v, cut(cube), color=COLORS['original'], lw=1.6, label='original')
    a.semilogy(v, cut(recs['plain']), color=COLORS['plain'], label='plain series')
    a.semilogy(v, cut(recs['cesaro']), color=COLORS['cesaro'], label='Cesàro series')
    a.semilogy(v, cut(recs['unscaled']), color=COLORS['hybrid'], ls=':', lw=1.0, label='hybrid')
    a.semilogy(v, cut(recs['hybrid']), color=COLORS['hybrid'], ls='--', label=f'hybrid, rescaled ×{scale:.3f}')
    a.axhline(sp_th, color='k', ls='--', lw=0.7, label='sp_th')
    stored = np.flatnonzero((cube > 0).any(axis=(0, 1)))
    a.set(title='cut along $v_x$ through the maximum', xlabel='$v_x$ [km/s]', ylabel=r'$f$ [s$^3$ m$^{-6}$]',
          xlim=(v[stored[0]] - 2 * dv, v[stored[-1]] + 2 * dv), ylim=(sp_th * 1e-3, 300 * cube.max()))   # headroom for the inset

    # linear inset on the peak: the rescale is a few % to tens of %, invisible on the log axis
    peak = cube[iz, iy, :]
    i0, i1 = next((p, q) for p, q in spans(peak >= 0.01 * peak.max()) if p <= ix < q)   # the beam of the maximum
    z = a.inset_axes([0.39, 0.60, 0.22, 0.33])
    for c, k, ls in ((cube, 'original', '-'), (recs['unscaled'], 'hybrid', ':'), (recs['hybrid'], 'hybrid', '--')):
        z.plot(v[i0:i1], c[iz, iy, i0:i1], color=COLORS[k], ls=ls, lw=1.4 if k == 'original' else 1.0)
    z.set(xlim=(v[i0], v[i1 - 1]), ylim=(0, 1.05 * peak.max()), xticks=[], yticks=[])
    z.set_title('peak, linear', fontsize=6, pad=1.5)
    h, lab = a.get_legend_handles_labels()
    first = lab.index(r'core ($f_C \geq$ sp_th): plain')                   # the core patch last
    h, lab = h[:first] + h[first + 1:] + [h[first]], lab[:first] + lab[first + 1:] + [lab[first]]
    fig.legend(h, lab, loc='outside lower center', frameon=False, handlelength=1.8, ncol=4, columnspacing=1.5)
    return fig


def main():
    reader = pt.vlsvfile.VlsvReader(os.path.join(RUN, f'bulk.{FILE:07d}.vlsv'))
    vlim, vlen, dv = vt.get_vdf_parameters(reader)
    sp_th = vt.get_sparse_threshold(reader)
    t = float(reader.read_parameter('time'))
    cube = vt.build_cube(CELL, reader, vlim, vlen, dv).astype(np.float64)
    v = vt.velocity_axis(vlim, vlen, dv)

    coeffs, N, delta, u, vth = transform(cube, vlim, vlen)
    recs, n, scale, floor = inverse(coeffs, N, delta, u, vth, vlim, vlen, sp_th)
    n_cube = cube.sum() * dv ** 3
    print(f'cell {CELL}, file {FILE}, t = {t:.2f} s: N = {N}, delta = {delta:.4f}, vth = {vth / 1e3:.1f} km/s, '
          f'u = {np.round(u / 1e3, 2)} km/s')
    print(f'density: cube {n_cube:.6e}, sum c^2 {n * (1 - delta ** 2):.6e}, stored n {n:.6e} '
          f'(n / cube - 1 = {n / n_cube - 1:+.2e}), rescale factor {scale:.4f}')
    print(f'sp_th {sp_th:.3e}, delta noise floor e_delta^2 {floor:.3e} = {floor / sp_th:.2f} sp_th')

    fig = figure(cube, v / 1e3, dv / 1e3, sp_th, t, coeffs, N, delta, recs, n, scale)
    os.makedirs(PLOTDIR, exist_ok=True)
    for ext in ('png', 'pdf'):
        out = os.path.join(PLOTDIR, f'inverse1.{ext}')
        fig.savefig(out)
        print('saved ->', out)


if __name__ == '__main__':
    main()
