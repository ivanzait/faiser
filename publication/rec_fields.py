"""rec_fields: reconnection rate, reconnected flux and macroscopic errors of the round trip vs time (every bulk file).

    python3 publication/rec_fields.py

On turso: `module load Python/3.12.16` and use the installed analysator package. Runs and geometry: rec_common.py.

One column: 1  the rate (Ey(X) - Ey(O)) / (B0 vA), black lines, and dPhi/dt / (B0 vA), markers, with Phi in red on the
right axis; 2, 3  relative L2 errors over all cells, file i against file i of the original, of B, E, Ey, Ez and of
rho, V, P.
Prints vA, B0 vA, 1/Omega_ci, the largest time offset between the runs, the mean rate of both runs over thirds of the
run, the reconnected flux at the end, and the errors at a few files.
Output: PLOTDIR/rec_fields.png and .pdf.
"""
import numpy as np
from common import COLUMN, letter, save
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from rec_common import RUNS, read_cfg, scales, n_bulk, read_fields, reconnection


def fields_figure(rec, err, t, sc):
    fig, ax = plt.subplots(3, 1, figsize=(COLUMN, 6.0), sharex=True, constrained_layout=True)
    flux = ax[0].twinx()
    red = 'C3'
    for k, ls, mk in zip(rec, ('-', '--'), ('o', 'x')):
        r = rec[k]
        ax[0].plot(r['t'], (r['ey_x'] - r['ey_o']) / sc['e0'], color='k', ls=ls)
        ax[0].plot(r['t'], np.gradient(r['phi'], r['t']) / sc['e0'], mk, color='k', ms=2.2, mfc='none', mew=0.5)
        flux.plot(r['t'], r['phi'] * 1e4, color=red, ls=ls)
    key = [Line2D([], [], color='k', label=r'rate $E_y(X) - E_y(O)$'),
           Line2D([], [], color='k', marker='o', ms=2.2, mfc='none', mew=0.5, ls='', label=r'$d\Phi/dt$'),
           Line2D([], [], color=red, label=r'flux $\Phi$'),
           Line2D([], [], color='0.4', label='original'), Line2D([], [], color='0.4', ls='--', label='round trip')]
    ax[0].legend(handles=key, loc='lower right', ncol=2, frameon=False, handlelength=1.8, columnspacing=1.0)
    pct = lambda e: np.where(e > 0, 100 * e, np.nan)                     # file 0 (and fields of file 1) are equal
    for name, c in (('B', 'C0'), ('E', 'C3'), ('Ey', 'C1'), ('Ez', 'C4')):
        ax[1].semilogy(t, pct(err[name]), color=c, label={'Ey': '$E_y$', 'Ez': '$E_z$'}.get(name, f'${name}$'))
    for name, c in (('rho', 'C0'), ('V', 'C2'), ('P', 'C3')):
        ax[2].semilogy(t, pct(err[name]), color=c, label={'rho': r'$\rho$'}.get(name, f'${name}$'))
    ax[0].set_ylabel('rate / $B_0 v_A$')
    flux.set_ylabel(r'$\Phi$ [$10^{-4}$ Wb/m]', color=red)
    flux.tick_params(axis='y', colors=red)
    flux.spines['right'].set_color(red)
    ax[1].set_ylabel('field error [%]')
    ax[2].set(ylabel='moment error [%]', xlabel='$t$ [s]')
    for i, a in enumerate(ax):
        a.grid(alpha=0.3, lw=0.4)
        letter(a, i)
    for a in ax[1:]:
        a.legend(loc='lower right', ncol=2, frameon=False, handlelength=1.8, columnspacing=1.0)
    sec = ax[0].secondary_xaxis('top', functions=(lambda x: x * sc['omega'], lambda x: x / sc['omega']))
    sec.set_xlabel(r'$t\,\Omega_{ci}$')
    return fig


def main():
    labels = list(RUNS)
    sc = scales(read_cfg(RUNS[labels[0]]))
    print(f'vA = {sc["va"] / 1e3:.1f} km/s, B0 vA = {sc["e0"] * 1e6:.1f} uV/m, 1/Omega_ci = {1 / sc["omega"]:.2f} s')

    n = min(n_bulk(d) for d in RUNS.values())
    snaps = {k: [read_fields(d, i) for i in range(n)] for k, d in RUNS.items()}
    t = np.array([s['t'] for s in snaps[labels[0]]])
    dt = np.abs(np.array([s['t'] for s in snaps[labels[1]]]) - t)
    print(f'{n} bulk files; largest time offset between the runs {dt.max():.3f} s')

    rec = {}
    for k, s in snaps.items():
        r = np.array([reconnection(f) for f in s])
        rec[k] = dict(t=np.array([f['t'] for f in s]), phi=r[:, 0], ey_x=r[:, 1], ey_o=r[:, 2])
    get = {'B': lambda s: s['B'], 'E': lambda s: s['E'], 'Ey': lambda s: s['E'][..., 1],
           'Ez': lambda s: s['E'][..., 2], 'rho': lambda s: s['rho'], 'V': lambda s: s['V'], 'P': lambda s: s['P']}
    err = {k: np.array([np.linalg.norm(g(a) - g(b)) / np.linalg.norm(g(b)) if np.linalg.norm(g(b)) > 0 else 0.0
                        for a, b in zip(snaps[labels[1]], snaps[labels[0]])]) for k, g in get.items()}
    rate = {k: (r['ey_x'] - r['ey_o']) / sc['e0'] for k, r in rec.items()}
    for lo, hi in ((1, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)):
        r0, r1 = rate[labels[0]][lo:hi], rate[labels[1]][lo:hi]
        print(f'files {lo:2d}-{hi - 1:2d} (t = {t[lo]:5.1f}-{t[hi - 1]:5.1f} s): rate / B0 vA {labels[0]} '
              f'{r0.mean():.4f}, {labels[1]} {r1.mean():.4f}, mean relative difference {100 * np.mean(r1 / r0 - 1):+.1f} %')
    print(f'reconnected flux at t = {t[-1]:.1f} s: {labels[1]} / {labels[0]} - 1 = '
          f'{100 * (rec[labels[1]]["phi"][-1] / rec[labels[0]]["phi"][-1] - 1):+.1f} %')
    for i in sorted({n // 4, n // 2, n - 1}):
        print(f'file {i:2d} t = {t[i]:6.1f} s  ' + '  '.join(f'{k} {100 * v[i]:.2f} %' for k, v in err.items()))
    save(fields_figure(rec, err, t, sc), 'rec_fields')


if __name__ == '__main__':
    main()
