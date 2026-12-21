"""Magnetic reconnection (2D Harris sheet in the x-z plane): original run vs the Cesaro+rescale Hermite round-trip run.
VDFs at characteristic locations, reconnection rate and macroscopic errors vs time, maps, and the compression and
performance tables of the reconnection section.

    python3 publication/reconnection_comparison.py [--file 45]

On turso: `module load Python/3.12.16` and use the installed analysator package (`import analysator`); the
performance table calls sacct.

The round-trip run replaces every VDF by its Hermite round trip (forward transform with max order 33 and tolerance
0.005, hybrid reconstruction rescaled to the stored density; vlasiator_hermite hermite_cesaro f02fbd7d) on the step
before each bulk write, so its bulk file i holds round-tripped VDFs. Bulk file 0 is the initial state, before any round
trip. The spectra run writes only the forward transform (bulk_compressed.N.vlsv) and evolves as the original. File i
of the runs is at nearly, not exactly, the same t (dynamic dt): the actual t is shown.

Geometry: B0 along x, sheet normal along z; Ey is the out-of-plane reconnection field, Ez the Hall field. Flux function
A with Bz = dA/dx, Bx = -dA/dz, followed along the sheet centre (Bx = 0 in each column): the X-point is the minimum of A
along the sheet, the O-point its maximum, the reconnected flux Phi = A_O - A_X, and dPhi/dt = Ey(X) - Ey(O).
B0 and the sheet density n (for vA, B0 vA and Omega_ci) are read from the cfg of the original run.

rec_vdf_recon (bulk file --file): on top, Vx of the original with contours of A and the three cells; one row per cell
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
rec_fields (every bulk file), one column: 1  the rate (Ey(X) - Ey(O)) / (B0 vA), black lines, and dPhi/dt / (B0 vA),
  markers, with Phi in red on the right axis; 2, 3  relative L2 errors over all cells, file i against file i of the
  original, of B, E, Ey, Ez and of rho, V, P.
rec_maps (bulk file --file): rho, Vx, Ez of both runs and their difference, relative L2 error in the title; field lines
  (contours of A) of the run shown, of the original on the differences.
rec_tables.tex (also printed):
  compression  spectra run, per bulk file TABLE_FILES and over all bulk files: t, share of cells at the order cap, mean
               order, median stored Parseval delta, compression ratio = dense VDF bytes of the VLSV file / float32
               coefficient bytes (both from the log).
  performance  sacct: nodes, allocated hardware threads, walltime and allocated CPU-hours = walltime x allocated
               threads (turso does not record the CPU time used); phiprof_0.txt: timesteps, the Hermite timer (round
               trip or forward transform), its share of main and the matching CPU-hours. The runs used different
               nodes, so walltimes and CPU-hours are not one to one between them; the Hermite share is.
Output: PLOTDIR/rec_vdf_recon, rec_fields, rec_maps (.png and .pdf) and PLOTDIR/rec_tables.tex.
"""
import os, re, sys, glob, argparse, subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import analysator as pt
from tsi_comparison import load, window
plt.rcParams['text.usetex'] = False
plt.rcParams.update({                                                      # PRL: ~8 pt text at the printed size
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 6.5, 'lines.linewidth': 1.0, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'savefig.dpi': 300,
    'pdf.fonttype': 42})
COLUMN, PAGE = 3.4, 7.0   # PRL figure widths [in]: one column (8.6 cm), full page (17.8 cm)

RUNDIR  = '/home/ivanzait/proj/RUNS'
RUNS    = {'original': f'{RUNDIR}/RECONNECTION/reconnection_original',                # label -> run directory; first = reference
           'round trip': f'{RUNDIR}/RECONNECTION/reconnection_rescale'}               # Cesaro+rescale Hermite round trip
SPECTRA = f'{RUNDIR}/RECONNECTION/reconnection_spectra'
PERF_RUNS = {'original': (f'{RUNDIR}/RECONNECTION/reconnection_original', None),     # label -> (run directory, Hermite timer)
             'hybrid round trip': (f'{RUNDIR}/RECONNECTION/reconnection_roundtrip', 'Hermite round trip'),
             'Cesaro+rescale round trip': (f'{RUNDIR}/RECONNECTION/reconnection_rescale', 'Hermite round trip'),
             'spectra (forward only)': (SPECTRA, 'hermite-transform')}
FILE        = 45          # bulk file of the VDF and map figures
JET_FRACTION = 0.75       # jet VDF cell: downstream of the |Vx| maximum on the sheet, where |Vx| = this x the maximum
TABLE_FILES = [0, 1, 45]  # bulk files of the per-write rows of the compression table
PLOTDIR = os.path.join(os.path.dirname(__file__), '..', 'plots', 'publication')
MU0, MP, QE, KB = 4e-7 * np.pi, 1.67262192e-27, 1.602176634e-19, 1.380649e-23
STYLES  = (dict(color='k', lw=1.2), dict(color='C1', lw=1.0, ls='--'))


################################
########    READING    #########
################################

def read_cfg(rundir):
    """{(section, key): value} of the run's cfg, first occurrence of each key."""
    out, sec = {}, ''
    with open(os.path.join(rundir, os.path.basename(rundir) + '.cfg')) as fh:
        for line in fh:
            line = line.split('#')[0].strip()
            if line.startswith('['):
                sec = line.strip('[]')
            elif '=' in line:
                k, v = (s.strip() for s in line.split('=', 1))
                out.setdefault((sec, k), v)
    return out


def scales(cfg):
    """B0 [T], vA [m/s], B0 vA [V/m], Omega_ci [1/s] of the Harris sheet."""
    b0, n = float(cfg['Reconnection', 'Bx0']), float(cfg['proton_Reconnection', 'n'])
    va = b0 / np.sqrt(MU0 * n * MP)
    return dict(b0=b0, va=va, e0=b0 * va, omega=QE * b0 / MP)


def n_bulk(rundir):
    return len(glob.glob(os.path.join(rundir, 'bulk.*.vlsv')))


def read_fields(rundir, i):
    """Moments and fields of bulk file i on the (z, x) grid, with t, cell ids, cell size and extent [km]."""
    r = pt.vlsvfile.VlsvReader(os.path.join(rundir, f'bulk.{i:07d}.vlsv'))
    ids = np.asarray(r.read_variable('CellID'))
    o = np.argsort(ids)
    nx, ny, nz = (int(n) for n in r.get_spatial_mesh_size())
    assert ny == 1, 'expects a run in the x-z plane'
    grid = lambda a: np.asarray(a)[o].reshape((nz, nx) + np.shape(a)[1:])
    ext = np.asarray(r.get_spatial_mesh_extent(), dtype=float)
    d = {k: grid(r.read_variable(v)) for k, v in (('rho', 'proton/vg_rho'), ('V', 'proton/vg_v'), ('B', 'vg_b_vol'),
                                                  ('E', 'vg_e_vol'), ('P', 'vg_pressure'))}
    d.update(t=float(r.read_parameter('time')), ids=grid(ids), dx=(ext[3] - ext[0]) / nx, dz=(ext[5] - ext[2]) / nz,
             extent=(ext[0] / 1e3, ext[3] / 1e3, ext[2] / 1e3, ext[5] / 1e3))
    return d


################################
######   RECONNECTION   ########
################################

def cumtrapz(f, h, axis):
    """Cumulative trapezoid from index 0, same shape as f."""
    return h * (np.cumsum(f, axis=axis) - 0.5 * (np.take(f, [0], axis=axis) + f))


def sheet(f):
    """Flux function A(z, x) and per column the sheet centre: row j and weight w (Bx = 0 between rows j and j+1)."""
    bx, bz = f['B'][..., 0], f['B'][..., 2]
    a = cumtrapz(bz[0], f['dx'], 0)[None, :] - cumtrapz(bx, f['dz'], 0)
    nz, nx = bx.shape
    j, w = np.full(nx, nz // 2 - 1), np.full(nx, 0.5)
    for i in range(nx):
        s = np.nonzero((bx[:-1, i] <= 0) & (bx[1:, i] > 0))[0]             # Bx: - below, + above the sheet
        if s.size:
            j[i] = s[np.argmin(np.abs(s + 0.5 - nz / 2))]
            w[i] = -bx[j[i], i] / (bx[j[i] + 1, i] - bx[j[i], i])
    return a, j, w


def on_sheet(q, j, w):
    cols = np.arange(len(j))
    return (1 - w) * q[j, cols] + w * q[j + 1, cols]


def reconnection(f):
    """Reconnected flux A_O - A_X [Wb/m] and Ey at the X- and O-points [V/m] of one snapshot."""
    a, j, w = sheet(f)
    ac, ec = on_sheet(a, j, w), on_sheet(f['E'][..., 1], j, w)
    ix, io = int(np.argmin(ac)), int(np.argmax(ac))
    return ac[io] - ac[ix], ec[ix], ec[io]


def locations(f):
    """{name: (row, column)} of the three VDF cells (see the docstring)."""
    a, j, w = sheet(f)
    ac = on_sheet(a, j, w)
    ix, io = int(np.argmin(ac)), int(np.argmax(ac))
    nz, nx = a.shape
    row = j + (w >= 0.5)                                                   # sheet-centre cell of each column
    side = (ix + 1 + np.arange((io - ix - 1) % nx)) % nx                   # columns from X to O on the +x side
    vx = np.abs(f['V'][row[side], side, 0])
    down = np.arange(np.argmax(vx), len(side))                             # from the |Vx| maximum towards O
    ij = side[down[np.argmax(vx[down] <= JET_FRACTION * vx.max())]]
    return {'inflow': ((row[ix] + nz - 1) // 2, ix), 'X-point': (row[ix], ix), 'jet': (row[ij], ij)}


def centres(f, rc):
    """(x, z) [km] of the centre of cell (row, column)."""
    x0, _, z0, _ = f['extent']
    return x0 + (rc[1] + 0.5) * f['dx'] / 1e3, z0 + (rc[0] + 0.5) * f['dz'] / 1e3


def axes_km(f):
    """Cell-centre coordinates x, z [km] of the (z, x) grid."""
    x0, _, z0, _ = f['extent']
    nz, nx = f['rho'].shape
    return x0 + (np.arange(nx) + 0.5) * f['dx'] / 1e3, z0 + (np.arange(nz) + 0.5) * f['dz'] / 1e3


def field_lines(ax, f, color='k', levels=14):
    """Contours of the flux function A of snapshot f (levels: a number or the contour values)."""
    a, _, _ = sheet(f)
    ax.contour(*axes_km(f), a, levels=levels, colors=color, linewidths=0.35)


def moments(d):
    """n [m^-3], V = (Vx, Vy, Vz) [m/s] and scalar T [K] of a dense VDF cube f[vz, vy, vx] from load()."""
    w = d['cube'] * d['dv'] ** 3
    v = d['v'] * 1e3
    vx, vy, vz = v[None, None, :], v[None, :, None], v[:, None, None]
    n = w.sum()
    V = np.array([(w * c).sum() / n for c in (vx, vy, vz)])
    T = MP * (w * ((vx - V[0]) ** 2 + (vy - V[1]) ** 2 + (vz - V[2]) ** 2)).sum() / (3 * KB * n)
    return n, V, T


def moment_errors(d, labels):
    """Round trip vs original: dn/n [%], |dV| [km/s], dT/T [%]."""
    (n0, v0, t0), (n1, v1, t1) = (moments(d[k]) for k in labels)
    return 100 * (n1 / n0 - 1), np.linalg.norm(v1 - v0) / 1e3, 100 * (t1 / t0 - 1)


def letter(ax, i):
    """Panel letter (a), (b), ... at the top left, above the axes."""
    ax.set_title(f'({"abcdefghijklmnopqrstuvwxyz"[i]})', loc='left')


################################
########    FIGURES    #########
################################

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
        a.text(0.03, 0.97, text.replace('-', '\u2212'),                       # typographic minus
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


def save(fig, name):
    for ext in ('png', 'pdf'):
        out = os.path.join(PLOTDIR, f'{name}.{ext}')
        fig.savefig(out)
        print(f'saved -> {out}')
    plt.close(fig)


################################
########    TABLES    ##########
################################

def hermite_log(rundir):
    """Per Hermite write of the log: (what, t, coefficient bytes, dense block bytes); what = initial, bulk N, restart."""
    out, what, t, nb = [], None, None, 0
    w = re.compile(r'\(IO\): Writing (initial state|spatial cell and reduced system data|restart data) to disk'
                   r'(?:, tstep = \d+ t = ([-\d.eE+]+))?')
    h = re.compile(r'Hermite VDF output.*coefficient bytes (\d+) vs dense block bytes (\d+)')
    with open(os.path.join(rundir, 'logfile.txt')) as fh:
        for line in fh:
            if m := w.search(line):
                kind = m.group(1)
                what = 'initial' if kind == 'initial state' else 'restart' if kind == 'restart data' else f'bulk {nb}'
                nb += kind.startswith('spatial')
                t = float(m.group(2)) if m.group(2) else 0.0
            elif m := h.search(line):
                out.append((what, t, int(m.group(1)), int(m.group(2))))
    return out


def phiprof(rundir):
    """{timer name: (count, average time [s])} from phiprof_0.txt, first occurrence of each name."""
    out = {}
    with open(os.path.join(rundir, 'phiprof_0.txt')) as fh:
        for line in fh:
            p = line.split('|')
            if len(p) > 7:
                try:
                    out.setdefault(p[4].strip(), (float(p[5]), float(p[6])))
                except ValueError:
                    pass
    return out


def sacct(rundir):
    """Job id, nodes, allocated threads, walltime [s], allocated CPU time [s] and node list of the run's job."""
    job = max(re.findall(r'slurm-(\d+)\.out', ' '.join(os.listdir(rundir))), key=int)
    line = subprocess.run(['sacct', '-M', 'turso', '-j', job, '-X', '-n', '-P',
                           '--format=NNodes,AllocCPUS,ElapsedRaw,CPUTimeRAW,NodeList'],
                          capture_output=True, text=True, check=True).stdout.splitlines()[0].split('|')
    return dict(job=job, nodes=int(line[0]), threads=int(line[1]), wall=float(line[2]), cpu=float(line[3]),
                nodelist=line[4])


def compression_table():
    cfg = read_cfg(SPECTRA)
    cap, tol = int(cfg['Asterix', 'hermite_max_order']), float(cfg['Asterix', 'hermite_tolerance'])
    bulk = {what: (t, c, d) for what, t, c, d in hermite_log(SPECTRA) if what.startswith('bulk')}
    stored = {}                                                            # bulk file -> (order, delta) per cell
    for what in bulk:
        i = int(what.split()[1])
        r = pt.vlsvfile.VlsvReader(os.path.join(SPECTRA, f'bulk_compressed.{i:07d}.vlsv'))
        stored[i] = (np.atleast_1d(r.read(name='proton', tag='HERMITEORDER')).astype(int),
                     np.asarray(r.read(name='proton', tag='HERMITEMETA'), dtype=float).reshape(-1, 5)[:, 4])
    row = lambda t, order, delta, c, d: [t, f'{100 * np.mean(order == cap):.0f} %', f'{order.mean():.1f}',
                                         f'{np.median(delta):.4f}', f'{d / c:.0f}']
    header = ['t [s]', 'cells at cap', 'mean order', r'median $\delta$', 'compression ratio']
    rows = [row(f'{bulk[f"bulk {i}"][0]:.1f}', *stored[i], *bulk[f'bulk {i}'][1:]) for i in TABLE_FILES]
    t = [v[0] for v in bulk.values()]
    rows.append(row(f'all ({min(t):.0f}-{max(t):.0f})', np.concatenate([o for o, _ in stored.values()]),
                    np.concatenate([d for _, d in stored.values()]), sum(v[1] for v in bulk.values()),
                    sum(v[2] for v in bulk.values())))
    p = phiprof(SPECTRA)
    calls, forward = p['hermite-transform']
    sim, steps = p['Simulation'][1], int(p['Propagate'][0])
    caption = (f'Compression of the reconnection run (max order {cap}, tolerance {tol}) at single bulk files and over '
               f'all {len(bulk)}: compression ratio = bytes of the dense VDF in the VLSV file / bytes of the float32 '
               f'Hermite coefficients. The forward transform took {forward:.0f} s of the {sim:.0f} s simulation '
               f'({100 * forward / sim:.1f} %): {forward / calls:.2f} s per write against {sim / calls:.0f} s of '
               f'simulation between writes (one write every {cfg["io", "system_write_t_interval"]} s of simulated '
               f'time, ~{steps / calls:.0f} time steps).')
    return header, rows, caption


def performance_table():
    header = ['run', 'nodes', 'threads', 'walltime [h]', 'timesteps', 'CPU-h', 'Hermite [s]', 'Hermite share',
              'Hermite CPU-h']
    rows = []
    for label, (rundir, timer) in PERF_RUNS.items():
        s, p = sacct(rundir), phiprof(rundir)
        kind = re.match(r'[a-z]+\d*', s['nodelist']).group(0)
        main, steps = p['main'][1], int(p['Propagate'][0])
        cpuh = s['cpu'] / 3600
        if timer:
            count, avg = p[timer]
            herm = [f'{avg:.0f} ({int(count)} x {avg / count:.1f})', f'{100 * avg / main:.1f} %',
                    f'{cpuh * avg / main:.1f}']
        else:
            herm = ['-', '-', '-']
        rows.append([label, f'{s["nodes"]} {kind}', f'{s["threads"]}', f'{s["wall"] / 3600:.2f}', f'{steps}',
                     f'{cpuh:.1f}'] + herm)
    caption = ('Cost of the reconnection runs: CPU-h = walltime x allocated hardware threads (all threads used); Hermite '
               'CPU-h = CPU-h x Hermite share of the main timer (phiprof). The runs used different nodes, so walltimes '
               'and CPU-hours are not one to one between them.')
    return header, rows, caption


def as_text(header, rows, caption):
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = lambda r: '  '.join(str(x).ljust(n) for x, n in zip(r, w))
    return '\n'.join([caption, line(header), '  '.join('-' * n for n in w)] + [line(r) for r in rows])


def as_latex(header, rows, caption):
    esc = lambda s: str(s).replace('%', r'\%').replace('_', r'\_')
    return '\n'.join([r'\begin{table}', r'\centering', r'\caption{' + esc(caption) + '}',
                      r'\begin{tabular}{l' + 'r' * (len(header) - 1) + '}', r'\toprule',
                      ' & '.join(esc(h) for h in header) + r' \\', r'\midrule']
                     + [' & '.join(esc(x) for x in r) + r' \\' for r in rows]
                     + [r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])


################################
#########    MAIN    ###########
################################

def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--file', type=int, default=FILE)
    args = p.parse_args()
    os.makedirs(PLOTDIR, exist_ok=True)
    labels = list(RUNS)
    sc = scales(read_cfg(RUNS[labels[0]]))
    print(f'vA = {sc["va"] / 1e3:.1f} km/s, B0 vA = {sc["e0"] * 1e6:.1f} uV/m, 1/Omega_ci = {1 / sc["omega"]:.2f} s')

    n = min(n_bulk(d) for d in RUNS.values())
    snaps = {k: [read_fields(d, i) for i in range(n)] for k, d in RUNS.items()}
    t = np.array([s['t'] for s in snaps[labels[0]]])
    dt = np.abs(np.array([s['t'] for s in snaps[labels[1]]]) - t)
    print(f'{n} bulk files; largest time offset between the runs {dt.max():.3f} s')

    # VDFs
    fo = snaps[labels[0]][args.file]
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

    # time series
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

    # maps
    save(maps_figure(fo, snaps[labels[1]][args.file]), 'rec_maps')

    # tables
    tables = [compression_table(), performance_table()]
    out = os.path.join(PLOTDIR, 'rec_tables.tex')
    with open(out, 'w') as fh:
        fh.write('% written by publication/reconnection_comparison.py; needs \\usepackage{booktabs}\n')
        fh.write('\n'.join(as_latex(*tb) for tb in tables))
    for tb in tables:
        print('\n' + as_text(*tb))
    print(f'\nsaved -> {out}')


if __name__ == '__main__':
    main()
