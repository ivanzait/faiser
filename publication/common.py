"""Shared code of the publication scripts. Folder rule: one figure (or one table file) per script, the script named
after its output (rec_fields.py writes PLOTDIR/rec_fields.png and .pdf); shared code lives in *common.py modules,
which write nothing.

Here: PRL figure style and widths, run and plot directories, saving, panel letters, and one dense VDF from a bulk file.
Import it before matplotlib.pyplot: it selects the Agg backend and sets the rcParams.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import analysator as pt
from tools import vdf_tools as vt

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
PLOTDIR = os.path.join(os.path.dirname(__file__), '..', 'plots', 'publication')


def load(rundir, i, cellid):
    """Dense VDF of one cell of bulk file i with its velocity mesh, sp_th and t."""
    reader = pt.vlsvfile.VlsvReader(os.path.join(rundir, f'bulk.{i:07d}.vlsv'))
    vlim, vlen, dv = vt.get_vdf_parameters(reader)
    cube = vt.build_cube(cellid, reader, vlim, vlen, dv).astype(np.float64)
    return dict(cube=cube, v=vt.velocity_axis(vlim, vlen, dv) / 1e3, dv=dv, sp_th=vt.get_sparse_threshold(reader),
                t=float(reader.read_parameter('time')))


def window(slices, v):
    """(vx range, vy range) [km/s] of the stored cells (f != 0) of all slices, half a cell outside the outer cells."""
    stored = np.any([s != 0 for s in slices], axis=0)
    iy, ix = np.nonzero(stored)
    half = 0.5 * (v[1] - v[0])
    return (v[ix.min()] - half, v[ix.max()] + half), (v[iy.min()] - half, v[iy.max()] + half)


def letter(ax, i):
    """Panel letter (a), (b), ... at the top left, above the axes."""
    ax.set_title(f'({"abcdefghijklmnopqrstuvwxyz"[i]})', loc='left')


def save(fig, name):
    """PLOTDIR/name.png and .pdf, then close the figure."""
    os.makedirs(PLOTDIR, exist_ok=True)
    for ext in ('png', 'pdf'):
        out = os.path.join(PLOTDIR, f'{name}.{ext}')
        fig.savefig(out)
        print(f'saved -> {out}')
    plt.close(fig)
