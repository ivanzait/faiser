"""Shared code of the two-stream (TSI) scripts (tsi_vdf.py, tsi_final_state.py, tsi_tolerance.py): the run folder, the
VDF cell, reading the VDF of that cell in several runs, and drawing a vx-vy slice of a VDF. Writes nothing.
"""
import numpy as np
from common import RUNDIR, load
import matplotlib.pyplot as plt

TSI = f'{RUNDIR}/TSI'   # all two-stream runs (cfg two_stream_original.cfg: 256 cells in x, B0 = Bx)
CELL = 128              # spatial cell at the box centre: x = 12 700-12 800 km, the centre is its right edge
CMAP = plt.get_cmap('Spectral_r').copy()
CMAP.set_under('white')                                                  # f below the sparsity threshold
F_LABEL = r'$f$ [s$^3$ m$^{-6}$]'


def peak_index(cube):
    """(iz, iy, ix) of the maximum of f in cube[vz, vy, vx]."""
    return np.unravel_index(np.argmax(cube), cube.shape)


def read_vdf_row(runs, i):
    """The VDF of CELL in bulk file i of every run (runs: run label -> run directory, the first run is the reference),
    reduced to what a figure needs: {run label: dict(slice = f[vy, vx] on the vz plane through the peak of the
    reference VDF, v, sp_th, t, f_max, density, stored cells)}."""
    reference = list(runs)[0]
    row = {}
    for label, rundir in runs.items():
        vdf = load(rundir, i, CELL)
        if label == reference:                                           # the first run: sets the plane
            iz, _, _ = peak_index(vdf['cube'])
        row[label] = dict(slice=vdf['cube'][iz], v=vdf['v'], sp_th=vdf['sp_th'], t=vdf['t'], f_max=vdf['cube'].max(),
                          density=vdf['cube'].sum() * vdf['dv'] ** 3, stored=np.count_nonzero(vdf['cube']))
    return row


def draw_slice(ax, v, f_slice, norm):
    """Colour map of one slice f[vy, vx]; velocity cells that are not stored (f = 0) are left white."""
    shown = np.where(f_slice > 0, f_slice, np.nan)
    return ax.pcolormesh(v, v, shown, norm=norm, cmap=CMAP, shading='nearest', rasterized=True)
