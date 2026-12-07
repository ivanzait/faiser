"""
Reader for the Hermite spectra that Vlasiator writes instead of VDFs (`[Asterix] state = true, method = HERMITE`,
`[io] system_write_distribution_compressed = 1`; files `bulk_compressed.NNNNNNN.vlsv`).

Per population the file holds (see writeVelocityDistributionDataHermite in the Vlasiator fork, iowrite.cpp):
    CELLSWITHHERMITE  uint64        cell ids
    HERMITEORDER      uint32        number of shells kept, N
    HERMITEMETA       float32 x 5   ux, uy, uz [m/s], vth [m/s] (isotropic, sqrt(tr P / 3n)), Parseval delta
    HERMITECOEFFS     float32       ragged, N(N+1)(N+2)/6 per cell, shells s ascending, then l, m ascending, n = s-l-m;
                                    c[l, m, n] multiplies Hz_l Hy_m Hx_n; series of g = sqrt(f) on the sqrt(2)*vth basis
This is the convention of vdf_tools.adaptive_transform(..., sqrt_f=True), so vdf_tools.reconstruct_vdf_adaptive
rebuilds f from it.
"""
import numpy as np
import analysator as pt

from tools import vdf_tools as vt


def n_coeffs(order):
    """Number of coefficients in shells 0..order-1."""
    order = np.asarray(order, dtype=np.int64)
    return order * (order + 1) * (order + 2) // 6


def canonical_keys(order):
    """(l, m, n) of the coefficients of shells 0..order-1 in file order."""
    return [(l, m, s - l - m) for s in range(order) for l in range(s + 1) for m in range(s + 1 - l)]


class SpectraFile:
    """One bulk_compressed file: per-cell orders, meta and coefficients, read once."""

    def __init__(self, path, pop='proton'):
        self.path, self.pop = path, pop
        self.reader = pt.vlsvfile.VlsvReader(path)
        self.time = float(self.reader.read_parameter('time'))
        self.ids = np.atleast_1d(self.reader.read(name=pop, tag='CELLSWITHHERMITE')).astype(np.int64)
        self.order = np.atleast_1d(self.reader.read(name=pop, tag='HERMITEORDER')).astype(np.int64)
        self.meta = np.asarray(self.reader.read(name=pop, tag='HERMITEMETA'), dtype=np.float64).reshape(-1, 5)
        self.coeffs = np.asarray(self.reader.read(name=pop, tag='HERMITECOEFFS'), dtype=np.float64).ravel()
        self.offsets = np.concatenate([[0], np.cumsum(n_coeffs(self.order))])
        if self.offsets[-1] != self.coeffs.size:
            raise ValueError(f'{path}: {self.coeffs.size} coefficients, orders say {self.offsets[-1]}')
        self.index = {int(c): k for k, c in enumerate(self.ids)}

    @property
    def delta(self):
        return self.meta[:, 4]

    @property
    def coeff_bytes(self):
        """Bytes of the float32 coefficients per cell (meta, order and id add 32 bytes per cell)."""
        return n_coeffs(self.order) * 4

    def cell(self, cellid):
        """(order, u[3], vth, delta, {(l, m, n): c}) of one cell."""
        k = self.index[int(cellid)]
        N = int(self.order[k])
        c = self.coeffs[self.offsets[k]:self.offsets[k + 1]]
        return N, self.meta[k, :3].copy(), float(self.meta[k, 3]), float(self.meta[k, 4]), dict(zip(canonical_keys(N), c))

    def reconstruct(self, cellid, vlim, vlen, sp_th=None, mode='plain'):
        """
        f[iz, iy, ix] of one cell on the (vlim, vlen) mesh.
            mode='plain'   g = truncated series, f = g^2
            mode='hybrid'  as the Vlasiator roundtrip: Cesaro (C,1) mean defines the sparsity contour (>= sp_th),
                           plain series inside it, Cesaro values outside
        With sp_th, Vlasiator's block mask (blocks with a cell >= sp_th, plus one block around them) is applied.
        """
        N, u, vth, _, coeffs = self.cell(cellid)
        plain = vt.reconstruct_vdf_adaptive(coeffs, vlim, vlen, N, vth, u, sqrt_f=True)
        if mode == 'plain':
            return plain if sp_th is None else vt.apply_block_mask(plain, sp_th)
        if mode == 'hybrid':
            if sp_th is None:
                raise ValueError("mode='hybrid' needs sp_th")
            ces = vt.reconstruct_vdf_adaptive(vt.cesaro_coeffs(coeffs, N), vlim, vlen, N, vth, u, sqrt_f=True)
            return np.where(ces >= sp_th, plain, vt.apply_block_mask(ces, sp_th))
        raise ValueError(f'unknown mode {mode!r}')
