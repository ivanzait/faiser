import os, sys, argparse
import numpy as np
import os, sys
sys.path.insert(0, "/home/ivanzait/analysator")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytools as pt

import mlp
import matplotlib.pyplot as plt
import vdf_tools as vt

## load hermite cell

def load_sparse_vdf(cellid, reader, vlim, dv, pop="proton"):

    vdf = reader.read_velocity_cells(cellid, pop)
    vcellids = np.fromiter(vdf.keys(), dtype=np.int64)
    order = np.argsort(vcellids)                      # reproducible ordering
    vcellids = vcellids[order]
    f = np.fromiter(vdf.values(), dtype=np.float64)[order]

    v = reader.get_velocity_cell_coordinates(vcellids)
    ijk = np.round((v + vlim - dv / 2) / dv).astype(np.int32)

    return {"v": v, "ijk": ijk, "f": np.clip(f, 0.0, None)}


## READ HERMITE

def canonical_keys(order):
    """(l, m, n) of the coefficients of shells 0..order-1 in file order."""
    return [(l, m, s - l - m) for s in range(order) for l in range(s + 1) for m in range(s + 1 - l)]

def n_coeffs(order):
    """Number of coefficients per cell, same convention as canonical_keys."""
    return np.array([len(canonical_keys(int(N))) for N in np.atleast_1d(order)], dtype=np.int64)

def read_spectra(reader, pop="proton"):
    """All Hermite data of one bulk_compressed file, read once."""
    ids    = np.atleast_1d(reader.read(name=pop, tag="CELLSWITHHERMITE")).astype(np.int64)
    order  = np.atleast_1d(reader.read(name=pop, tag="HERMITEORDER")).astype(np.int64)
    meta   = np.asarray(reader.read(name=pop, tag="HERMITEMETA"), dtype=np.float64).reshape(-1, 5)
    coeffs = np.asarray(reader.read(name=pop, tag="HERMITECOEFFS"), dtype=np.float64).ravel()

    start = np.concatenate([[0], np.cumsum(n_coeffs(order))])
    assert start[-1] == coeffs.size, f"{reader.file_name}: coefficient count mismatch"

    return {"ids": ids, "order": order, "u": meta[:, :3], "vth": meta[:, 3], "delta": meta[:, 4],
            "coeffs": coeffs, "start": start, "row": {int(c): k for k, c in enumerate(ids)}}


def get_cell_spectra(S, cellid):
    """Spectrum of one spatial cell."""
    k = S["row"][int(cellid)]
    N = int(S["order"][k])
    return {"N": N, "u": S["u"][k], "vth": S["vth"][k], "delta": S["delta"][k],
            "lmn": np.array(canonical_keys(N)),              # (K,3)
            "c":   S["coeffs"][S["start"][k]:S["start"][k + 1]]}   # (K,)


### DATA packing for ML
def transform_v_coordinates(v, vth, u):
    return (np.asarray(v) - np.asarray(u)[None, :]) / (np.sqrt(2.0) * vth)


def eval_g_on_cells(cell, ijk, vlim, vlen):
    """Signed g_N = truncated sqrt(f) series at the stored cells."""
    coeffs = dict(zip(map(tuple, cell["lmn"]), cell["c"]))
    cube = vt.reconstruct_vdf_adaptive(coeffs, vlim, vlen, cell["N"],
                                       np.sqrt(2) * cell["vth"], cell["u"], sqrt_f=False)
    assert np.all((ijk >= 0) & (ijk < vlen)), "stored cells outside the reconstruction mesh"
    return cube[ijk[:, 2], ijk[:, 1], ijk[:, 0]]

def build_xy(cellid, vdf_reader, S, vlim, vlen, pop="proton"):
    dv = 2.0 * vlim / vlen
    vdf  = load_sparse_vdf(cellid, vdf_reader, vlim, dv, pop)
    spec = get_cell_spectra(S, cellid)
    vth, N, delta = spec["vth"], spec["N"], spec["delta"]
    xi = transform_v_coordinates(vdf["v"], vth, spec["u"])
    g  = eval_g_on_cells(spec, vdf["ijk"], vlim, vlen)
    s  = np.sqrt(np.sum(spec["c"] ** 2) / vth ** 3)
    g_hat = g / s
    Y = (np.sqrt(vdf["f"]) / s - g_hat)[:, None]
    xi_N = np.sqrt(2 * N + 1)
    rho  = np.linalg.norm(xi, axis=1) / xi_N
    C = len(g)
    X = np.column_stack([xi, rho, g_hat,
                         np.full(C, dv / vth),
                         np.full(C, xi_N),
                         np.full(C, delta)])
    return X, Y



def build_xy_multi_t(vlsv_dir, hermite_dir, t_range, FEATURES, cellid=32 ):
    X,Y = [],[]
    for t in t_range:

        vlsvfile = vlsv_dir + 'bulk.' + str(t).zfill(7) + '.vlsv'
        reader = pt.vlsvfile.VlsvReader(vlsvfile)
        vlim, vlen, dv = vt.get_vdf_parameters(reader)

        hermitefile = hermite_dir + 'bulk_compressed.' + str(t).zfill(7) + '.vlsv'
        reader_hermite = pt.vlsvfile.VlsvReader(hermitefile)
        all_spectra_data = vt.read_spectra(reader_hermite, pop="proton")
        print(t, vt.get_cell_spectra(all_spectra_data, cellid)["delta"])

        Xt, Yt, meta_t =  build_xy(cellid, reader, all_spectra_data , vlim, vlen, FEATURES, pop="proton")
        idx = np.random.choice(len(Xt), min(10000,len(Xt)) , replace=False)
        X.append(Xt[idx]), Y.append(Yt[idx])

    return np.vstack(X), np.vstack(Y)


RUN_DIR = '/home/ivanzait/proj/RUNS/TSI/two_stream_original/'
i = 40
bulkfile = RUN_DIR + 'bulk.0000046.vlsv'
cellid=64
reader = pt.vlsvfile.VlsvReader(bulkfile)
vlim, vlen, dv = vt.get_vdf_parameters(reader)

RUN_DIR_HERMITE = '/home/ivanzait/proj/RUNS/TSI/two_stream_spectra_N42/'
bulk_compressed = RUN_DIR_HERMITE + 'bulk_compressed.0000046.vlsv'
r = pt.vlsvfile.VlsvReader(bulk_compressed)

all_spectra_data = read_spectra(r)
cell_spectra_data = get_cell_spectra(all_spectra_data, cellid )

c2, lmn, N = cell_spectra_data['c']**2, cell_spectra_data['lmn'],cell_spectra_data['N']
Projections3 = np.zeros([3,N])
for a in range(3):
    o1, o2 = (a + 1) % 3, (a+2)%3
    np.add.at(Projections3[a], lmn[:, a], c2* (1 + lmn[:,o1]/N)*(1 + lmn[:,o2]/N ) ) ## weighted projections
Projections3/=Projections3.sum(axis=1, keepdims=True)
P_int_weighted = (Projections3*np.arange(N)).sum(1)/N ## here we integrate each projection with weight proportional to the distance along the axis
print(P_int_weighted)
print('C2:', c2)

d = load_sparse_vdf(cellid, reader, vlim, dv, pop="proton")

X,Y = build_xy(cellid, reader, all_spectra_data , vlim, vlen, pop="proton")
print(np.shape( X))


