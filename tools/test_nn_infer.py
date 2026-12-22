import os, sys, argparse
import numpy as np
import os, sys
sys.path.insert(0, "/home/ivanzait/analysator")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytools as pt

import mlp
import matplotlib.pyplot as plt
import vdf_tools as vt
import network as nn

from matplotlib.colors import LogNorm
plt.rcParams["text.usetex"] = False


def sparse_to_cube(ijk, values, vlen):
    cube = np.zeros((vlen, vlen, vlen), dtype=np.float64)
    cube[ijk[:, 2], ijk[:, 1], ijk[:, 0]] = values
    return cube

def reconstruct_corrected(model, X, ijk, s, vlen):
    g_corr = X[:, 4] + model.predict(X)[:, 0]
    return sparse_to_cube(ijk, (s * g_corr) ** 2, vlen)


def main():

    RUN_DIR = '/home/ivanzait/proj/RUNS/TSI/two_stream_original/'
    bulkfile = RUN_DIR + 'bulk.0000017.vlsv'
    cellid=32

    reader = pt.vlsvfile.VlsvReader(bulkfile)
    vlim, vlen, dv = vt.get_vdf_parameters(reader)

    RUN_DIR_HERMITE = '/home/ivanzait/proj/RUNS/TSI/two_stream_spectra_N42/'
    bulk_compressed = RUN_DIR_HERMITE + 'bulk_compressed.0000017.vlsv'
    reader_compressed = pt.vlsvfile.VlsvReader(bulk_compressed)
    all_spectra_data = vt.read_spectra(reader_compressed, pop="proton")

    FEATURES = list(np.load("test_weights.npz")["features"])
    X,Y,meta =mlp.build_xy(cellid, reader, all_spectra_data , vlim, vlen, FEATURES)

   ## model = nn.Sequential( X.shape[1], Y.shape[1] , [128, 64] )
    net, mu, sd, sd_y, FEATURES = nn.load_net("nn_weights.npz")
    X, Y, meta = mlp.build_xy(cellid, reader, all_spectra_data, vlim, vlen, FEATURES)

    r = net.forward((X - mu) / sd)[:, 0] * sd_y
    print("DIFF", np.linalg.norm(Y[:, 0] - r) / np.linalg.norm(Y))


    f_orig = sparse_to_cube(meta["ijk"], meta["f"], vlen)
    f_reco = sparse_to_cube(meta["ijk"], (meta["s"] * meta["g_hat"]) ** 2, vlen)
    f_corr = sparse_to_cube(meta["ijk"], (meta["s"] * (meta["g_hat"] + r)) ** 2, vlen)

    c, top = vlen // 2, f_orig.max()
    fig, ax = plt.subplots(4, 1, figsize=[6, 12])
    for a, f in zip(ax, [f_orig, f_reco, f_corr]):
        a.pcolormesh(np.ma.masked_less_equal(f[:, c, :], 0), norm=LogNorm(top * 1e-6, top))
    for f, lab in zip([f_orig, f_reco, f_corr], ["orig", "reco", "corr"]):
        ax[3].plot(f[c, c, :], label=lab)
        ax[3].set(yscale="log", ylim=(top * 1e-6, top * 2))
        ax[3].legend()
    plt.savefig("NN_plot.png")
    print(' saved ---- NN_plot.png')

if __name__ == '__main__':
    main()
