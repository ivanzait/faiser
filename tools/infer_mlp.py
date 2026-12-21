import os, sys, argparse
import numpy as np
import os, sys
sys.path.insert(0, "/home/ivanzait/analysator")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytools as pt

import mlp
import matplotlib.pyplot as plt
import vdf_tools as vt
import tool_plot as tp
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
    bulkfile = RUN_DIR + 'bulk.0000055.vlsv'
    cellid=32

    reader = pt.vlsvfile.VlsvReader(bulkfile)
    vlim, vlen, dv = vt.get_vdf_parameters(reader)

    RUN_DIR_HERMITE = '/home/ivanzait/proj/RUNS/TSI/two_stream_spectra_N42/'
    bulk_compressed = RUN_DIR_HERMITE + 'bulk_compressed.0000055.vlsv'
    reader_compressed = pt.vlsvfile.VlsvReader(bulk_compressed)
    all_spectra_data = vt.read_spectra(reader_compressed, pop="proton")
 
    FEATURES = list(np.load("test_weights.npz")["features"])
    X,Y,meta =mlp.build_xy(cellid, reader, all_spectra_data , vlim, vlen, FEATURES)
    model = mlp.MultiLayerPerceptron(X.shape[1], Y.shape[1] , [128, 64] )
    model.load_weights('test_weights.npz')
  
    DELTA = model.predict(X)[:, 0]

    f_orig = sparse_to_cube( meta['ijk'], meta['f'], vlen)
    f_reco = sparse_to_cube( meta['ijk'], (meta["s"] * meta["g_hat"])**2,  vlen) 
    f_corr = sparse_to_cube( meta["ijk"], (meta["s"] * (meta["g_hat"] + DELTA)) ** 2, vlen)

    DIFF = np.linalg.norm(Y[:, 0] - DELTA) / np.linalg.norm(Y)
    print( 'DIFF =' , DIFF)

    DELTA = model.predict(X)[:, 0]
    DIFF = np.linalg.norm(Y[:, 0] - DELTA) / np.linalg.norm(Y)
    print("DIFF =", DIFF)
    print("Y", Y.mean(), Y.std(), " DELTA", DELTA.mean(), DELTA.std())


    fig, ax = plt.subplots(4, 1, figsize=[9, 12])
    norm = LogNorm(f_orig.max() * 1e-6, f_orig.max())
    for a, f in zip(ax, [f_orig, f_reco, f_corr]):
        a.pcolormesh(np.ma.masked_less_equal(f[:, vlen//2, :], 0), norm=norm)
    c = vlen // 2
    for f, lab in zip([f_orig, f_reco, f_corr], ["orig", "reco", "corr"]):
        ax[3].plot(f[c, c, :], label=lab)
    ax[3].set_yscale("log")
    ax[3].set_ylim(f_orig.max() * 1e-6, f_orig.max() * 2)
    ax[3].legend()
    plt.savefig('check_reco.png')
    
    print(cellid, X.shape, X.dtype, X.sum(), Y.sum())

if __name__ == '__main__':
    main()
