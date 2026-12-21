import os, sys, argparse
import numpy as np
import os, sys
sys.path.insert(0, "/home/ivanzait/analysator")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytools as pt

import mlp
import matplotlib.pyplot as plt
import vdf_tools as vt

FEATURES = ["xi", "g", "delta_P"]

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

        Xt, Yt, meta_t =  mlp.build_xy(cellid, reader, all_spectra_data , vlim, vlen, FEATURES, pop="proton")
        idx = np.random.choice(len(Xt), min(10000,len(Xt)) , replace=False)
        X.append(Xt[idx]), Y.append(Yt[idx])

    return np.vstack(X), np.vstack(Y)



#### main
def main():

    RUN_DIR = '/home/ivanzait/proj/RUNS/TSI/two_stream_original/'
    bulkfile = RUN_DIR + 'bulk.0000046.vlsv'
    cellid=64

    reader = pt.vlsvfile.VlsvReader(bulkfile)
    vlim, vlen, dv = vt.get_vdf_parameters(reader)

    RUN_DIR_HERMITE = '/home/ivanzait/proj/RUNS/TSI/two_stream_spectra_N42/'
    bulk_compressed = RUN_DIR_HERMITE + 'bulk_compressed.0000046.vlsv'
    r = pt.vlsvfile.VlsvReader(bulk_compressed)
    all_spectra_data = vt.read_spectra(r, pop="proton")
    
    t_range=[1]
    X,Y = build_xy_multi_t(RUN_DIR, RUN_DIR_HERMITE, t_range, FEATURES, cellid=32 )
    print('data loaded')
    
    XX, YY = X[:50], Y[:50]

    model = mlp.MultiLayerPerceptron(X.shape[1], Y.shape[1] , [64,32])
    L = len(model.W) - 1
    f = lambda _: model.cost(YY, model.feedforward(XX)[0][L])
    a, z = model.feedforward(XX)
    _, dW = model.backpropagation(XX, YY, a, z)
    for n in model.W:
        print( n, mlp.gradcheck( dW[n], f, model.W[n] )   )
    
   # model.train(X, Y, epochs=40, lr=0.05, bs=4096)
   # model.save_weights('test_weights.npz')

#    out_store = np.zeros((N, 1))
#    for i in range(np.size(X,0)):
#        out_store = model.feedforward(X)[1][len(model.W)-1]
    


if __name__== "__main__":
    main()
