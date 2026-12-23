import numpy as np
import network as nn
import mlp
import vdf_tools as vt

import os, sys
sys.path.insert(0, "/home/ivanzait/analysator")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytools as pt

from network import Linear, Tanh, Sequential, MSE, Adam

def sgd_step( net, lr=0.001, dr1=0.9, dr2=0.99 ):
    for l in net.linears():
        if not hasattr(l, "vW"):
            l.vW, l.vB = np.zeros_like(l.W),np.zeros_like(l.B)
        l.vW = mom*l.vW - lr*l.dW; l.W += l.vW
        l.vB = mom*l.vB - lr*l.dB; l.B += l.vB


FEATURES = ["xi", "g", "P_int_weighted"]

RUN_DIR = '/home/ivanzait/proj/RUNS/TSI/two_stream_original/'
bulkfile = RUN_DIR + 'bulk.0000012.vlsv'
cellid=32

reader = pt.vlsvfile.VlsvReader(bulkfile)
vlim, vlen, dv = vt.get_vdf_parameters(reader)

RUN_DIR_HERMITE = '/home/ivanzait/proj/RUNS/TSI/two_stream_spectra_N42/'
bulk_compressed = RUN_DIR_HERMITE + 'bulk_compressed.0000012.vlsv'
reader_h = pt.vlsvfile.VlsvReader(bulk_compressed)
all_spectra_data = vt.read_spectra(reader_h, pop="proton")

# data and standardization, as in the old class
#X, Y, meta = mlp.build_xy(cellid, reader, all_spectra_data, vlim, vlen, FEATURES)
t_range = [1, 4, 16, 32, 35, 40, 45, 50, 55, 60]
X, Y = mlp.build_xy_multi_t(RUN_DIR, RUN_DIR_HERMITE, t_range, FEATURES, cellid=32 )

mu, sd, sd_y = X.mean(0), X.std(0), Y.std()
sd[sd < 1e-8] = 1.0
Xs, Ys = (X - mu) / sd, Y / sd_y

np.random.seed(23)
idx = np.random.choice(len(X), min(60000, len(X)), replace=False)
net = Sequential(Linear(7, 128), Tanh(), Linear(128, 64), Tanh(), Linear(64, 1))
loss = MSE()

b_size = 4096
opt = Adam(lr=1e-2)
for ep in range(500):
    perm = np.random.permutation(idx)
    total = 0.0
    for i in range(0, len(perm), b_size):
        b = perm[i:i + b_size]
        total += loss.forward(net.forward(Xs[b]), Ys[b]) * len(b)
        net.backward(loss.backward())
        opt.step(net)
    if ep % 10 == 0:
        print(ep, total / len(idx))

# predict on all cells, back to Y units
r = net.forward(Xs)[:, 0] * sd_y                     
print("DIFF", np.linalg.norm(Y[:, 0] - r) / np.linalg.norm(Y))

nn.save_net('nn_weights.npz', net, mu, sd, sd_y, FEATURES)

##########################

#x = np.array([[1+0.1, 2.2 ,3.3, 4.4]])
#linlayer = nn.Linear(4,1)
#nn.check_layer(linlayer,x)
#nn.check_layer(nn.Tanh(), np.random.randn(5, 4))

############################

#net = nn.Sequential(Linear(4, 128), Tanh(), Linear(128, 64), Tanh(), Linear(64, 1))
#loss = nn.MSE()
#Xb, Yb = np.random.randn(50, 4), np.random.randn(50, 1)
#loss.forward(net.forward(Xb), Yb)
#net.backward(loss.backward())
#f = lambda _: loss.forward(net.forward(Xb), Yb)
#for l in net.linears():
#    print( mlp.gradcheck(l.dW, f, l.W), mlp.gradcheck(l.dB, f, l.B))

