import numpy as np
import vdf_tools as vt
import mlp

# Forward saves what backward needs
# Backward get dLoss/dy - returns dLoss/dx. Stores dW and dB

class Linear:
    def __init__(self,n_in,n_out):
        self.W = np.random.randn(n_in, n_out)*np.sqrt(1/n_in)
        self.B = np.zeros(n_out)
    def forward(self, x):
        self.x = x
        z = x @ self.W + self.B
        return z
    def backward(self, g):        
        self.dW = self.x.T @ g
        self.dB = g.sum(0) 
        return g @ self.W.T

class Tanh:
    def forward(self, x):
        self.a = np.tanh(x)
        return self.a
    def backward(self, g):
        return g*(1 - self.a**2)

class MSE:   
    def forward(self,pred,y):
        self.diff=(pred - y)
        return 0.5*np.mean( self.diff**2 )
    def backward(self):
        return self.diff/self.diff.size

class Sequential:
    def __init__(self, *layers):
        self.layers = layers
    def forward(self,x):
        for layer in self.layers:
            x=layer.forward(x)
        return x
    def backward(self, g):
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g
    def linears(self):
        return [l for l in self.layers if isinstance(l, Linear)]


class Adam:
    def __init__(self,  lr=0.01, dr1=0.9 , dr2=0.99, eps=1e-8 ):
        self.lr, self.dr1, self.dr2, self.eps = lr, dr1, dr2, eps
        self.t = 0

    def step(self,net):
        self.t +=1
        for l in net.linears():
            if not hasattr(l, "mW"):
                l.mW, l.mB = np.zeros_like(l.W), np.zeros_like(l.B)
                l.vW, l.vB = np.zeros_like(l.W), np.zeros_like(l.B)

            l.mW = self.dr1* l.mW + (1-self.dr1) * l.dW
            l.mB = self.dr1* l.mB + (1-self.dr1) * l.dB
            l.vW = self.dr2* l.vW + (1 - self.dr2) * l.dW**2
            l.vB = self.dr2* l.vB + (1 - self.dr2) * l.dB**2

            mW, mB = l.mW/(1 - self.dr1**self.t), l.mB/(1 - self.dr1**self.t)
            vW, vB = l.vW/(1 - self.dr2**self.t), l.vB/(1 - self.dr2**self.t)

            l.W -= self.lr * mW / (np.sqrt( vW ) + self.eps)
            l.B -= self.lr * mB / (np.sqrt( vB ) + self.eps)


def save_net( path, net, mu, std, std_y,  features):
    arrays = {}
    for i, l in enumerate(net.linears()):
        arrays[f"W{i}"], arrays[f"B{i}"] = l.W, l.B
    np.savez(path, mu=mu, sd=std, sd_y=std_y, features=np.array(features), **arrays)

def load_net(path):
    d = np.load(path)
    n = sum( k.startswith("W") for k in d.files)
    layers = []
    for i in range(n):
        lin = Linear(*d[f"W{i}"].shape)
        lin.W, lin.B = d[f"W{i}"], d[f"B{i}"]
        layers.append(lin)
        if i < n-1 :
            layers.append(Tanh())
    return Sequential(*layers), d["mu"], d["sd"], float(d["sd_y"]), list(d["features"])


def check_layer( layer, x):
    G = np.random.randn(*layer.forward(x).shape)
    f = lambda _ : np.sum(layer.forward(x)*G)
    layer.forward(x)
    gx = layer.backward(G)
    print('input', mlp.gradcheck(gx, f, x))
    if hasattr(layer, 'W'):
        print('W', mlp.gradcheck( layer.dW, f, layer.W), 'B', mlp.gradcheck( layer.dB, f, layer.B))

