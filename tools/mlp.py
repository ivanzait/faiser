import numpy as np
import vdf_tools as vt

class MultiLayerPerceptron:

    def __init__(self, N_inputs, N_output, Nhidden ):                        
        self.W = {}
        self.B = {}

        if type(Nhidden) == int:
            Nhidden = [Nhidden]        
        NW = len(Nhidden)  

        def init_weights(Nin, Nout):
            return np.random.randn(Nin, Nout) * np.sqrt(1 / Nin)   # Xavier

        def init_bias(Nout):
            return np.zeros(Nout)

        ### initialize weights and biases
        for n in range(NW+1):
            if n == 0:
                    Nin = N_inputs
                    Nout = Nhidden[n]                                                
            elif n == NW:
                    Nin = Nhidden[n-1]
                    Nout = N_output                        
            else:
                    Nin = Nhidden[n-1]
                    Nout = Nhidden[n]
            w = init_weights(Nin,Nout)            
            b = init_bias(Nout)
            
            #print('init W len', len(self.W))
            self.W[n] = w
            self.B[n] = b

        
        self.VW = {i: np.zeros_like(w) for i, w in self.W.items()}
        self.VB = {i: np.zeros_like(b) for i, b in self.B.items()}
            
            
    def activation(self,F):
        return np.tanh(F)

    def activation_derivative(self,F):
        return 1 - np.tanh(F)**2

    def cost(self, Y, aO):        
        return 0.5*np.mean((Y - aO)**2)
    
    def cost_derivative_over_activation(self, Y, aO):        
        return ( aO - Y )

    def feedforward(self,X):                
        a,z ={},{}
        L = len(self.W) - 1
        prev = X
        for n in range(L+1 ):
             z[n] = prev @ self.W[n]+ self.B[n]
             a[n] = z[n] if n == L else self.activation(z[n])
             prev = a[n]
        return  a, z


    def backpropagation(self, X, Y, a, z, w=1):
        deltas,deltaW = {},{}
        B= X.shape[0]
        L = len(a)-1             
#        deltas[L] = self.cost_derivative_over_activation( Y, a[L] ) * self.activation_derivative( z[L] )
        deltas[L] = (a[L] - Y)*w
        for i in range(L, -1,-1):
            if i < L:
                deltas[i] = (deltas[i+1] @ self.W[i+1].T) * self.activation_derivative(z[i])
            a_prev = X if i == 0 else a[i-1]
            deltaW[i] = a_prev.T @ deltas[i]/B
        return deltas, deltaW


    def update_weights(self, deltaW, lr, momentum=0.9):
        for i in range(len(deltaW)):
            self.VW[i] = momentum * self.VW[i] - lr * deltaW[i]
            self.W[i] += self.VW[i]


    def update_biases(self, deltas, lr, momentum=0.9):
        for i in range(len(self.B)):
            self.VB[i] = momentum * self.VB[i] - lr * deltas[i].mean(axis=0)
            self.B[i] += self.VB[i]


    def train(self, X, Y, epochs=10, lr = 0.01, bs=16, standardize=True, w = None):
        if standardize:
            self.mu, self.sd, self.sd_y = X.mean(0), X.std(0)+1e-14 , Y.std(0)+1e-14
            self.sd[self.sd < 1e-8] = 1.0
        else:
            self.mu, self.sd, self.sd_y = 0.0, 1.0, 1.0
        Xs = (X - self.mu)/self.sd
        Ys = Y/self.sd_y
        N = X.shape[0]
        w = np.ones(len(X)) if w is None else w / w.mean()
        for _ in range(epochs):
            perm = np.random.permutation(N)
            loss_sum = 0.0
            for i in range( 0, N, bs ):
                idx = perm[i:i+bs]
                a,z = self.feedforward(Xs[idx])
                loss_sum += self.cost(Ys[idx], a[len(a) - 1]) * len(idx)
                deltas, deltaW = self.backpropagation(Xs[idx], Ys[idx], a, z)
                self.update_weights(deltaW, lr=lr)
                self.update_biases(deltas, lr=lr)
            if _ % 2 ==0:
                print( 'epoch:', _ , ';   Cost ' , loss_sum/N )


    def predict(self, X):
        a, _ = self.feedforward((X - self.mu) / self.sd)
        return a[len(self.W) - 1] * self.sd_y 

    def save_weights(self, filename, features=()):        
        np.savez(filename, W=self.W, B=self.B, mu=self.mu, sd=self.sd, sd_y=self.sd_y, features=np.array(features) )


    def load_weights(self, filename):
        data = np.load(filename, allow_pickle = True)
        self.W = data['W'].item()
        self.B = data['B'].item()
        self.mu, self.sd, self.sd_y = data["mu"], data["sd"], data["sd_y"]
        self.features = list(data["features"]) if "features" in data else None

##### MULTI LAYER PERCEPTION CLASS END


def num_grad( f,x, eps=1e-6):
    gradf = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        xo = x[i]
        x[i] = xo - eps; fl = f(x)
        x[i] = xo + eps; fr = f(x)
        gradf[i] = 0.5*(fr - fl)/eps
        x[i]=xo
    return gradf

def gradcheck(anal_grad, f, x, eps=1e-5, tol=1e-4):    
    num = num_grad( f,x, eps)
    rel_err = np.abs(anal_grad - num ) / np.maximum(np.abs(anal_grad) + np.abs(num), 1e-12)
    return rel_err.max() < tol ,rel_err.max() 



##### FEATURES #######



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


# features use compressed data only (spectrum + mesh), never f
FEATURE_FN = {
    "xi": lambda c: c["xi"],        # 3 columns
    "g":  lambda c: c["g"],
    "delta_P":  lambda c: np.full(len(c["g"]), c["delta_P"]),
}

def build_xy(cellid, vdf_reader, S, vlim, vlen, features, pop="proton"):
    dv = 2.0 * vlim / vlen
    vdf  = vt.load_sparse_vdf(cellid, vdf_reader, vlim, dv, pop)
    spec = vt.get_cell_spectra(S, cellid)
    s = np.sqrt(np.sum(spec["c"] ** 2) / spec["vth"] ** 3)

    c = {"xi": transform_v_coordinates(vdf["v"], spec["vth"], spec["u"]),
         "g":  eval_g_on_cells(spec, vdf["ijk"], vlim, vlen) / s,
         "delta_P": vt.get_cell_spectra(S, cellid)["delta"],
         }

    X = np.column_stack([FEATURE_FN[k](c) for k in features])
    q = np.sqrt(vdf["f"]) / s
    Y = (q - c["g"])[:, None]
    return X, Y, {"ijk": vdf["ijk"], "f": vdf["f"], "s": s, "g_hat": c["g"], "q": q}








