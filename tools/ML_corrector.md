# Hermite corrector, learning and implementation plan

Everything in NumPy, written by hand. Each step adds one new piece, is tested on its own, and only then is used for the corrector.

## Ground rule

Every new piece with a hand-written backward gets a **numerical gradient check** before it is used anywhere. A wrong gradient never crashes, it just trains badly.

## Overview

| Step | New concept | Implement | Test before moving on | Corrector milestone |
|---|---|---|---|---|
| 0 | gradient check | `grad_check(f, params)` | on the current MLP | none |
| 1 | layers as modules | `Linear`, `Tanh`, `Sequential` with forward and backward | reproduces current MLP results exactly | same overfit as now |
| 2 | Adam | separate optimizer | trains faster than momentum on the same task | same, faster |
| 3 | set pooling | `Mean` over tokens, `Broadcast` to cells | gradient check | DeepSets corrector, context swap test |
| 4 | softmax | `Softmax` forward and backward | gradient check | none |
| 5 | cross-attention | single-head `CrossAttention` | gradient check, then toy task | none |
| 6 | full model | chunked cross-attention corrector | compare with steps 1 and 3 | generalizing corrector |
| 7 | transformer pieces | residuals, multi-head, LayerNorm, latents | each one against step 6 | only if step 6 plateaus |

## Step 0. Gradient check

Perturb one parameter by ±ε, compute (C₊ − C₋)/2ε, compare with the analytic gradient. About ten lines, used for every later step.

## Step 1. Layers as modules

Split backprop so each layer knows only itself. Forward saves what it needs. Backward receives dLoss/d(output) and returns dLoss/d(input). This is how PyTorch works inside, and it lets networks be plugged together later.

```python
class Linear:
    def __init__(self, n_in, n_out):
        self.W = np.random.randn(n_in, n_out) * np.sqrt(1 / n_in)
        self.b = np.zeros(n_out)
    def forward(self, x):
        self.x = x
        return x @ self.W + self.b
    def backward(self, g):                 # g = dLoss/d(output)
        self.dW = self.x.T @ g
        self.db = g.sum(0)
        return g @ self.W.T                # dLoss/d(input), passed to the layer before

class Tanh:
    def forward(self, x):
        self.a = np.tanh(x)
        return self.a
    def backward(self, g):
        return g * (1 - self.a ** 2)
```

`Sequential` calls the forwards in order and the backwards in reverse. The new thing compared with the current MLP is the returned input gradient, `g @ self.W.T`.

Done when the current single-VDF overfit runs on the new classes with identical results.

## Step 2. Adam

About ten lines, a running mean and a running squared mean of each gradient. Makes everything after this much less sensitive to lr, which matters once attention is involved.

## Step 3. Set pooling (DeepSets)

Two tiny layers carry the whole idea.

- `Mean` averages over tokens. Backward hands g/K to every token.
- `Broadcast` copies z to all C cells. Backward sums the C gradients back into one.

Model: MLP_t on coefficient tokens → Mean → Broadcast → concat with cell features → MLP_out. First model that reads the spectrum as a sequence of any length.

Context swap test: evaluate each test VDF with the spectrum of another VDF. If DIFF gets clearly worse, the model really uses the context.

## Step 4. Softmax

The backward is one line, but it is the one most often written wrong. Own step, own gradient check.

## Step 5. Cross-attention

Q, K, V, softmax and A·V, built from pieces already tested.

| Step | Operation | Shape |
|---|---|---|
| embed cells | E = MLP_c(x) | (C, d) |
| embed tokens | H = MLP_t(t) | (K, d) |
| queries, keys, values | Q = E W_Q, Kt = H W_K, V = H W_V | (C, d), (K, d), (K, d) |
| attention weights | A = softmax_k(Q Ktᵀ / √d) | (C, K), each row sums to 1 |
| what each cell gathers | Z = A V | (C, d) |
| correction | r = MLP_out([E, Z]) | (C, 1) |

No parameter depends on C or K, so any VDF size and any N work.

```python
def softmax(S):
    S = S - S.max(axis=1, keepdims=True)          # numerical safety
    e = np.exp(S)
    return e / e.sum(axis=1, keepdims=True)

def cross_attention(E, H, WQ, WK, WV):
    """E (C,d) cell embeddings, H (K,d) token embeddings -> Z (C,d)."""
    Q, Kt, V = E @ WQ, H @ WK, H @ WV
    A = softmax(Q @ Kt.T / np.sqrt(Q.shape[1]))   # (C,K): how much cell i listens to token k
    return A @ V
```

Link to physics: the Hermite series ĝ_i = Σ_k ψ_k(ξ_i) c_k has the same structure A·V with fixed weights ψ_k(ξ_i). Attention learns the weights.

**Toy task first:** learn the Hermite reconstruction itself (cells query coefficient tokens, target ĝ). The exact answer is known, so if attention cannot learn it, it will not learn the correction either.

## Step 6. Full corrector

Replace the toy target with the residual. Process cells in chunks of about 4096 (exact, since cells do not interact). If still too slow, compress the K tokens into about 256 learned latents first (Perceiver).

Compare held-out DIFF against the pointwise MLP (step 1) and DeepSets (step 3) on the same test VDFs.

## Step 7. Transformer pieces (only if needed)

Residual connections, multi-head attention, LayerNorm, latent bottleneck, self-attention among velocity blocks. Each one tested against step 6.

## Tokens

- Cell token: x_i = (ξx, ξy, ξz, ĝ)
- Spectrum token: t_k = (l, m, n, c), with (l, m, n) the orders along (z, y, x)

Positional information enters only through these coordinates. Attention by itself knows nothing about geometry.
