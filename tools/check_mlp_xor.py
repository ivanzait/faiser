import numpy as np
import mlp
import matplotlib.pyplot as plt


def gen_training_data(N):
    X = np.random.randn(N, 2)
    Y = np.random.randn(N, 1)
    for i in range(N):
        if X[i,0] > 0 and X[i,1] > 0:
            Y[i,0] = 0.9
        elif X[i,0] < 0 and X[i,1] < 0:
            Y[i,0] = 0.9
        elif X[i,0] > 0 and X[i,1] < 0:
            Y[i,0] = 0.1
        elif X[i,0] < 0 and X[i,1] > 0:
            Y[i,0] = 0.1
    return X, Y

#### main
def main():
    model = mlp.MultiLayerPerceptron(2, 1, [8,4])

    N = 80 ### N training samples
    X,Y = gen_training_data(N)
    model.train(X, Y, epochs=400, lr=0.005)

    out_store = np.zeros((N, 1))
    for i in range(np.size(X,0)):
        out_store = model.feedforward(X)[1][len(model.W)-1]

    ### plot
    fig = plt.figure(figsize=(8, 8))
    ax1=fig.add_axes([0.01,0.01,0.4,0.4])
    ax2=fig.add_axes([0.51,0.01,0.4,0.4])

    ax1.scatter(X[:,0], X[:,1], c=np.abs(Y), cmap="viridis")
    ax1.set_xlim([-2,2]), ax1.set_ylim ([-2,2])

    ax2.scatter(X[:,0], X[:,1], c=np.abs(out_store), cmap="viridis")
    ax2.set_xlim([-2,2]),  ax2.set_ylim ([-2,2])
    plt.savefig('mlp_check.png', dpi=150, bbox_inches="tight")

if __name__ == "__main__":
    main()
