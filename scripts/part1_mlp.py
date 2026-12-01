import numpy as np
def mlp_train(X, y, widths, epochs=3000, lr=0.01, seed=0, mom=0.9, act="relu"):
    r = np.random.default_rng(seed)
    sizes = [X.shape[1]] + widths + [1]
    Ws = [r.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    bs = [np.zeros(b) for b in sizes[1:]]
    vW = [np.zeros_like(W) for W in Ws]; vb = [np.zeros_like(b) for b in bs]
    hist = []
    for ep in range(epochs):
        hs = [X]; zs = []
        for i, (W, b) in enumerate(zip(Ws, bs)):
            z = hs[-1] @ W + b; zs.append(z)
            hs.append(z if i == len(Ws) - 1 else (np.maximum(z, 0) if act == "relu" else np.tanh(z)))
        out = hs[-1][:, 0]; err = out - y
        hist.append(np.mean(err ** 2))
        g = (2 * err / len(y))[:, None]
        for i in range(len(Ws) - 1, -1, -1):
            gW = hs[i].T @ g; gb = g.sum(0)
            if i > 0:
                g = g @ Ws[i].T
                g = g * (zs[i - 1] > 0) if act == "relu" else g * (1 - np.tanh(zs[i - 1]) ** 2)
            vW[i] = mom * vW[i] - lr * gW; vb[i] = mom * vb[i] - lr * gb
            Ws[i] += vW[i]; bs[i] += vb[i]
    def pred(Xn):
        h = Xn
        for i, (W, b) in enumerate(zip(Ws, bs)):
            h = h @ W + b
            if i < len(Ws) - 1: h = np.maximum(h, 0) if act == "relu" else np.tanh(h)
        return h[:, 0]
    return pred, np.array(hist)

