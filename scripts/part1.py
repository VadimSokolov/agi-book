from common import *
from scipy import stats

# ================ Chapter 1
f, ax = fig()
x = np.linspace(0, 1, 400)
flips = RNG.random(200) < 0.62
for k, n in enumerate([0, 5, 20, 60, 200]):
    h = flips[:n].sum()
    ax.plot(x, stats.beta(1 + h, 1 + n - h).pdf(x), color=C[k], label=f"n = {n}")
ax.axvline(0.62, color=INK2, ls=":", lw=1)
ax.set_xlabel(r"success probability $\theta$"); ax.set_ylabel("posterior density")
ax.legend(); ax.set_title("Learning is updating: Beta posteriors for a coin")
save(f, "ch01_beta_learning")

f, ax = fig(5.4, 3.6)
ax.axis("off"); ax.grid(False)
pts = {"Algorithms": (0.5, 0.88), "Learning": (0.12, 0.12), "Architectures": (0.88, 0.12)}
sub = {"Algorithms": "proximal, EM, MCMC,\nMCTS, SGD", "Learning": "Bayes, priors,\nshrinkage, GBC",
       "Architectures": "KGAM, transformers,\nMoE, policy value nets"}
for i, (k, (a, b)) in enumerate(pts.items()):
    ax.add_patch(plt.Circle((a, b), 0.12, color=C[i], alpha=0.18, lw=0))
    ax.text(a, b + 0.02, k, ha="center", va="center", fontsize=11, color=INK)
    ax.text(a, b - 0.05, sub[k], ha="center", va="center", fontsize=7.5, color=INK2)
for (a, b), (c, d) in [((0.5, 0.88), (0.12, 0.12)), ((0.12, 0.12), (0.88, 0.12)), ((0.88, 0.12), (0.5, 0.88))]:
    ax.annotate("", xy=(c + (a - c) * 0.17, d + (b - d) * 0.17), xytext=(a + (c - a) * 0.17, b + (d - b) * 0.17),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
ax.text(0.5, 0.42, "AI", ha="center", va="center", fontsize=26, color=INK)
ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
save(f, "ch01_triangle")

f, ax = fig()
N = np.logspace(5, 12, 200)
L = (8.8e13 / N) ** 0.076
ax.loglog(N, L, color=C[0], label=r"$L(N)=(N_c/N)^{0.076}$")
D = np.logspace(7, 13, 200)
ax.loglog(D * 0.01, (5.4e13 / D) ** 0.095, color=C[1], label=r"$L(D)=(D_c/D)^{0.095}$, $D$ shifted")
ax.set_xlabel("parameters (or scaled tokens)"); ax.set_ylabel("test loss")
ax.legend(); ax.set_title("Power law scaling of test loss")
save(f, "ch01_scaling")

f, ax = fig()
cpx = np.linspace(0.5, 10, 200)
b2 = 4 / cpx ** 1.5; v = 0.05 * cpx ** 1.3
ax.plot(cpx, b2, label=r"bias$^2$"); ax.plot(cpx, v, label="variance"); ax.plot(cpx, b2 + v + 0.1, color=INK, label="risk")
ax.set_ylim(0, 3); ax.set_xlabel("model complexity"); ax.set_ylabel("error"); ax.legend()
ax.set_title("The classical bias variance tradeoff")
save(f, "ch01_biasvar")

# ================ Chapter 2
f, ax = fig()
t = np.linspace(-3, 5, 500)
pr = stats.norm(0, 1.2); lik = stats.norm(2.2, 0.8)
pv = 1 / (1 / 1.2 ** 2 + 1 / 0.8 ** 2); pm = pv * (2.2 / 0.8 ** 2)
ax.plot(t, pr.pdf(t), label="prior"); ax.plot(t, lik.pdf(t), label="likelihood")
ax.plot(t, stats.norm(pm, np.sqrt(pv)).pdf(t), color=C[2], label="posterior")
ax.fill_between(t, stats.norm(pm, np.sqrt(pv)).pdf(t), color=C[2], alpha=0.15)
ax.set_xlabel(r"$\theta$"); ax.legend(); ax.set_title("Prior times likelihood")
save(f, "ch02_prior_post")

f, ax = fig()
t = np.linspace(-6, 6, 500)
ax.plot(t, stats.norm.pdf(t), label="plug in normal")
for k, n in enumerate([3, 6, 15]):
    ax.plot(t, stats.t(n - 1, scale=np.sqrt(1 + 1 / n)).pdf(t), color=C[k + 1], label=f"predictive Student t, n = {n}")
ax.set_yscale("log"); ax.set_ylim(1e-5, 0.6); ax.legend(); ax.set_xlabel("standardized future value")
ax.set_title("Predictive tails versus plug in tails")
save(f, "ch02_predictive")

f, ax = fig()
w = np.linspace(0, 1.2, 300)
for k, (p, b) in enumerate([(0.55, 1), (0.6, 1), (0.53, 2)]):
    g = p * np.log1p(b * w) + (1 - p) * np.log(np.clip(1 - w, 1e-9, None))
    ax.plot(w, g, color=C[k], label=f"p = {p}, odds {b}:1")
    ws = (p * (b + 1) - 1) / b
    ax.plot(ws, p * np.log1p(b * ws) + (1 - p) * np.log(1 - ws), "o", color=C[k], ms=6)
ax.axhline(0, color=INK2, lw=0.8); ax.set_ylim(-0.15, 0.10); ax.set_xlim(0, 1)
ax.set_xlabel("fraction of wealth bet"); ax.set_ylabel("expected log growth")
ax.legend(); ax.set_title("Expected utility: the Kelly criterion")
save(f, "ch02_kelly")

f, ax = fig()
ns = np.arange(1, 501)
y = RNG.normal(1.0, 2.0, 500)
pmn = np.cumsum(y) / (ns + 1); psd = 2 / np.sqrt(ns + 1)
ax.plot(ns, pmn, color=C[0], label="posterior mean")
ax.fill_between(ns, pmn - 1.96 * psd, pmn + 1.96 * psd, color=C[0], alpha=0.2, label="95% credible band")
ax.axhline(1, color=INK2, ls=":"); ax.set_xscale("log"); ax.set_xlabel("sample size n"); ax.legend()
ax.set_title("Posterior concentration")
save(f, "ch02_concentration")

f, ax = fig()
nn = np.logspace(1, 6, 200)
for k, z in enumerate([1.96, 2.58, 3.29]):
    tau = 1.0
    bf = np.sqrt(1 + nn * tau ** 2) * np.exp(-0.5 * z ** 2 * nn * tau ** 2 / (1 + nn * tau ** 2))
    ax.semilogx(nn, bf / (1 + bf), color=C[k], label=f"z = {z}")
ax.set_xlabel("sample size n"); ax.set_ylabel(r"$P(H_0\mid$ data$)$"); ax.legend()
ax.set_title("Lindley's paradox at fixed z statistics")
save(f, "ch02_lindley")

# ================ Chapter 3
f, ax = fig()
def cantor(x, depth=12):
    out = np.zeros_like(x); scale = 0.5; xx = x.copy()
    done = np.zeros(x.shape, bool)
    for _ in range(depth):
        d = np.minimum(np.floor(xx * 3), 2)
        out += np.where(~done & (d >= 1), scale, 0)
        done |= d == 1
        xx = xx * 3 - d
        scale /= 2
    return out
x = np.linspace(0, 1, 3000)
ax.plot(x, cantor(x), color=C[0], label="Cantor staircase")
ax.plot(x, x ** 0.6 * 0.5 + 0.5 * cantor(x), color=C[1], label="strictly increasing inner function")
ax.set_xlabel("x"); ax.set_ylabel(r"$\psi(x)$"); ax.legend()
ax.set_title("Monotone inner functions of superposition type")
save(f, "ch03_inner")

g = np.linspace(-1, 1, 120); X1, X2 = np.meshgrid(g, g)
Y = np.sin(np.pi * X1 * X2) + 0.5 * X1 ** 2
Xf = np.c_[X1.ravel(), X2.ravel()]
def ridge_fit(m, seed=0):
    r = np.random.default_rng(seed)
    W = r.normal(size=(m, 2)); b = r.uniform(-1.5, 1.5, m)
    Z = Xf @ W.T + b
    feats = np.hstack([np.maximum(Z, 0), np.ones((len(Z), 1))])
    coef, *_ = np.linalg.lstsq(feats, Y.ravel(), rcond=None)
    return (feats @ coef).reshape(Y.shape)
f, axs = fig(5.6, 2.6, 1, 2)
for a, M, ttl in zip(axs, [Y, ridge_fit(60)], ["target $f(x_1,x_2)$", "sum of 60 ridge functions"]):
    cs = a.contourf(X1, X2, M, 20, cmap="viridis"); a.set_title(ttl); a.set_aspect("equal"); a.grid(False)
save(f, "ch03_ridge_approx")

f, ax = fig()
ms = [5, 10, 20, 40, 80, 160, 320, 640]
errs = [np.sqrt(np.mean((ridge_fit(m, s) - Y) ** 2)) for m in ms for s in [1]]
ax.loglog(ms, errs, "o-", color=C[0], label="random ridge features")
ax.loglog(ms, errs[0] * (np.array(ms) / 5) ** -0.5, ls="dashed", color=C[1], label=r"$m^{-1/2}$ reference")
ax.set_xlabel("number of terms m"); ax.set_ylabel("RMSE"); ax.legend()
ax.set_title("Approximation error with superposition width")
save(f, "ch03_error")

f, ax = fig()
x = np.linspace(-1, 1, 300)
for k, w in enumerate([0.5, 1.0, 2.0, 4.0]):
    ax.plot(x, np.tanh(w * (x - 0.2 * k)), color=C[k], label=f"tanh({w}(x - {0.2*k:.1f}))")
ax.legend(); ax.set_xlabel("$x$"); ax.set_title("Ridge functions along projections")
save(f, "ch03_ridges")

# ================ Chapter 4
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

xs = np.sort(RNG.uniform(-3, 3, 120)); ys = np.sin(2 * xs) + 0.3 * xs + RNG.normal(0, 0.2, 120)
xg = np.linspace(-3.5, 3.5, 400)
f, ax = fig()
ax.plot(xs, ys, "o", color=INK2, ms=3, alpha=0.6, label="data")
for k, w in enumerate([[8], [32, 32], [32, 32, 32]]):
    p, _ = mlp_train(xs[:, None], ys, w, epochs=2500, lr=0.003, seed=k)
    ax.plot(xg, p(xg[:, None]), color=C[k], label=f"ReLU net {w}")
ax.legend(); ax.set_xlabel("x"); ax.set_title("Deep ReLU fits of increasing depth")
save(f, "ch04_relu_depth")

f, ax = fig()
preds = []
for s in range(25):
    idx = RNG.random(120) < 0.8
    p, _ = mlp_train(xs[idx][:, None], ys[idx], [32, 32], epochs=1500, lr=0.003, seed=100 + s)
    preds.append(p(xg[:, None]))
P = np.array(preds)
ax.plot(xs, ys, "o", color=INK2, ms=3, alpha=0.5)
ax.plot(xg, P.mean(0), color=C[0], label="ensemble mean")
ax.fill_between(xg, np.percentile(P, 5, 0), np.percentile(P, 95, 0), color=C[0], alpha=0.2, label="90% band")
ax.legend(); ax.set_title("Stochastic ensembles give predictive uncertainty")
save(f, "ch04_ensemble")

f, ax = fig()
z = np.linspace(-4, 4, 400)
ax.plot(z, np.maximum(z, 0), label="ReLU"); ax.plot(z, np.tanh(z), label="tanh")
ax.plot(z, 1 / (1 + np.exp(-z)), label="sigmoid"); ax.plot(z, np.log1p(np.exp(z)), label="softplus")
ax.plot(z, z * stats.norm.cdf(z), label="GELU"); ax.set_ylim(-1.2, 4); ax.legend(); ax.set_title("Activation functions")
save(f, "ch04_activations")

f, ax = fig()
for k, (mom, lab) in enumerate([(0.0, "plain gradient descent"), (0.9, "heavy ball momentum 0.9"), (0.98, "momentum 0.98")]):
    _, h = mlp_train(xs[:, None], ys, [32, 32], epochs=2500, lr=0.002, seed=7, mom=mom)
    ax.semilogy(h, color=C[k], label=lab)
ax.set_xlabel("iteration"); ax.set_ylabel("training MSE"); ax.legend(); ax.set_title("Momentum accelerates training")
save(f, "ch04_momentum")

f, ax = fig()
t = np.linspace(-3, 3, 600)
ax.plot(t, 0.5 * stats.norm(0, 1).pdf(t), color=C[0], label="slab component")
ax.vlines(0, 0, 0.5, color=C[1], lw=3, label="spike at zero (mass 0.5)")
ax.plot(t, stats.laplace(0, 0.5).pdf(t) * 0.5, color=C[2], label="Laplace (lasso) prior")
ax.legend(); ax.set_title("Dropout as a spike and slab prior on weights"); ax.set_xlabel("weight")
save(f, "ch04_spikeslab")

# ================ Chapter 5
f, ax = fig()
b = np.linspace(-3, 3, 600)
ax.plot(b, b ** 2 / 2, label="ridge $\\beta^2/2$"); ax.plot(b, np.abs(b), label="lasso $|\\beta|$")
hs = -np.log(np.log1p(2 / b ** 2 + 1e-12)) + np.log(np.log1p(2))
ax.plot(b, hs, label="horseshoe (log scale proxy)")
ax.plot(b, (np.abs(b) > 1e-2).astype(float), label="$L_0$ count", lw=1.4)
ax.set_ylim(-2.5, 3.5); ax.legend(); ax.set_xlabel(r"$\beta$"); ax.set_title("Penalty functions")
save(f, "ch05_penalties")

f, ax = fig()
y = np.linspace(-6, 6, 400)
ax.plot(y, y, color=GRID, lw=1)
ax.plot(y, y / 2, label="ridge")
ax.plot(y, np.sign(y) * np.maximum(np.abs(y) - 1.5, 0), label="lasso")
from scipy import integrate
def hs_mean(yy):
    k = np.linspace(1e-4, 1 - 1e-4, 2000)
    w = k ** (-0.5) * (1 - k) ** (-0.5)
    lam2 = (1 - k) / k
    like = np.exp(-0.5 * yy ** 2 * k) * np.sqrt(k)
    post = w * like
    return yy * (1 - np.sum(k * post) / np.sum(post))
ax.plot(y, [hs_mean(v) for v in y], label="horseshoe posterior mean")
ax.plot(y, np.where(np.abs(y) > 2, y, 0), label="hard threshold ($L_0$)", lw=1.2)
ax.legend(); ax.set_xlabel("observation y"); ax.set_ylabel("estimate"); ax.set_title("Shrinkage profiles")
save(f, "ch05_profiles")

f, ax = fig()
k = np.linspace(0.005, 0.995, 400)
ax.plot(k, stats.beta(0.5, 0.5).pdf(k), label="horseshoe: Beta(1/2, 1/2)")
ax.plot(k, stats.beta(0.5, 1).pdf(k), label="Strawderman Berger: Beta(1/2, 1)")
ax.plot(k, stats.beta(1, 0.5).pdf(k), label="Beta(1, 1/2)")
ax.set_ylim(0, 4); ax.legend(); ax.set_xlabel(r"shrinkage weight $\kappa$"); ax.set_title("Priors on the shrinkage weight")
save(f, "ch05_kappa")

n, p = 100, 30
X = RNG.normal(size=(n, p)); bt = np.zeros(p); bt[:5] = [3, -2, 1.5, 1, -1]
yv = X @ bt + RNG.normal(size=n)
def lasso_cd(X, y, lam, b0=None, iters=200):
    b = np.zeros(X.shape[1]) if b0 is None else b0.copy(); nrm = (X ** 2).sum(0)
    r = y - X @ b
    for _ in range(iters):
        for j in range(X.shape[1]):
            r += X[:, j] * b[j]
            rho = X[:, j] @ r
            b[j] = np.sign(rho) * max(abs(rho) - lam, 0) / nrm[j]
            r -= X[:, j] * b[j]
    return b
lams = np.logspace(2.6, -1, 60); path = []; bb = None
for l in lams:
    bb = lasso_cd(X, yv, l, bb, 50); path.append(bb.copy())
path = np.array(path)
f, ax = fig()
for j in range(p):
    ax.plot(np.log10(lams), path[:, j], color=C[j] if j < 5 else GRID, lw=1.6 if j < 5 else 0.8)
ax.invert_xaxis(); ax.set_xlabel(r"$\log_{10}\lambda$"); ax.set_ylabel("coefficient"); ax.set_title("Lasso regularization path (coordinate descent)")
save(f, "ch05_lasso_path")

f, ax = fig()
theta = np.zeros(200); theta[:10] = RNG.choice([-1, 1], 10) * RNG.uniform(4, 8, 10)
yy = theta + RNG.normal(size=200)
idx = np.arange(200)
ax.plot(idx, yy, ".", color=GRID, ms=4, label="observations")
ax.plot(idx, theta, "o", color=INK, ms=3, label="truth")
ax.plot(idx, [hs_mean(v) for v in yy], "x", color=C[0], ms=4, label="horseshoe")
ax.plot(idx, np.sign(yy) * np.maximum(np.abs(yy) - np.sqrt(2 * np.log(200)), 0), "+", color=C[1], ms=5, label="lasso at universal threshold")
ax.set_xlim(-2, 60); ax.legend(ncol=2); ax.set_xlabel("index"); ax.set_title("Sparse means: signals survive, noise is crushed")
save(f, "ch05_sparse_means")
