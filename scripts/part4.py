from common import *
from scipy import stats
from scipy.interpolate import BSpline

# ================ Chapter 17 KGAM
def bspline_basis(z, lo, hi, nk=14, deg=3):
    t = np.r_[[lo] * deg, np.linspace(lo, hi, nk), [hi] * deg]
    nb = len(t) - deg - 1
    return np.column_stack([BSpline(t, np.eye(nb)[i], deg, extrapolate=True)(z) for i in range(nb)])

def psi(x):  # smooth oscillatory inner function (Koppen style surrogate)
    return x + 0.35 * np.sin(2.3 * x) + 0.15 * np.sin(7.1 * x)

def kgam_features(X, Q=15, a=0.07, seed=1):
    d = X.shape[1]; r = np.random.default_rng(seed)
    LAM = r.uniform(-1, 1, (Q, d)); LAM[:, 0] = np.abs(LAM[:, 0]) + 0.2
    return np.column_stack([sum(LAM[q, p] * psi(X[:, p] + q * a) for p in range(d)) for q in range(Q)])

def kgam_fit(X, y, nk=14, ridge=1e-4):
    Z = kgam_features(X); lo, hi = Z.min() - 0.1, Z.max() + 0.1
    B = np.hstack([bspline_basis(Z[:, q], lo, hi, nk) for q in range(Z.shape[1])])
    w = np.linalg.solve(B.T @ B + ridge * np.eye(B.shape[1]), B.T @ y)
    def pred(Xn):
        Zn = kgam_features(Xn); Bn = np.hstack([bspline_basis(Zn[:, q], lo, hi, nk) for q in range(Zn.shape[1])])
        return Bn @ w
    return pred, w, (lo, hi), B.shape[1]

f, ax = fig()
x = np.linspace(-1, 1, 500)
ax.plot(x, psi(x), label=r"inner function $\psi(x)$")
for q in range(2, 5, 2): ax.plot(x, psi(x + q * 0.07), lw=1, label=fr"shifted $\psi(x+{q}a)$")
ax.legend(); ax.set_xlabel("x"); ax.set_title("A fixed inner function, independent of the target")
save(f, "ch17_psi")

g = np.linspace(-1, 1, 70); G1, G2 = np.meshgrid(g, g); Xg = np.c_[G1.ravel(), G2.ravel()]
ftarget = lambda X: np.exp(np.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)
Xtr = RNG.uniform(-1, 1, (1500, 2)); ytr = ftarget(Xtr) + 0.02 * RNG.normal(size=1500)
pred, w, rng_, nparams = kgam_fit(Xtr, ytr)
f, axs = fig(5.8, 2.5, 1, 3)
for a, M, t in zip(axs, [ftarget(Xg), pred(Xg), pred(Xg) - ftarget(Xg)], ["target", "KGAM fit", "error"]):
    cs = a.contourf(G1, G2, M.reshape(G1.shape), 20, cmap="viridis" if t != "error" else "RdBu_r"); a.set_title(t); a.set_aspect("equal"); a.grid(False); a.set_xticks([]); a.set_yticks([])
    plt.colorbar(cs, ax=a, fraction=0.046, pad=0.03)
save(f, "ch17_kgam_fit")
rmse_kgam = np.sqrt(np.mean((pred(Xg) - ftarget(Xg)) ** 2))

f, ax = fig()
Z = kgam_features(Xtr); lo, hi = rng_; nb = len(w) // Z.shape[1]
zz = np.linspace(lo, hi, 300)
for q in range(6):
    ax.plot(zz, bspline_basis(zz, lo, hi) @ w[q * nb:(q + 1) * nb], color=C[q % 8], label=f"outer $g_{{{q}}}$")
ax.legend(ncol=3); ax.set_xlabel("embedded coordinate $z_q$"); ax.set_title("Six of the fifteen learned outer functions")
save(f, "ch17_outer")

# comparison vs MLP vs number of params
from part1_mlp import mlp_train
sizes = [4, 6, 8, 10, 14, 20]; kg = []; kgp = []
for nk in sizes:
    p_, w_, _, npar = kgam_fit(Xtr, ytr, nk=nk); kg.append(np.sqrt(np.mean((p_(Xg) - ftarget(Xg)) ** 2))); kgp.append(npar)
ml = []; mlp_ = []
for h in [4, 8, 16, 32, 64]:
    pr, _ = mlp_train(Xtr, ytr, [h, h], epochs=3000, lr=0.003, seed=1)
    ml.append(np.sqrt(np.mean((pr(Xg) - ftarget(Xg)) ** 2))); mlp_.append(2 * h + h * h + h + h + 1 + h)
f, ax = fig()
ax.loglog(kgp, kg, "o-", label="KGAM (spline outer functions)"); ax.loglog(mlp_, ml, "s-", label="two layer ReLU MLP (full batch)")
ax.set_xlabel("number of trained parameters"); ax.set_ylabel("test RMSE"); ax.legend(); ax.set_title("Accuracy per parameter")
save(f, "ch17_params")

from sklearn.datasets import load_iris
iris = load_iris(); Xi = iris.data[:, [2, 3]]; yi = iris.target
Xs = (Xi - Xi.min(0)) / (Xi.max(0) - Xi.min(0)) * 2 - 1
Y1 = np.eye(3)[yi]
preds = [kgam_fit(Xs, Y1[:, c], nk=8, ridge=1e-2)[0] for c in range(3)]
g = np.linspace(-1.1, 1.1, 200); G1, G2 = np.meshgrid(g, g); Xg2 = np.c_[G1.ravel(), G2.ravel()]
S = np.column_stack([p(Xg2) for p in preds]).argmax(1).reshape(G1.shape)
acc = np.mean(np.column_stack([p(Xs) for p in preds]).argmax(1) == yi)
f, ax = fig(4.8, 3.8)
from matplotlib.colors import ListedColormap
ax.contourf(G1, G2, S, levels=[-0.5, 0.5, 1.5, 2.5], cmap=ListedColormap([C[0], C[1], C[2]]), alpha=0.18); ax.grid(False)
for c in range(3): ax.plot(Xs[yi == c, 0], Xs[yi == c, 1], "o", ms=4, color=C[c], label=iris.target_names[c])
ax.set_xlabel("petal length (scaled)"); ax.set_ylabel("petal width (scaled)"); ax.legend(); ax.set_title(f"KGAM classifier on Iris, training accuracy {acc:.2f}")
save(f, "ch17_iris")
np.savetxt(os.path.join(OUT, "ch17_numbers.txt"), [rmse_kgam, nparams, acc])

# ================ Chapter 18 transformers as kernel smoothers
n = 80; xs = np.sort(RNG.uniform(0, 1, n)); ys = np.sin(4 * np.pi * xs) * np.exp(-xs) + 0.15 * RNG.normal(size=n)
xg = np.linspace(0, 1, 400)
def nw(xq, x, y, h):
    K = np.exp(-0.5 * ((xq[:, None] - x[None]) / h) ** 2); return (K @ y) / K.sum(1)
f, ax = fig()
ax.plot(xs, ys, "o", color=INK2, ms=3, alpha=0.6)
for k, h in enumerate([0.005, 0.03, 0.12]): ax.plot(xg, nw(xg, xs, ys, h), color=C[k], label=f"bandwidth {h}")
ax.legend(); ax.set_title("Nadaraya Watson smoothing at three bandwidths")
save(f, "ch18_nw")

T = 24; d = 8; E = RNG.normal(size=(T, d))
pos = np.array([[np.sin(t / 10000 ** (2 * (i // 2) / d)) if i % 2 == 0 else np.cos(t / 10000 ** (2 * (i // 2) / d)) for i in range(d)] for t in range(T)])
Hh = E + pos; Wq = RNG.normal(size=(d, d)) / np.sqrt(d); Wk = RNG.normal(size=(d, d)) / np.sqrt(d)
Sc = (Hh @ Wq) @ (Hh @ Wk).T / np.sqrt(d); mask = np.triu(np.ones((T, T)), 1).astype(bool); Sc[mask] = -np.inf
A = np.exp(Sc - Sc.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
f, ax = fig(4.6, 4.0)
im = heat(ax, A, cmap="magma", origin="upper") if False else ax.imshow(A, cmap="magma"); ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.046); ax.set_xlabel("key position j"); ax.set_ylabel("query position i"); ax.set_title("Causal attention weights: each row sums to one")
save(f, "ch18_attention")

f, ax = fig(5.4, 3.0)
P = np.array([[np.sin(t / 10000 ** (2 * (i // 2) / 64)) if i % 2 == 0 else np.cos(t / 10000 ** (2 * (i // 2) / 64)) for i in range(64)] for t in range(100)])
im = ax.imshow(P.T, cmap="RdBu_r", aspect="auto"); ax.grid(False); plt.colorbar(im, ax=ax)
ax.set_xlabel("position"); ax.set_ylabel("embedding dimension"); ax.set_title("Sinusoidal positional encodings")
save(f, "ch18_posenc")

# attention as smoother: keys=x embeddings, queries, values=y. Gaussian kernel = softmax of -|q-k|^2/2h^2
def attention_smoother(xq, x, y, h):
    q = xq[:, None] / h; k = x[None] / h
    s = q * k - 0.5 * k ** 2  # softmax(qk - k^2/2) equals Gaussian kernel
    s -= s.max(1, keepdims=True); a = np.exp(s); a /= a.sum(1, keepdims=True); return a @ y, a
out, Aw = attention_smoother(xg, xs, ys, 0.03)
f, axs = fig(5.6, 2.8, 1, 2)
axs[0].plot(xs, ys, "o", color=INK2, ms=3, alpha=0.5); axs[0].plot(xg, out, color=C[0], label="softmax attention")
axs[0].plot(xg, nw(xg, xs, ys, 0.03), color=C[1], ls="dashed", label="Nadaraya Watson"); axs[0].legend(fontsize=7); axs[0].set_title("Identical fits")
axs[1].imshow(Aw[::4], aspect="auto", cmap="magma"); axs[1].grid(False); axs[1].set_xlabel("data point (key)"); axs[1].set_ylabel("query"); axs[1].set_title("Attention matrix")
save(f, "ch18_equiv")

# in context linear regression: context length vs error for ridge (Bayes) and kernel attention and one step GD
dd = 5; res = {"Bayes ridge (posterior mean)": [], "linear attention (one GD step)": [], "softmax attention smoother": []}
Ls = [5, 10, 20, 40, 80, 160]
for Lc in Ls:
    e1 = []; e2 = []; e3 = []
    for rep in range(300):
        wv = RNG.normal(size=dd); Xc = RNG.normal(size=(Lc, dd)); yc = Xc @ wv + 0.3 * RNG.normal(size=Lc); xq = RNG.normal(size=dd); yq = xq @ wv
        wr = np.linalg.solve(Xc.T @ Xc + 0.09 * np.eye(dd), Xc.T @ yc); e1.append((xq @ wr - yq) ** 2)
        wg = Xc.T @ yc / (Lc + dd + 1); e2.append((xq @ wg - yq) ** 2)
        s = Xc @ xq; s = (s - s.max()) * 1.0; a = np.exp(s); a /= a.sum(); e3.append((a @ yc - yq) ** 2)
    for k_, e in zip(res, [e1, e2, e3]): res[k_].append(np.mean(e))
f, ax = fig()
for k, (lab, v) in enumerate(res.items()): ax.loglog(Ls, v, "o-", color=C[k], label=lab)
ax.set_xlabel("context length"); ax.set_ylabel("query MSE"); ax.legend(); ax.set_title("In context learning of linear regression")
save(f, "ch18_icl")

f, ax = fig()
hs = np.logspace(-3, -0.3, 40); cv = []
for h in hs:
    err = 0
    for i in range(n):
        m = np.ones(n, bool); m[i] = False; err += (nw(xs[i:i + 1], xs[m], ys[m], h)[0] - ys[i]) ** 2
    cv.append(err / n)
ax.semilogx(hs, cv, color=C[0]); ax.axvline(hs[np.argmin(cv)], color=C[1], ls=":", label=f"best bandwidth {hs[np.argmin(cv)]:.3f}")
ax.set_xlabel("bandwidth h (attention temperature is h squared)"); ax.set_ylabel("leave one out error"); ax.legend(); ax.set_title("Choosing the attention temperature")
np.savetxt(os.path.join(OUT, "ch18_numbers.txt"), [hs[np.argmin(cv)]])
save(f, "ch18_bandwidth")

# ================ Chapter 19 TabPFN amortized
def gp_draw(x, ell, s=1.0):
    K = s * np.exp(-0.5 * (x[:, None] - x[None]) ** 2 / ell ** 2) + 1e-8 * np.eye(len(x)); return np.linalg.cholesky(K) @ RNG.normal(size=len(x))
f, ax = fig()
xx = np.linspace(0, 1, 200)
for k in range(6): ax.plot(xx, gp_draw(xx, [0.05, 0.1, 0.2, 0.3, 0.1, 0.05][k]), color=C[k], lw=1.2)
ax.set_title("Synthetic tasks drawn from a prior over functions"); ax.set_xlabel("x")
save(f, "ch19_prior_draws")

def gp_post(xq, x, y, ell, sn=0.1):
    K = np.exp(-0.5 * (x[:, None] - x[None]) ** 2 / ell ** 2) + sn ** 2 * np.eye(len(x)); Ks = np.exp(-0.5 * (xq[:, None] - x[None]) ** 2 / ell ** 2)
    m = Ks @ np.linalg.solve(K, y); v = 1 - np.sum(Ks * np.linalg.solve(K, Ks.T).T, 1); return m, np.sqrt(np.maximum(v, 0) + sn ** 2)
xc = np.sort(RNG.uniform(0, 1, 12)); fc = np.sin(6 * xc); yc = fc + 0.1 * RNG.normal(size=12)
m, s = gp_post(xx, xc, yc, 0.15)
ells = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.5])
lml = []
for l in ells:
    K = np.exp(-0.5 * (xc[:, None] - xc[None]) ** 2 / l ** 2) + 0.01 * np.eye(12); lml.append(-0.5 * yc @ np.linalg.solve(K, yc) - 0.5 * np.linalg.slogdet(K)[1])
wl = np.exp(np.array(lml) - max(lml)); wl /= wl.sum()
mm = sum(w_ * gp_post(xx, xc, yc, l)[0] for w_, l in zip(wl, ells))
f, ax = fig()
ax.plot(xc, yc, "o", color=INK, ms=4, label="context points"); ax.plot(xx, np.sin(6 * xx), ":", color=INK2, lw=1, label="truth")
ax.plot(xx, m, color=C[0], label="posterior predictive, fixed length scale"); ax.fill_between(xx, m - 2 * s, m + 2 * s, color=C[0], alpha=0.15)
ax.plot(xx, mm, color=C[1], label="Bayesian model average over length scales")
ax.legend(fontsize=7.5); ax.set_title("What a prior fitted network is trained to output")
save(f, "ch19_ppd")

# amortized learner: train a linear map from summary features of context to prediction (kernel regression, meta learned)
f, ax = fig()
ns = [4, 8, 16, 32, 64]; e_gp = []; e_nw = []; e_lin = []
for nc in ns:
    a1 = []; a2 = []; a3 = []
    for rep in range(200):
        l = RNG.choice([0.1, 0.2, 0.3]); xa = RNG.uniform(0, 1, nc + 1); fa = gp_draw(xa, l); ya = fa + 0.1 * RNG.normal(size=nc + 1)
        mq, _ = gp_post(xa[-1:], xa[:-1], ya[:-1], l); a1.append((mq[0] - fa[-1]) ** 2)
        a2.append((nw(xa[-1:], xa[:-1], ya[:-1], 0.08)[0] - fa[-1]) ** 2)
        A_ = np.c_[np.ones(nc), xa[:-1]]; cf = np.linalg.lstsq(A_, ya[:-1], rcond=None)[0]; a3.append((cf @ [1, xa[-1]] - fa[-1]) ** 2)
    e_gp.append(np.mean(a1)); e_nw.append(np.mean(a2)); e_lin.append(np.mean(a3))
ax.loglog(ns, e_gp, "o-", label="Gaussian process, true length scale (oracle)"); ax.loglog(ns, e_nw, "s-", label="attention smoother, fixed temperature")
ax.loglog(ns, e_lin, "^-", label="linear regression"); ax.set_xlabel("context size"); ax.set_ylabel("prediction MSE"); ax.legend(); ax.set_title("Risk of in context predictors on GP tasks")
ax.set_xticks(ns); ax.set_xticklabels([str(v) for v in ns]); ax.minorticks_off()
save(f, "ch19_risk")

# ================ Chapter 20 Mixture of experts
g = np.linspace(-3, 3, 300); G1, G2 = np.meshgrid(g, g); Xg = np.c_[G1.ravel(), G2.ravel()]
Wg = np.array([[2, 0.5], [-1.5, 1.8], [-0.4, -2.2], [0.3, 0.1]]); bg = np.array([0, 0.3, 0.2, 1.0])
Sg = Xg @ Wg.T + bg; Pg = np.exp(Sg - Sg.max(1, keepdims=True)); Pg /= Pg.sum(1, keepdims=True)
f, axs = fig(5.8, 2.9, 1, 2)
axs[0].contourf(G1, G2, Pg.argmax(1).reshape(G1.shape), levels=[-0.5, 0.5, 1.5, 2.5, 3.5], colors=C[:4], alpha=0.5); axs[0].set_title("Top 1 routing regions"); axs[0].grid(False); axs[0].set_aspect("equal")
im = axs[1].contourf(G1, G2, Pg.max(1).reshape(G1.shape), 20, cmap="viridis"); axs[1].set_title("Router confidence (max gate)"); axs[1].grid(False); axs[1].set_aspect("equal")
plt.colorbar(im, ax=axs[1], fraction=0.046)
save(f, "ch20_gating")

# EM for mixture of linear experts in 1D
n = 400; x = RNG.uniform(-3, 3, n)
y = np.where(x < -1, -2 - 1.5 * (x + 1), np.where(x < 1.2, np.sin(2 * x), 1 + 2 * (x - 1.2))) + 0.15 * RNG.normal(size=n)
K = 3; Xd = np.c_[np.ones(n), x]; V = RNG.normal(size=(K, 2)) * 0.1; B = RNG.normal(size=(K, 2)); s2 = np.ones(K); ll = []
for it in range(300):
    S = Xd @ V.T; G = np.exp(S - S.max(1, keepdims=True)); G /= G.sum(1, keepdims=True)
    L = np.exp(-0.5 * (y[:, None] - Xd @ B.T) ** 2 / s2) / np.sqrt(2 * np.pi * s2)
    R = G * L + 1e-300; ll.append(np.sum(np.log(R.sum(1)))); R /= R.sum(1, keepdims=True)
    for k in range(K):
        Wk = R[:, k]; B[k] = np.linalg.solve(Xd.T @ (Xd * Wk[:, None]) + 1e-6 * np.eye(2), Xd.T @ (Wk * y))
        s2[k] = max(np.sum(Wk * (y - Xd @ B[k]) ** 2) / Wk.sum(), 1e-3)
    for _ in range(5):
        S = Xd @ V.T; G = np.exp(S - S.max(1, keepdims=True)); G /= G.sum(1, keepdims=True); V += 0.05 * (R - G).T @ Xd / n * 10
xg = np.linspace(-3, 3, 300); Xgd = np.c_[np.ones(300), xg]
S = Xgd @ V.T; Gg = np.exp(S - S.max(1, keepdims=True)); Gg /= Gg.sum(1, keepdims=True)
f, axs = fig(5.4, 4.2, 2, 1, sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
axs[0].plot(x, y, ".", color=GRID, ms=3)
for k in range(K): axs[0].plot(xg, Xgd @ B[k], color=C[k], lw=1, ls=":")
axs[0].plot(xg, np.sum(Gg * (Xgd @ B.T), 1), color=INK, lw=1.6, label="mixture of experts prediction"); axs[0].set_ylim(-4, 5); axs[0].legend(); axs[0].set_title("Mixture of linear experts fitted by EM")
for k in range(K): axs[1].plot(xg, Gg[:, k], color=C[k], label=f"gate {k+1}")
axs[1].set_xlabel("x"); axs[1].set_ylabel("gate"); axs[1].legend(ncol=3, fontsize=7)
save(f, "ch20_moe_em")
f, ax = fig(5.4, 2.6)
ax.plot(ll, color=C[0]); ax.set_xlabel("EM iteration"); ax.set_ylabel("log likelihood"); ax.set_title("Monotone ascent of the EM objective")
save(f, "ch20_em_ll")

# load balancing simulation
E = 16; T = 8192; d = 32
Xt = RNG.normal(size=(T, d)) + 1.5 * RNG.normal(size=d)
Wr = RNG.normal(size=(d, E)) * 0.3
def route(Wr, k=2):
    S = Xt @ Wr; top = np.argsort(-S, 1)[:, :k]; return np.bincount(top.ravel(), minlength=E) / (T * k), S
load0, _ = route(Wr)
Wb = Wr.copy(); bias = np.zeros(E)
for it in range(200):
    S = Xt @ Wb + bias; top = np.argsort(-S, 1)[:, :2]; load = np.bincount(top.ravel(), minlength=E) / (T * 2)
    bias -= 0.5 * (load - 1 / E) * E * 0.1
load1 = load
f, ax = fig()
ax.bar(np.arange(E) - 0.2, load0, width=0.4, color=C[1], label="no balancing")
ax.bar(np.arange(E) + 0.2, load1, width=0.4, color=C[0], label="bias based balancing")
ax.axhline(1 / E, color=INK2, ls=":"); ax.set_xlabel("expert"); ax.set_ylabel("fraction of assignments"); ax.legend(); ax.set_title("Expert load under top 2 routing")
save(f, "ch20_load")

f, ax = fig()
Ex = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256]); dm = 4096; ff = 4 * dm
total = Ex * 2 * dm * ff / 1e9; active = 2 * 2 * dm * ff / 1e9 * np.ones_like(Ex, dtype=float); active[0] = total[0]
ax.loglog(Ex, total, "o-", label="total expert parameters (billions)"); ax.loglog(Ex, active, "s-", label="active per token, top 2")
ax.set_xlabel("number of experts per layer"); ax.legend(); ax.set_title("Sparse experts decouple capacity from compute")
save(f, "ch20_capacity")

f, ax = fig()
for k in range(4):
    xx = np.linspace(-3, 3, 300); S = np.c_[np.ones(300), xx] @ np.array([[0, -2.5], [0.5, -0.8], [0.5, 0.8], [0, 2.5]]).T
    Gs = np.exp(S - S.max(1, keepdims=True)); Gs /= Gs.sum(1, keepdims=True); ax.plot(xx, Gs[:, k], color=C[k], label=f"expert {k+1}")
ax.set_xlabel("token representation (1D projection)"); ax.set_ylabel("router weight"); ax.legend(); ax.set_title("Router weights act as a kernel over experts")
save(f, "ch20_kernel")

# ================ Chapter 21 deep PLS / factor
n, p = 300, 40; F = RNG.normal(size=(n, 3)); Lm = RNG.normal(size=(3, p)); X = F @ Lm + 0.5 * RNG.normal(size=(n, p))
y = np.tanh(F[:, 2]) * 2 + 0.3 * RNG.normal(size=n)
Xc = X - X.mean(0); yc = y - y.mean()
U, Sv, Vt = np.linalg.svd(Xc, full_matrices=False)
def pls(X, y, k):
    W = []; Xr = X.copy(); T = []
    for _ in range(k):
        w = Xr.T @ y; w /= np.linalg.norm(w); t = Xr @ w; T.append(t); Xr = Xr - np.outer(t, t @ Xr / (t @ t)); W.append(w)
    return np.array(T).T
f, ax = fig()
ks = range(1, 11); r_pca = []; r_pls = []
for k in ks:
    Tp = U[:, :k] * Sv[:k]; r_pca.append(1 - np.sum((yc - Tp @ np.linalg.lstsq(Tp, yc, rcond=None)[0]) ** 2) / np.sum(yc ** 2))
    Tl = pls(Xc, yc, k); r_pls.append(1 - np.sum((yc - Tl @ np.linalg.lstsq(Tl, yc, rcond=None)[0]) ** 2) / np.sum(yc ** 2))
ax.plot(ks, r_pca, "o-", label="principal components"); ax.plot(ks, r_pls, "s-", label="partial least squares")
ax.set_xlabel("number of components"); ax.set_ylabel("in sample $R^2$"); ax.legend(); ax.set_title("Supervised versus unsupervised dimension reduction")
save(f, "ch21_pls_pca")
T2 = pls(Xc, yc, 2)
f, ax = fig()
sc = ax.scatter(T2[:, 0], T2[:, 1], c=y, cmap="viridis", s=10); plt.colorbar(sc, ax=ax, label="response")
ax.set_xlabel("PLS score 1"); ax.set_ylabel("PLS score 2"); ax.set_title("Deep PLS: a nonlinear link acts on a few scores")
save(f, "ch21_scores")

# ================ Chapter 22 traffic LWR
nx, nt = 200, 300; dx = 1.0 / nx; vmax = 1.0; rhomax = 1.0; dt = 0.4 * dx
rho = 0.3 + 0.05 * RNG.random(nx); speed = np.zeros((nt, nx))
flux = lambda r: vmax * r * (1 - r / rhomax)
for t in range(nt):
    cap = np.ones(nx);
    if 80 <= t < 180: cap[150:155] = 0.35
    rr = rho
    demand = np.where(rr < 0.5, flux(rr), flux(0.5)); supply = np.where(rr > 0.5, flux(rr), flux(0.5)) * cap
    Fl = np.minimum(demand, np.roll(supply, -1)); Fl[-1] = demand[-1]
    rho = rho - dt / dx * (Fl - np.roll(Fl, 1)); rho[0] = 0.3; rho = np.clip(rho, 0, 1)
    speed[t] = vmax * (1 - rho / rhomax)
f, ax = fig(5.4, 3.4)
im = ax.imshow(speed.T, origin="lower", aspect="auto", cmap="RdYlGn"); ax.grid(False); plt.colorbar(im, ax=ax, label="speed")
ax.set_xlabel("time step"); ax.set_ylabel("location along road"); ax.set_title("A bottleneck creates a backward moving shock")
save(f, "ch22_lwr")
f, ax = fig()
r = np.linspace(0, 1, 200); ax.plot(r, flux(r), color=C[0], label=r"$q=v_{\max}\rho(1-\rho/\rho_{\max})$")
ax.plot(rho, flux(rho), ".", color=C[1], ms=3, label="simulated cells at final time")
ax.set_xlabel("density"); ax.set_ylabel("flow"); ax.legend(); ax.set_title("The fundamental diagram")
save(f, "ch22_fd")
s = speed[:, 140]; lagk = 10
Xl = np.column_stack([speed[lagk - j - 1:nt - j - 1, 130:160] for j in range(3)]); yl = speed[lagk:, 140]
Xl = Xl[-len(yl):]
ntr = 180; cf = np.linalg.solve(Xl[:ntr].T @ Xl[:ntr] + 1e-3 * np.eye(Xl.shape[1]), Xl[:ntr].T @ yl[:ntr])
f, ax = fig()
ax.plot(np.arange(len(yl)), yl, color=INK, lw=1.2, label="observed speed at sensor")
ax.plot(np.arange(len(yl)), Xl @ cf, color=C[0], ls="dashed", label="ridge predictor (spatial lags)")
ax.axvline(ntr, color=INK2, lw=0.8); ax.text(ntr + 3, 0.5, "out of sample", color=INK2, fontsize=8)
ax.set_xlabel("time step"); ax.legend(); ax.set_title("Short term prediction from upstream and downstream sensors")
save(f, "ch22_pred")
