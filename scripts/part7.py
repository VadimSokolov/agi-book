from common import *
from scipy import stats
import re, glob, collections

# ================ Gaussian processes and kernels
def k_se(a, b, ell): return np.exp(-0.5 * (a[:, None] - b[None]) ** 2 / ell ** 2)
def k_mat(a, b, ell):
    r = np.abs(a[:, None] - b[None]) / ell; return (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
def k_per(a, b, ell, p=0.4): return np.exp(-2 * np.sin(np.pi * np.abs(a[:, None] - b[None]) / p) ** 2 / ell ** 2)
def k_lin(a, b, ell): return 0.3 + a[:, None] * b[None]
x = np.linspace(0, 1, 250)
f, axs = fig(5.8, 4.2, 2, 2, sharex=True)
for a, (K, name) in zip(axs.ravel(), [(k_se, "squared exponential"), (k_mat, "Matérn 3/2"), (k_per, "periodic"), (k_lin, "linear")]):
    M = K(x, x, 0.15 if name != "periodic" else 1.0) + 1e-7 * np.eye(len(x)); L = np.linalg.cholesky(M)
    for j in range(4): a.plot(x, L @ RNG.normal(size=len(x)), color=C[j], lw=1.2)
    a.set_title(name)
save(f, "chgp_prior_kernels")

xt = np.sort(RNG.uniform(0, 1, 15)); ft = lambda z: np.sin(8 * z) + 0.5 * z; yt = ft(xt) + 0.1 * RNG.normal(size=15)
def gp_fit(ell, sn=0.1):
    K = k_se(xt, xt, ell) + sn ** 2 * np.eye(15); Ks = k_se(x, xt, ell)
    m = Ks @ np.linalg.solve(K, yt); v = 1 - np.einsum("ij,ji->i", Ks, np.linalg.solve(K, Ks.T)); return m, np.sqrt(np.maximum(v, 0))
f, ax = fig()
m, s = gp_fit(0.12)
ax.plot(xt, yt, "o", color=INK, ms=4, label="data"); ax.plot(x, ft(x), ":", color=INK2, lw=1, label="truth")
ax.plot(x, m, color=C[0], label="posterior mean"); ax.fill_between(x, m - 2 * s, m + 2 * s, color=C[0], alpha=0.18, label="two standard deviations")
ax.legend(); ax.set_title("Gaussian process regression")
save(f, "chgp_posterior")

ells = np.logspace(-2, 0.3, 80); lml = []
for l in ells:
    K = k_se(xt, xt, l) + 0.01 * np.eye(15); lml.append(-0.5 * yt @ np.linalg.solve(K, yt) - 0.5 * np.linalg.slogdet(K)[1] - 7.5 * np.log(2 * np.pi))
f, ax = fig()
ax.semilogx(ells, lml, color=C[0]); ax.axvline(ells[np.argmax(lml)], color=C[1], ls=":", label=f"maximum at {ells[np.argmax(lml)]:.3f}")
ax.set_xlabel("length scale"); ax.set_ylabel("log marginal likelihood"); ax.legend(); ax.set_title("Bayesian Occam's razor for a length scale")
save(f, "chgp_lml")

f, axs = fig(5.8, 2.8, 1, 3)
for a, l in zip(axs, [0.03, 0.12, 0.6]):
    m, s = gp_fit(l); a.plot(xt, yt, "o", color=INK, ms=3); a.plot(x, m, color=C[0]); a.fill_between(x, m - 2 * s, m + 2 * s, color=C[0], alpha=0.18)
    a.set_title(f"length scale {l}"); a.set_ylim(-2.5, 2.5)
save(f, "chgp_lengthscales")

f, ax = fig(4.6, 4.0)
im = ax.imshow(k_se(x[::5], x[::5], 0.12), cmap="viridis"); ax.grid(False); plt.colorbar(im, ax=ax); ax.set_title("A squared exponential kernel matrix")
save(f, "chgp_kernel_matrix")

# ================ Variational inference
xx = np.linspace(-6, 6, 1000)
p = 0.5 * stats.norm(-2.6, 0.5).pdf(xx) + 0.5 * stats.norm(2.6, 0.6).pdf(xx)
def kl(q, p): q = q + 1e-300; return np.trapezoid(q * (np.log(q) - np.log(p + 1e-300)), xx)
best_r = min(((m_, s_) for m_ in np.linspace(-4, 4, 81) for s_ in np.linspace(0.3, 4, 38)), key=lambda t: kl(stats.norm(*t).pdf(xx), p))
best_f = min(((m_, s_) for m_ in np.linspace(-4, 4, 81) for s_ in np.linspace(0.3, 4, 38)), key=lambda t: kl(p, stats.norm(*t).pdf(xx)))
f, ax = fig()
ax.plot(xx, p, color=INK, lw=1.4, label="target p")
ax.plot(xx, stats.norm(*best_r).pdf(xx), color=C[0], label="argmin KL(q || p): mode seeking")
ax.plot(xx, stats.norm(*best_f).pdf(xx), color=C[1], label="argmin KL(p || q): mass covering")
ax.legend(); ax.set_title("The direction of the Kullback Leibler divergence matters")
save(f, "chvi_kl")

n = 200; X = np.c_[np.ones(n), RNG.normal(size=n)]; bt = np.array([0.5, -1.5])
y = (RNG.random(n) < 1 / (1 + np.exp(-X @ bt))).astype(float); kap = y - 0.5
S0i = np.eye(2) / 10; xi = np.ones(n); elbo = []
for it in range(40):
    lam = np.tanh(xi / 2) / (4 * xi)
    SN = np.linalg.inv(S0i + 2 * X.T @ (X * lam[:, None])); mN = SN @ (X.T @ kap)
    e = 0.5 * np.linalg.slogdet(SN)[1] - 0.5 * np.linalg.slogdet(np.linalg.inv(S0i))[1] + 0.5 * mN @ np.linalg.solve(SN, mN) + np.sum(np.log(1 / (1 + np.exp(-xi))) - xi / 2 + lam * xi ** 2)
    elbo.append(e)
    xi = np.sqrt(np.einsum("ij,jk,ik->i", X, SN + np.outer(mN, mN), X))
f, ax = fig(5.4, 2.8)
ax.plot(elbo, "o-", ms=3, color=C[0]); ax.set_xlabel("iteration"); ax.set_ylabel("evidence lower bound"); ax.set_title("Coordinate ascent variational inference")
save(f, "chvi_elbo")
beta = np.zeros(2); mh = []
lp = lambda b: np.sum(y * (X @ b) - np.logaddexp(0, X @ b)) - 0.05 * b @ b
for t in range(40000):
    pr = beta + 0.25 * RNG.normal(size=2)
    if np.log(RNG.random()) < lp(pr) - lp(beta): beta = pr
    if t > 4000 and t % 5 == 0: mh.append(beta.copy())
mh = np.array(mh)
f, ax = fig(4.8, 4.0)
ax.plot(mh[:, 0], mh[:, 1], ".", ms=1.5, color=GRID, label="MCMC draws")
ev, evec = np.linalg.eigh(SN); tt = np.linspace(0, 2 * np.pi, 200)
for r in [1, 2]:
    el = mN[:, None] + evec @ (r * np.sqrt(ev)[:, None] * np.vstack([np.cos(tt), np.sin(tt)])); ax.plot(el[0], el[1], color=C[0], lw=1.4, label="variational 1 and 2 sd" if r == 1 else None)
ax.set_xlabel("intercept"); ax.set_ylabel("slope"); ax.legend(); ax.set_title("Variational posterior against MCMC")
save(f, "chvi_compare")

# ================ Diffusion models
def spiral(n):
    t = np.sqrt(RNG.uniform(0, 1, n)) * 3 * np.pi; return np.c_[t * np.cos(t), t * np.sin(t)] / 6 + 0.03 * RNG.normal(size=(n, 2))
X0 = np.array([[-1, -1], [1, 1], [-1, 1.2], [1.2, -0.8]])[RNG.integers(0, 4, 3000)] + 0.15 * RNG.normal(size=(3000, 2))
f, axs = fig(5.8, 2.2, 1, 4)
for a, tt_ in zip(axs, [0.0, 0.1, 0.4, 1.0]):
    ab = np.exp(-5 * tt_); Xt = np.sqrt(ab) * X0 + np.sqrt(1 - ab) * RNG.normal(size=X0.shape)
    a.plot(Xt[:, 0], Xt[:, 1], ".", ms=1, color=C[0]); a.set_xlim(-2.5, 2.5); a.set_ylim(-2.5, 2.5); a.set_aspect("equal"); a.set_title(f"t = {tt_}"); a.set_xticks([]); a.set_yticks([])
save(f, "chdiff_forward")

# exact score for a Gaussian mixture data distribution
mus = np.array([[-1, -1], [1, 1], [-1, 1.2], [1.2, -0.8]]) * 1.0; sd0 = 0.15
def score(Xq, t):
    ab = np.exp(-5 * t); var = ab * sd0 ** 2 + (1 - ab); M = np.sqrt(ab) * mus
    d = Xq[:, None, :] - M[None]; lw = -0.5 * np.sum(d ** 2, 2) / var; w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    return -np.sum(w[:, :, None] * d, 1) / var
g = np.linspace(-2.2, 2.2, 22); G1, G2 = np.meshgrid(g, g); Gq = np.c_[G1.ravel(), G2.ravel()]
f, axs = fig(5.8, 2.9, 1, 2)
for a, t in zip(axs, [0.05, 0.4]):
    S = score(Gq, t); nrm = np.linalg.norm(S, axis=1, keepdims=True) + 1e-9
    a.quiver(G1, G2, (S / nrm)[:, 0].reshape(G1.shape), (S / nrm)[:, 1].reshape(G1.shape), np.log(nrm).ravel(), cmap="viridis", scale=30)
    a.plot(*mus.T, "o", color=C[1], ms=5); a.set_aspect("equal"); a.set_title(f"score field at t = {t}")
save(f, "chdiff_score")

Np = 1500; Xs = RNG.normal(size=(Np, 2)); T = 400; dt = 1 / T; traj = [Xs.copy()]
for k in range(T, 0, -1):
    t = k / T; b = 5.0
    Xs = Xs + (0.5 * b * Xs + b * score(Xs, t)) * dt + np.sqrt(b * dt) * RNG.normal(size=Xs.shape); traj.append(Xs.copy())
traj = np.array(traj)
f, axs = fig(5.8, 2.9, 1, 2)
for i in range(30): axs[0].plot(traj[:, i, 0], traj[:, i, 1], lw=0.5, color=C[i % 8], alpha=0.8)
axs[0].plot(*mus.T, "o", color=INK, ms=5); axs[0].set_title("reverse time trajectories"); axs[0].set_aspect("equal"); axs[0].set_xlim(-3, 3); axs[0].set_ylim(-3, 3)
axs[1].plot(Xs[:, 0], Xs[:, 1], ".", ms=1.5, color=C[0]); axs[1].plot(*mus.T, "o", color=INK, ms=5); axs[1].set_title("generated samples"); axs[1].set_aspect("equal"); axs[1].set_xlim(-2.2, 2.2); axs[1].set_ylim(-2.2, 2.2)
save(f, "chdiff_reverse")

f, ax = fig()
th = RNG.standard_t(3, 20000) * 1.0; yy = th + RNG.normal(size=20000)
grid = np.linspace(-6, 6, 200)
from scipy.stats import gaussian_kde
kde = gaussian_kde(yy); dl = np.gradient(np.log(kde(grid)), grid)
ax.plot(grid, grid, color=GRID, lw=1); ax.plot(grid, grid + dl, color=C[0], label="Tweedie: $y+\\sigma^2\\,d\\log m/dy$")
bins = np.linspace(-6, 6, 41); idx = np.digitize(yy, bins); cm = [th[idx == k].mean() if np.sum(idx == k) > 20 else np.nan for k in range(1, len(bins))]
ax.plot(0.5 * (bins[1:] + bins[:-1]), cm, "o", ms=4, color=C[1], label="binned conditional mean of $\\theta$")
ax.legend(); ax.set_xlabel("noisy observation y"); ax.set_ylabel("denoised estimate"); ax.set_title("Denoising by the score: Tweedie's formula")
save(f, "chdiff_tweedie")

# ================ RNN and state space models
f, ax = fig()
for k, rho in enumerate([0.8, 0.95, 1.0, 1.05]):
    W = np.linalg.qr(RNG.normal(size=(32, 32)))[0] * rho; g = np.ones(32) / np.sqrt(32); norms = []
    for t in range(100): g = W.T @ g; norms.append(np.linalg.norm(g))
    ax.semilogy(norms, color=C[k], label=f"spectral radius {rho}")
ax.set_xlabel("steps back in time"); ax.set_ylabel("gradient norm"); ax.legend(); ax.set_title("Vanishing and exploding gradients in a linear recurrence")
save(f, "chrnn_gradients")

f, ax = fig()
tt = np.arange(0, 80)
for k, (a_, w_) in enumerate([(0.95, 0.0), (0.9, 0.3), (0.98, 0.1), (0.7, 0.0)]):
    ax.plot(tt, (a_ ** tt) * np.cos(w_ * tt), color=C[k], label=f"decay {a_}, frequency {w_}")
ax.axhline(0, color=INK2, lw=0.6); ax.set_xlabel("lag"); ax.set_ylabel("kernel weight"); ax.legend(); ax.set_title("Impulse responses of diagonal linear state space layers")
save(f, "chrnn_ssm_kernels")

T = 200; x = np.zeros(T); yobs = np.zeros(T); xv = 0
for t in range(T): xv = 0.95 * xv + RNG.normal(0, 0.3); x[t] = xv; yobs[t] = xv + RNG.normal(0, 0.8)
m = 0; P = 1; kf = []
for t in range(T):
    m, P = 0.95 * m, 0.95 ** 2 * P + 0.09; Kg = P / (P + 0.64); m = m + Kg * (yobs[t] - m); P = (1 - Kg) * P; kf.append(m)
Kss = Kg
ker = np.array([Kss * (0.95 * (1 - Kss)) ** j for j in range(60)])
conv = np.convolve(yobs, ker)[:T]
f, ax = fig()
ax.plot(yobs, ".", color=GRID, ms=3, label="observations"); ax.plot(x, color=INK, lw=1, label="state")
ax.plot(kf, color=C[0], label="Kalman filter"); ax.plot(conv, color=C[1], ls="dashed", label="steady state convolution kernel")
ax.legend(ncol=2); ax.set_xlabel("time"); ax.set_title("A linear recurrence is a convolution")
save(f, "chrnn_kalman")

# ================ Hopfield networks
N = 200
def hopfield_recall(P, flip=0.15, steps=20):
    pats = RNG.choice([-1, 1], size=(P, N)); W = pats.T @ pats / N; np.fill_diagonal(W, 0)
    s = pats[0].copy(); fl = RNG.random(N) < flip; s[fl] *= -1; E = [-0.5 * s @ W @ s]
    for _ in range(steps):
        for i in RNG.permutation(N): s[i] = 1 if W[i] @ s >= 0 else -1
        E.append(-0.5 * s @ W @ s)
    return np.mean(s == pats[0]), E
loads = np.arange(2, 60, 3); acc = [np.mean([hopfield_recall(P)[0] for _ in range(6)]) for P in loads]
f, ax = fig()
ax.plot(loads / N, acc, "o-", color=C[0]); ax.axvline(0.138, color=C[1], ls=":", label="capacity 0.138 N")
ax.set_xlabel("patterns per neuron"); ax.set_ylabel("fraction of bits recalled"); ax.legend(); ax.set_title("Capacity of the classical Hopfield network")
save(f, "chhop_capacity")
f, ax = fig(5.4, 2.8)
for k, P in enumerate([5, 20, 40]):
    _, E = hopfield_recall(P, steps=8); ax.plot(np.arange(0, 9), E, "o-", ms=3, color=C[k], label=f"{P} patterns")
ax.set_xlabel("sweep"); ax.set_ylabel("energy"); ax.legend(); ax.set_title("Energy decreases under asynchronous updates")
save(f, "chhop_energy")
d = 64; Pn = 200; pats = RNG.normal(size=(Pn, d)); pats /= np.linalg.norm(pats, axis=1, keepdims=True)
f, ax = fig()
for k, beta_ in enumerate([1, 4, 16, 64]):
    errs = []
    for noise in np.linspace(0, 4, 17):
        e = 0
        for r in range(40):
            j = RNG.integers(Pn); q = pats[j] + noise * RNG.normal(size=d) / np.sqrt(d)
            a = np.exp(beta_ * (pats @ q - (pats @ q).max())); a /= a.sum(); out = a @ pats
            e += np.argmax(pats @ out) == j
        errs.append(e / 40)
    ax.plot(np.linspace(0, 4, 17), errs, "o-", ms=3, color=C[k], label=f"inverse temperature {beta_}")
ax.set_xlabel("query noise"); ax.set_ylabel("retrieval accuracy"); ax.legend(); ax.set_title("Modern Hopfield retrieval is softmax attention")
save(f, "chhop_modern")

# ================ Language models on the text of this book
text = ""
for fn in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "chapters", "ch*.tex"))):
    t = open(fn).read(); t = re.sub(r"\\index\{[^}]*\}", " ", t); t = re.sub(r"\$[^$]*\$", " ", t); t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t); t = re.sub(r"[{}\[\]~]", " ", t); text += t.lower() + " "
words = re.findall(r"[a-z]+", text)
cnt = collections.Counter(words); freq = np.array(sorted(cnt.values(), reverse=True))
f, ax = fig()
r = np.arange(1, len(freq) + 1); ax.loglog(r, freq, ".", ms=3, color=C[0], label="word counts in this book")
ax.loglog(r, freq[0] / r, color=C[1], label="Zipf law, slope minus one")
ax.set_xlabel("rank"); ax.set_ylabel("frequency"); ax.legend(); ax.set_title(f"Zipf's law in the {len(words):,} words of this book")
save(f, "chlm_zipf")
np.savetxt(os.path.join(OUT, "chlm_stats.txt"), [len(words), len(cnt)])

chars = re.sub(r"[^a-z ]", "", re.sub(r"\s+", " ", text)); split = int(0.9 * len(chars)); tr, te = chars[:split], chars[split:]
V = sorted(set(chars)); Vn = len(V)
def ngram_ppl(n, alpha=0.1):
    c = collections.Counter(tr[i:i + n] for i in range(len(tr) - n + 1)); ctx = collections.Counter(tr[i:i + n - 1] for i in range(len(tr) - n + 1))
    ll = 0; m = 0
    for i in range(n - 1, len(te)):
        g = te[i - n + 1:i + 1]; h = g[:-1]; ll += np.log((c[g] + alpha) / (ctx[h] + alpha * Vn)); m += 1
    return np.exp(-ll / m)
ns = [1, 2, 3, 4, 5, 6, 7]; ppl = [ngram_ppl(k) for k in ns]
np.savetxt(os.path.join(OUT, "chlm_ppl.txt"), np.c_[ns, ppl], fmt="%.3f")
f, ax = fig()
ax.plot(ns, ppl, "o-", color=C[0]); ax.set_xlabel("n gram order (characters)"); ax.set_ylabel("test perplexity per character")
ax.set_title("Character n gram language models trained on this book")
save(f, "chlm_ngram")

logits = np.array([3.0, 2.2, 1.5, 1.0, 0.4, 0.0, -0.5, -1.0, -1.6, -2.5])
f, axs = fig(5.8, 2.6, 1, 3, sharey=True)
for a, T_ in zip(axs, [0.5, 1.0, 2.0]):
    pz = np.exp(logits / T_); pz /= pz.sum(); a.bar(np.arange(10), pz, color=C[0]); a.set_title(f"temperature {T_}"); a.set_xlabel("token rank")
axs[0].set_ylabel("probability")
save(f, "chlm_temperature")
f, ax = fig()
Ts = np.logspace(-1, 1, 100); H = []
for T_ in Ts:
    pz = np.exp(logits / T_); pz /= pz.sum(); H.append(-np.sum(pz * np.log(pz)))
ax.semilogx(Ts, H, color=C[0]); ax.axhline(np.log(10), color=INK2, ls=":", label="uniform over ten tokens")
ax.set_xlabel("temperature"); ax.set_ylabel("entropy (nats)"); ax.legend(); ax.set_title("Temperature trades accuracy for diversity")
save(f, "chlm_entropy")

# ================ Preferences and RLHF
K = 8; true_r = np.linspace(-1.5, 1.5, K); M = 3000
I = RNG.integers(0, K, M); J = RNG.integers(0, K, M); m_ = I != J; I, J = I[m_], J[m_]
win = (RNG.random(len(I)) < 1 / (1 + np.exp(-(true_r[I] - true_r[J])))).astype(float)
r = np.zeros(K)
for it in range(500):
    pr = 1 / (1 + np.exp(-(r[I] - r[J]))); g = np.zeros(K); np.add.at(g, I, win - pr); np.add.at(g, J, pr - win)
    r += 0.5 * g / len(I) * K - 0.001 * r; r -= r.mean()
f, ax = fig()
ax.plot(true_r, r, "o", color=C[0], ms=7); ax.plot(true_r, true_r, color=INK2, lw=1, ls=":")
ax.set_xlabel("true reward"); ax.set_ylabel("Bradley Terry estimate"); ax.set_title("A reward model learned from pairwise preferences")
save(f, "chrlhf_bt")
f, ax = fig()
ref = np.exp(-0.5 * ((np.arange(K) - 2) / 1.5) ** 2); ref /= ref.sum()
for k, b in enumerate([10.0, 1.0, 0.3, 0.1]):
    pi = ref * np.exp(true_r / b); pi /= pi.sum(); ax.plot(np.arange(K), pi, "o-", ms=4, color=C[k], label=fr"$\beta$ = {b}")
ax.plot(np.arange(K), ref, color=INK, lw=1.2, ls="dashed", label="reference policy")
ax.set_xlabel("response (ordered by reward)"); ax.set_ylabel("probability"); ax.legend(); ax.set_title(r"KL regularized optimum $\pi\propto\pi_{\rm ref}\,e^{r/\beta}$")
save(f, "chrlhf_tilt")
f, ax = fig()
bs = np.logspace(-2, 1.5, 100); ER = []; KLs = []
for b in bs:
    pi = ref * np.exp(true_r / b); pi /= pi.sum(); ER.append(pi @ true_r); KLs.append(np.sum(pi * np.log(pi / ref)))
ax.plot(KLs, ER, color=C[0]); ax.set_xlabel("KL divergence from reference"); ax.set_ylabel("expected reward"); ax.set_title("The reward versus divergence frontier")
save(f, "chrlhf_frontier")

# ================ Bayesian optimization
obj = lambda z: np.sin(3 * z) + 0.6 * np.cos(7 * z) - 0.3 * (z - 0.6) ** 2
xs = np.linspace(0, 2, 400); Xo = list(RNG.uniform(0, 2, 3)); Yo = [obj(v) for v in Xo]
def gp_post2(xq, X_, Y_, ell=0.2, sn=1e-3):
    X_ = np.array(X_); Y_ = np.array(Y_); mu0 = Y_.mean()
    K = k_se(X_, X_, ell) + sn * np.eye(len(X_)); Ks = k_se(xq, X_, ell)
    m = mu0 + Ks @ np.linalg.solve(K, Y_ - mu0); v = 1 - np.einsum("ij,ji->i", Ks, np.linalg.solve(K, Ks.T)); return m, np.sqrt(np.maximum(v, 1e-12))
f, axs = fig(5.8, 5.4, 3, 1, sharex=True)
for step in range(9):
    m, s = gp_post2(xs, Xo, Yo); best = max(Yo); z = (m - best) / s; ei = (m - best) * stats.norm.cdf(z) + s * stats.norm.pdf(z)
    if step in (0, 4, 8):
        a = axs[[0, 4, 8].index(step)]
        a.plot(xs, obj(xs), ":", color=INK2, lw=1); a.plot(xs, m, color=C[0]); a.fill_between(xs, m - 2 * s, m + 2 * s, color=C[0], alpha=0.15)
        a.plot(Xo, Yo, "o", color=INK, ms=4); a2 = a.twinx(); a2.fill_between(xs, 0, ei, color=C[1], alpha=0.25); a2.set_ylim(0, 3.5 * ei.max() + 1e-12); a2.set_yticks([]); a2.grid(False)
        a.set_title(f"after {len(Xo)} evaluations"); a.set_ylim(-2.5, 2.5)
    xn = xs[np.argmax(ei)]; Xo.append(xn); Yo.append(obj(xn))
save(f, "chbo_steps")
f, ax = fig()
for k, (name, rule) in enumerate([("expected improvement", "ei"), ("upper confidence bound", "ucb"), ("random search", "rand")]):
    regs = []
    for rep in range(15):
        r_ = np.random.default_rng(rep); Xo = list(r_.uniform(0, 2, 2)); Yo = [obj(v) for v in Xo]; rg = []
        for step in range(20):
            if rule == "rand": xn = r_.uniform(0, 2)
            else:
                m, s = gp_post2(xs, Xo, Yo); best = max(Yo)
                if rule == "ei": z = (m - best) / s; xn = xs[np.argmax((m - best) * stats.norm.cdf(z) + s * stats.norm.pdf(z))]
                else: xn = xs[np.argmax(m + 2 * s)]
            Xo.append(xn); Yo.append(obj(xn)); rg.append(obj(xs).max() - max(Yo))
        regs.append(rg)
    ax.semilogy(np.arange(1, 21), np.maximum(np.mean(regs, 0), 1e-6), "o-", ms=3, color=C[k], label=name)
ax.set_xlabel("evaluations"); ax.set_ylabel("simple regret"); ax.legend(); ax.set_title("Bayesian optimization versus random search")
save(f, "chbo_regret")

with open(os.path.join(OUT, "chlm_macros.tex"), "w") as fh:
    fh.write("\\newcommand{\\lmwords}{%s}\n" % f"{len(words):,}".replace(",", "{,}"))
    fh.write("\\newcommand{\\lmvocab}{%s}\n" % f"{len(cnt):,}".replace(",", "{,}"))
    fh.write("\\newcommand{\\lmtop}{%s}\n" % ", ".join(w for w, _ in cnt.most_common(8)))
    best = int(np.argmin(ppl))
    fh.write("\\newcommand{\\lmbestn}{%d}\n\\newcommand{\\lmbestppl}{%.2f}\n" % (ns[best], ppl[best]))
    fh.write("\\newcommand{\\lmuni}{%.1f}\n\\newcommand{\\lmseven}{%.2f}\n" % (ppl[0], ppl[-1]))
