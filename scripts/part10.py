from common import *
from scipy import stats, special
from scipy.interpolate import BSpline
import math
NUM = {}

# ================ Horseshoe: marginal density and its bounds
def hs_density(th):
    x = th ** 2 / 2
    return (2 * np.pi ** 3) ** -0.5 * special.exp1(x) * np.exp(x)
th = np.logspace(-3, 1.2, 400); Kc = (2 * np.pi ** 3) ** -0.5
lam = np.abs(RNG.standard_cauchy(400000)); draws = lam * RNG.normal(size=400000)
f, ax = fig()
ax.loglog(th, hs_density(th), color=INK, lw=1.6, label="horseshoe marginal density")
ax.loglog(th, Kc * np.log1p(2 / th ** 2), color=C[1], ls="dashed", label="upper bound")
ax.loglog(th, 0.5 * Kc * np.log1p(4 / th ** 2), color=C[0], ls="dashed", label="lower bound")
h, e = np.histogram(np.abs(draws), bins=np.logspace(-3, 1.2, 60))
ax.loglog(np.sqrt(e[1:] * e[:-1]), h / (2 * len(draws) * np.diff(e)), ".", color=C[2], ms=5, label="simulated half Cauchy mixture")
ax.loglog(th, stats.norm.pdf(th), color=GRID, label="standard normal")
ax.set_ylim(1e-4, 5); ax.set_xlabel(r"$|\theta|$"); ax.legend(); ax.set_title("The horseshoe density: a pole at zero and Cauchy tails")
save(f, "ch05_hs_bounds")

# ================ Risk of horseshoe, lasso and maximum likelihood in sparse normal means
def hs_mean_vec(y):
    k = np.linspace(1e-4, 1 - 1e-4, 1500); w = k ** -0.5 * (1 - k) ** -0.5
    L = np.exp(-0.5 * np.outer(y ** 2, k)) * np.sqrt(k) * w
    return y * (1 - (L * k).sum(1) / L.sum(1))
def hs_mean_tau(y, tau):
    # posterior mean with global scale tau: lambda half Cauchy, variance lam^2 tau^2
    lam_ = np.tan(np.linspace(1e-4, np.pi / 2 - 1e-4, 1500)); v = lam_ ** 2 * tau ** 2
    L = np.exp(-0.5 * np.outer(y ** 2, 1 / (1 + v))) / np.sqrt(1 + v)
    return y * (L * (v / (1 + v))).sum(1) / L.sum(1)
n = 400; sig_counts = [2, 5, 10, 20, 40, 80, 160]; R = {k: [] for k in ["mle", "lasso", "hs", "hst"]}
for s in sig_counts:
    acc = {k: [] for k in R}
    for rep in range(40):
        thv = np.zeros(n); thv[:s] = RNG.choice([-1, 1], s) * 5.0; y = thv + RNG.normal(size=n)
        acc["mle"].append(np.sum((y - thv) ** 2))
        t = np.sqrt(2 * np.log(n)); acc["lasso"].append(np.sum((np.sign(y) * np.maximum(np.abs(y) - t, 0) - thv) ** 2))
        acc["hs"].append(np.sum((hs_mean_vec(y) - thv) ** 2))
        tau = max(s / n, 1 / n) * np.sqrt(np.log(n / s)); acc["hst"].append(np.sum((hs_mean_tau(y, tau) - thv) ** 2))
    for k in R: R[k].append(np.mean(acc[k]))
f, ax = fig()
ax.loglog(sig_counts, R["mle"], "o-", label="maximum likelihood")
ax.loglog(sig_counts, R["lasso"], "s-", label="soft threshold at $\\sqrt{2\\log n}$")
ax.loglog(sig_counts, R["hs"], "^-", label="horseshoe, $\\tau$ = 1")
ax.loglog(sig_counts, R["hst"], "d-", label="horseshoe, $\\tau$ = $(s/n)\\sqrt{\\log(n/s)}$")
ax.loglog(sig_counts, [2 * s * np.log(n / s) for s in sig_counts], color=INK2, ls=":", label="minimax rate $2s\\log(n/s)$")
ax.set_xlabel("number of signals s (out of 400)"); ax.set_ylabel("total squared error"); ax.legend(fontsize=7.5); ax.set_title("Risk in the sparse normal means problem")
save(f, "ch05_hs_risk")
NUM["hs_risk_s10"] = [R[k][2] for k in ["mle", "lasso", "hs", "hst"]]

# ================ Polya Gamma Gibbs versus random walk Metropolis: effective sample size
def ess(x):
    x = x - x.mean(); n_ = len(x); acf = np.correlate(x, x, "full")[n_ - 1:] / (x @ x); s = 1.0
    for l in range(1, n_ - 1, 2):
        pair = acf[l] + acf[l + 1]
        if pair < 0: break
        s += 2 * pair
    return n_ / s
def pg_sample(b, c, size, K=80):
    k = np.arange(1, K + 1); g = RNG.gamma(b, 1, size=(size, K)); c = np.broadcast_to(np.atleast_1d(c), (size,))[:, None]
    return (g / ((k - 0.5) ** 2 + (c / (2 * np.pi)) ** 2)).sum(1) / (2 * np.pi ** 2)
n, p = 300, 8; X = np.c_[np.ones(n), RNG.normal(size=(n, p - 1))]; X[:, 2] = 0.9 * X[:, 1] + 0.44 * X[:, 2]
bt = RNG.normal(size=p); yb = (RNG.random(n) < 1 / (1 + np.exp(-X @ bt))).astype(float); kap = yb - 0.5
M = 4000; beta = np.zeros(p); D1 = []
for it in range(M):
    om = pg_sample(1, X @ beta, n); V = np.linalg.inv(X.T @ (X * om[:, None]) + np.eye(p) / 100)
    beta = RNG.multivariate_normal(V @ (X.T @ kap), V); D1.append(beta)
D1 = np.array(D1)[500:]
lp = lambda b: np.sum(yb * (X @ b) - np.logaddexp(0, X @ b)) - b @ b / 200
beta = np.zeros(p); D2 = []; cur = lp(beta); accn = 0
for it in range(M):
    pr = beta + 0.12 * RNG.normal(size=p); new = lp(pr)
    if np.log(RNG.random()) < new - cur: beta, cur = pr, new; accn += 1
    D2.append(beta.copy())
D2 = np.array(D2)[500:]
e1 = [ess(D1[:, j]) for j in range(p)]; e2 = [ess(D2[:, j]) for j in range(p)]
f, ax = fig()
ax.bar(np.arange(p) - 0.2, e1, 0.4, label="Pólya Gamma Gibbs"); ax.bar(np.arange(p) + 0.2, e2, 0.4, label="random walk Metropolis")
ax.set_yscale("log"); ax.set_ylim(top=1e4); ax.set_xlabel("coefficient"); ax.set_ylabel("effective sample size out of 3500 draws"); ax.legend(loc="upper center", ncol=2); ax.set_title("Sampling efficiency for an eight coefficient logistic regression")
save(f, "ch07_ess")
NUM["ess"] = [np.median(e1), np.median(e2), accn / M]

# ================ SM EM for robust regression
n = 120; x = np.sort(RNG.uniform(0, 10, n)); y = 1 + 0.8 * x + RNG.normal(0, 0.6, n)
out = RNG.choice(n, 14, replace=False); y[out] += RNG.uniform(8, 16, 14) * np.where(x[out] > 5, -1, 1)
Xd = np.c_[np.ones(n), x]; ols = np.linalg.lstsq(Xd, y, rcond=None)[0]
nu = 3.0; b = ols.copy(); s2 = 1.0; obj = []
for it in range(40):
    r = y - Xd @ b; w = (nu + 1) / (nu + r ** 2 / s2)
    b = np.linalg.solve(Xd.T @ (Xd * w[:, None]), Xd.T @ (w * y)); s2 = np.sum(w * (y - Xd @ b) ** 2) / n
    obj.append(-np.sum(stats.t.logpdf((y - Xd @ b) / np.sqrt(s2), nu) - 0.5 * np.log(s2)))
f, axs = fig(5.8, 2.9, 1, 2)
sc = axs[0].scatter(x, y, c=w, cmap="viridis", s=14); plt.colorbar(sc, ax=axs[0], label="E step weight")
axs[0].plot(x, Xd @ ols, color=C[1], label="least squares"); axs[0].plot(x, Xd @ b, color=INK, label="Student t by SM EM"); axs[0].plot(x, 1 + 0.8 * x, ":", color=INK2, label="truth")
axs[0].legend(fontsize=7); axs[0].set_title("robust fit")
axs[1].plot(np.arange(1, 41), obj, "o-", ms=3, color=C[0]); axs[1].set_xlabel("iteration"); axs[1].set_title("negative log likelihood")
save(f, "ch08_robust")
NUM["robust"] = [ols[1], b[1], float(np.all(np.diff(obj) <= 1e-9))]

# ================ Nested sampling and the vertical likelihood identity
def log_Z_exact(d, s): return 0.5 * d * np.log(s * s / (1 + s * s))
def nested(d, s, N=400, seed=0):
    # prior N(0, I), likelihood exp(-|theta|^2 / (2 s^2)); the constrained prior is a chi square law truncated to a ball
    r_ = np.random.default_rng(seed); r2 = r_.chisquare(d, N); logZ = -np.inf; logX = 0.0
    for i in range(int(N * (2.6 * d + 15))):
        j = np.argmax(r2); logL = -r2[j] / (2 * s * s); logXn = -(i + 1) / N
        logZ = np.logaddexp(logZ, logL + np.log(np.exp(logX) - np.exp(logXn))); logX = logXn
        r2[j] = stats.chi2.ppf(r_.random() * stats.chi2.cdf(r2[j], d), d)
    return np.logaddexp(logZ, logX + special.logsumexp(-r2 / (2 * s * s)) - np.log(N))
def naive(d, s, M=20000, seed=0):
    r_ = np.random.default_rng(seed); r2 = r_.chisquare(d, M); return special.logsumexp(-r2 / (2 * s * s)) - np.log(M)
ds = [2, 4, 6, 8, 10, 14, 18]; s = 0.1
ex = [log_Z_exact(d, s) for d in ds]; ns = [[nested(d, s, seed=k) for k in range(4)] for d in ds]; nv = [[naive(d, s, seed=k) for k in range(4)] for d in ds]
f, ax = fig()
ax.plot(ds, ex, color=INK, lw=1.4, label="exact $\\log Z$")
ax.errorbar(ds, np.mean(ns, 1), yerr=np.std(ns, 1), fmt="o", color=C[0], capsize=3, label="nested sampling, 400 live points")
ax.errorbar(np.array(ds) + 0.25, np.mean(nv, 1), yerr=np.std(nv, 1), fmt="s", color=C[1], capsize=3, label="prior Monte Carlo, 20000 draws")
ax.set_xlabel("dimension"); ax.set_ylabel("log marginal likelihood"); ax.legend(); ax.set_title("Integrating over likelihood levels beats sampling the prior")
save(f, "ch11_nested")
NUM["nested_d18"] = [ex[-1], np.mean(ns[-1]), np.mean(nv[-1])]


# ================ GBC calibration: nominal versus empirical coverage
def quantile_fit(F, y, tau, iters=1500, lr=0.02):
    w = np.zeros(F.shape[1]); m = np.zeros_like(w); v = np.zeros_like(w)
    for k in range(1, iters + 1):
        r = y - F @ w; g = -F.T @ (tau - (r < 0)) / len(y); m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        w -= lr * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
    return w
taus = np.linspace(0.05, 0.95, 19)
def calib(prior, feats, sd):
    th = prior(20000); s_ = th + sd * RNG.normal(size=20000); tht = prior(5000); st_ = tht + sd * RNG.normal(size=5000)
    return [np.mean(tht <= feats(st_) @ quantile_fit(feats(s_), th, t)) for t in taus]
lin = lambda s_: np.c_[np.ones(len(s_)), s_]
c_norm = calib(lambda m: RNG.normal(size=m), lin, 1 / np.sqrt(10))
mixp = lambda m: np.where(RNG.random(m) < 0.5, -1.5, 1.5) + 0.3 * RNG.normal(size=m)
c_mix_lin = calib(mixp, lin, 1.0)
Wr = RNG.normal(0, 1.5, 40); br = RNG.uniform(0, 2 * np.pi, 40); rf = lambda s_: np.c_[np.ones(len(s_)), s_ / 2, np.cos(np.outer(s_, Wr) + br)]
c_mix_rf = calib(mixp, rf, 1.0)
f, ax = fig(4.8, 4.0)
ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":"); ax.plot(taus, c_norm, "o-", ms=4, label="normal prior, linear quantile map")
ax.plot(taus, c_mix_lin, "s-", ms=4, label="bimodal prior, linear quantile map"); ax.plot(taus, c_mix_rf, "^-", ms=4, label="bimodal prior, random feature map")
ax.set_xlabel(r"nominal level $\tau$"); ax.set_ylabel(r"frequency of $\theta\leq\hat q_\tau(y)$ on fresh simulations"); ax.legend(fontsize=7.5); ax.set_title("Marginal calibration of GBC quantiles")
save(f, "ch13_calibration")
NUM["calib_maxdev"] = [np.max(np.abs(np.array(c) - taus)) for c in [c_norm, c_mix_lin, c_mix_rf]]

# conditional (not just marginal) check at one data value for the bimodal prior
s_obs = 0.4; tg = np.linspace(-3, 3, 4000); post = (0.5 * stats.norm.pdf(tg, -1.5, 0.3) + 0.5 * stats.norm.pdf(tg, 1.5, 0.3)) * stats.norm.pdf(s_obs, tg, 1.0)
cdf = np.cumsum(post); cdf /= cdf[-1]; th = mixp(20000); s_ = th + RNG.normal(size=20000)
tt = np.linspace(0.04, 0.96, 24); q_lin = np.array([(lin(np.array([s_obs])) @ quantile_fit(lin(s_), th, t))[0] for t in tt]); q_rf = np.array([(rf(np.array([s_obs])) @ quantile_fit(rf(s_), th, t, iters=2500, lr=0.03))[0] for t in tt])
qex = np.interp(tt, cdf, tg)
f, ax = fig()
ax.plot(cdf, tg, color=INK, lw=1.3, label="exact posterior quantile function"); ax.plot(tt, q_lin, "s", ms=4, color=C[1], label="linear quantile map"); ax.plot(tt, q_rf, "^", ms=4, color=C[2], label="random feature quantile map")
ax.set_ylim(-2.6, 2.6); ax.set_xlabel(r"$\tau$"); ax.set_ylabel("posterior quantile at the observed data"); ax.legend(); ax.set_title("A bimodal posterior needs a flexible quantile map")
save(f, "ch13_bimodal")
NUM["bimodal_rmse"] = [np.sqrt(np.mean((q_lin - qex) ** 2)), np.sqrt(np.mean((q_rf - qex) ** 2)), np.interp(0.0, tg, cdf)]

# ================ Optimal ridge penalty is the Bayes rule
n, sig, r2 = 100, 1.0, 4.0; lams = np.logspace(-2, 4, 40)
f, ax = fig()
for k, p in enumerate([50, 100, 400]):
    risk = np.zeros(len(lams))
    for rep in range(30):
        Xr = RNG.normal(size=(n, p)); bt = RNG.normal(size=p) * np.sqrt(r2 / p); yr = Xr @ bt + sig * RNG.normal(size=n)
        U, d, Vt = np.linalg.svd(Xr, full_matrices=False); uy = U.T @ yr
        for i, l in enumerate(lams): risk[i] += np.sum((Vt.T @ (d / (d ** 2 + l) * uy) - bt) ** 2) / 30
    ax.loglog(lams, risk, color=C[k], label=f"p = {p}"); ax.axvline(sig ** 2 * p / r2, color=C[k], ls=":", lw=1); ax.plot(lams[np.argmin(risk)], risk.min(), "o", color=C[k])
ax.set_xlabel(r"ridge penalty $\lambda$"); ax.set_ylabel("excess prediction risk"); ax.legend(); ax.set_title(r"The best penalty sits at $\sigma^2p/r^2$ (dotted)")
save(f, "ch16_optimal_ridge")

# ================ Depth as iteration: stacked linear attention approaches least squares
d = 5; Lc = 40; layers = np.arange(0, 41); err = np.zeros(len(layers)); err_ols = 0
for rep in range(300):
    wv = RNG.normal(size=d); Xc = RNG.normal(size=(Lc, d)); yc = Xc @ wv + 0.3 * RNG.normal(size=Lc); xq = RNG.normal(size=d)
    eta = 1 / np.linalg.eigvalsh(Xc.T @ Xc).max(); bcur = np.zeros(d)
    for l in layers:
        err[l] += (xq @ bcur - xq @ wv) ** 2 / 300; bcur = bcur + eta * Xc.T @ (yc - Xc @ bcur)
    err_ols += (xq @ np.linalg.solve(Xc.T @ Xc + 0.09 * np.eye(d), Xc.T @ yc) - xq @ wv) ** 2 / 300
f, ax = fig()
ax.semilogy(layers, err, "o-", ms=3, color=C[0], label="stacked linear attention layers"); ax.axhline(err_ols, color=C[1], ls="dashed", label="Bayes ridge predictor")
ax.set_xlabel("number of layers (gradient steps in context)"); ax.set_ylabel("query MSE"); ax.legend(); ax.set_title("Depth lets attention invert the covariance")
save(f, "ch18_depth")
NUM["depth"] = [err[1], err[10], err[40], err_ols]

# ================ KGAM: error against number of embedding coordinates
def bspl(z, lo, hi, nk=14, deg=3):
    t = np.r_[[lo] * deg, np.linspace(lo, hi, nk), [hi] * deg]; nb = len(t) - deg - 1
    return np.column_stack([BSpline(t, np.eye(nb)[i], deg, extrapolate=True)(z) for i in range(nb)])
psi = lambda x: x + 0.35 * np.sin(2.3 * x) + 0.15 * np.sin(7.1 * x)
def kg_rmse(Q, seed, ftar, Xtr, ytr, Xte):
    r_ = np.random.default_rng(seed); LAM = r_.uniform(-1, 1, (Q, Xtr.shape[1])); LAM[:, 0] = np.abs(LAM[:, 0]) + 0.2
    emb = lambda X: np.column_stack([sum(LAM[q, j] * psi(X[:, j] + q * 0.07) for j in range(X.shape[1])) for q in range(Q)])
    Z = emb(Xtr); lo, hi = Z.min() - 0.1, Z.max() + 0.1; B = np.hstack([bspl(Z[:, q], lo, hi) for q in range(Q)])
    w = np.linalg.solve(B.T @ B + 1e-4 * np.eye(B.shape[1]), B.T @ ytr); Zt = emb(Xte)
    return np.sqrt(np.mean((np.hstack([bspl(np.clip(Zt[:, q], lo, hi), lo, hi) for q in range(Q)]) @ w - ftar(Xte)) ** 2))
Qs = [3, 5, 7, 9, 12, 15, 20, 30]
f, ax = fig()
for k, (dd, ftar, lab) in enumerate([(2, lambda X: np.exp(np.sin(np.pi * X[:, 0]) + X[:, 1] ** 2), "d = 2"), (4, lambda X: np.exp(np.sin(np.pi * X).sum(1) / 2), "d = 4")]):
    Xtr = RNG.uniform(-1, 1, (3000, dd)); ytr = ftar(Xtr) + 0.02 * RNG.normal(size=3000); Xte = RNG.uniform(-1, 1, (3000, dd))
    res = np.array([[kg_rmse(Q, sd, ftar, Xtr, ytr, Xte) for sd in range(5)] for Q in Qs])
    ax.loglog(Qs, np.median(res, 1), "o-", color=C[k], label=lab + ", median of five embeddings"); ax.fill_between(Qs, res.min(1), res.max(1), color=C[k], alpha=0.15)
    NUM["kgam_" + lab.replace(" ", "")] = list(np.median(res, 1))
ax.set_xticks(Qs); ax.set_xticklabels([str(q) for q in Qs]); ax.minorticks_off(); ax.set_xlabel("number of embedding coordinates Q"); ax.set_ylabel("test RMSE"); ax.legend(); ax.set_title("KGAM accuracy as the embedding grows")
save(f, "ch17_Q")

# ================ Weighted Bayesian bootstrap: interval coverage
cov_w = []; cov_n = []; nsz = [20, 40, 80, 160]
for n in nsz:
    cw = 0; cn = 0
    for rep in range(200):
        xb = RNG.normal(size=n); Xb = np.c_[np.ones(n), xb]; yb = (RNG.random(n) < 1 / (1 + np.exp(-(0.3 + 1.0 * xb)))).astype(float)
        def fit(w):
            b = np.zeros(2)
            for _ in range(20):
                pr = 1 / (1 + np.exp(-Xb @ b)); H = Xb.T @ (Xb * (w * pr * (1 - pr))[:, None]) + 0.05 * np.eye(2); b = b + np.linalg.solve(H, Xb.T @ (w * (yb - pr)) - 0.05 * b)
            return b, H
        dr = np.array([fit(RNG.exponential(size=n))[0][1] for _ in range(200)]); lo, hi = np.percentile(dr, [5, 95]); cw += lo < 1.0 < hi
        bh, H = fit(np.ones(n)); se = np.sqrt(np.linalg.inv(H)[1, 1]); cn += abs(bh[1] - 1.0) < 1.645 * se
    cov_w.append(cw / 200); cov_n.append(cn / 200)
f, ax = fig()
ax.plot(nsz, cov_w, "o-", label="weighted Bayesian bootstrap"); ax.plot(nsz, cov_n, "s-", label="normal approximation at the mode"); ax.axhline(0.9, color=INK2, ls=":")
ax.set_xscale("log"); ax.set_xticks(nsz); ax.set_xticklabels([str(k) for k in nsz]); ax.minorticks_off(); ax.set_ylim(0.7, 1.0); ax.set_xlabel("sample size"); ax.set_ylabel("coverage of 90% interval for the slope"); ax.legend(); ax.set_title("Frequentist coverage of weighted bootstrap intervals")
save(f, "ch15_coverage")
NUM["wbb_cov"] = cov_w + cov_n

# ================ Particle degeneracy: bootstrap filter versus particle learning (same data, same N(0, 0.25) prior for phi, same initial state, all observations)
Tn = 300; xs = 0.0; yv = []
for t in range(Tn): xs = 0.9 * xs + RNG.normal(0, 0.5); yv.append(xs + RNG.normal(0, 0.5))
yv = np.array(yv); Np = 2000
phi0 = RNG.normal(0, 0.5, Np); st0 = RNG.normal(0, 1, Np)
phi = phi0.copy(); st = st0.copy(); uniq = []; q_b = []
for t in range(Tn):
    st = phi * st + 0.5 * RNG.normal(size=Np); w = stats.norm.pdf(yv[t], st, 0.5); w /= w.sum()
    idx = RNG.choice(Np, Np, p=w); st, phi = st[idx], phi[idx]; uniq.append(len(np.unique(phi))); q_b.append(np.percentile(phi, [5, 95]))
phi = phi0.copy(); st = st0.copy(); S1 = np.ones(Np) * 4.0; S2 = np.zeros(Np); uniq_pl = []; q_p = []
# sufficient statistics S1 = 1 / 0.25 = 4 and S2 = 0 encode the N(0, 0.25) prior; phi | S ~ N(S2 / S1, 1 / S1) (state noise variance 0.25)
for t in range(Tn):
    w = stats.norm.pdf(yv[t], phi * st, np.sqrt(0.5)); w /= w.sum(); idx = RNG.choice(Np, Np, p=w); st, S1, S2, ph = st[idx], S1[idx], S2[idx], phi[idx]
    new = 0.5 * (ph * st + yv[t]) + np.sqrt(0.125) * RNG.normal(size=Np); S1 = S1 + st ** 2 / 0.25; S2 = S2 + st * new / 0.25
    phi = S2 / S1 + np.sqrt(1.0 / S1) * RNG.normal(size=Np); st = new; uniq_pl.append(len(np.unique(phi))); q_p.append(np.percentile(phi, [5, 95]))
f, axs = fig(5.8, 2.9, 1, 2)
axs[0].semilogy(uniq, color=C[1], label="bootstrap filter"); axs[0].semilogy(uniq_pl, color=C[0], label="particle learning"); axs[0].set_xlabel("time"); axs[0].set_title("distinct parameter values"); axs[0].legend(fontsize=7)
qb = np.array(q_b); qp = np.array(q_p)
axs[1].fill_between(range(Tn), qb[:, 0], qb[:, 1], color=C[1], alpha=0.35); axs[1].fill_between(range(Tn), qp[:, 0], qp[:, 1], color=C[0], alpha=0.35); axs[1].axhline(0.9, color=INK, ls=":")
axs[1].set_xlabel("time"); axs[1].set_title("90% intervals for $\\phi$")
save(f, "ch12_degeneracy")
NUM["degeneracy"] = [uniq[-1], uniq_pl[-1], qb[-1, 0], qb[-1, 1], qp[-1, 0], qp[-1, 1]]

with open(os.path.join(OUT, "part10_numbers.txt"), "w") as fh:
    for k, v in NUM.items(): fh.write(k + " " + " ".join(f"{float(x):.4g}" for x in np.ravel(v)) + "\n")
