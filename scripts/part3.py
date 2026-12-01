from common import *
from scipy import stats

# ================ Chapter 13 GBC
def rff(x, W, b): return np.sqrt(2 / len(b)) * np.cos(np.outer(x, W) + b)
def quantile_fit(F, y, tau, iters=4000, lr=0.05):
    w = np.zeros(F.shape[1]); m = np.zeros_like(w); v = np.zeros_like(w)
    for k in range(1, iters + 1):
        r = y - F @ w; g = -F.T @ (tau - (r < 0)) / len(y)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        w -= lr * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
    return w

f, ax = fig()
u = np.linspace(-3, 3, 400)
for k, tau in enumerate([0.1, 0.5, 0.9]):
    ax.plot(u, np.where(u >= 0, tau * u, (tau - 1) * u), color=C[k], label=fr"$\tau$ = {tau}")
ax.legend(); ax.set_xlabel("residual u"); ax.set_ylabel(r"$\rho_\tau(u)$"); ax.set_title("The check loss of quantile regression")
save(f, "ch13_check")

n = 3000; x = RNG.uniform(0, 1, n); y = np.sin(2 * np.pi * x) + (0.2 + 0.5 * x) * RNG.standard_t(5, n)
W = RNG.normal(0, 8, 60); b = RNG.uniform(0, 2 * np.pi, 60)
F = np.c_[np.ones(n), rff(x, W, b)]; xg = np.linspace(0, 1, 300); Fg = np.c_[np.ones(300), rff(xg, W, b)]
f, ax = fig()
ax.plot(x, y, ".", color=GRID, ms=2)
for k, tau in enumerate([0.05, 0.25, 0.5, 0.75, 0.95]):
    w = quantile_fit(F, y, tau); ax.plot(xg, Fg @ w, color=C[k], label=fr"$\tau$ = {tau}")
    ax.plot(xg, np.sin(2 * np.pi * xg) + (0.2 + 0.5 * xg) * stats.t(5).ppf(tau), color=C[k], ls=":", lw=1)
ax.set_ylim(-4, 4); ax.legend(ncol=3); ax.set_xlabel("x"); ax.set_title("Quantile network fits (solid) versus truth (dotted)")
save(f, "ch13_quantiles")

# GBC normal normal: theta ~ N(0,1), y_i ~ N(theta,1), n=10, s = mean
Ns = 20000; th = RNG.normal(size=Ns); nobs = 10; s = th + RNG.normal(size=Ns) / np.sqrt(nobs)
taus = np.linspace(0.02, 0.98, 25)
tau_s = RNG.uniform(0.01, 0.99, Ns)
Phi = np.c_[np.ones(Ns), s, stats.norm.ppf(tau_s), s * stats.norm.ppf(tau_s), stats.norm.ppf(tau_s) ** 3]
w = quantile_fit(Phi, th, 0.5, iters=1) * 0
# implicit quantile regression: fit each tau with linear basis in s
s_obs = 0.8; post_m = nobs * s_obs / (nobs + 1); post_s = 1 / np.sqrt(nobs + 1)
qhat = []
for tau in taus:
    Fb = np.c_[np.ones(Ns), s]
    wq = quantile_fit(Fb, th, tau, iters=1500, lr=0.02); qhat.append(wq @ [1, s_obs])
f, ax = fig()
ax.plot(taus, stats.norm(post_m, post_s).ppf(taus), color=INK, lw=1.2, label="exact posterior quantile")
ax.plot(taus, qhat, "o", color=C[0], ms=5, label="GBC quantile network")
ax.set_xlabel(r"$\tau$"); ax.set_ylabel(r"$F^{-1}_{\theta\mid y}(\tau)$"); ax.legend(); ax.set_title("GBC recovers the posterior quantile function")
save(f, "ch13_gbc_normal")
f, ax = fig()
Uu = RNG.uniform(0.02, 0.98, 20000); draws = np.interp(Uu, taus, qhat)
tg = np.linspace(-0.5, 1.8, 300)
ax.hist(draws, bins=70, density=True, color=C[0], alpha=0.35, label=r"$\theta=\hat F^{-1}(U)$, $U$ uniform")
ax.plot(tg, stats.norm(post_m, post_s).pdf(tg), color=INK, lw=1.3, label="exact posterior")
ax.legend(); ax.set_title("Posterior draws by inverse transform"); ax.set_xlabel(r"$\theta$")
save(f, "ch13_gbc_draws")

# ABC comparison for a nonconjugate model: theta ~ U(0,10), y ~ Poisson(theta) n=5
th = RNG.uniform(0, 10, 40000); ysum = RNG.poisson(5 * th)
obs = 21
acc = th[ysum == obs]
f, ax = fig()
qs = []
for tau in [0.1, 0.25, 0.5, 0.75, 0.9]:
    Fb = np.c_[np.ones(len(th)), ysum, np.sqrt(ysum)]
    wq = quantile_fit(Fb / [1, 50, 7], th, tau, iters=2500, lr=0.02); qs.append(wq @ (np.array([1, obs, np.sqrt(obs)]) / [1, 50, 7]))
exact = stats.gamma(obs + 1, scale=1 / 5)
ax.hist(acc, bins=40, density=True, color=C[2], alpha=0.35, label=f"exact match rejection ABC ({len(acc)} draws)")
tg = np.linspace(1, 9, 300); ax.plot(tg, exact.pdf(tg), color=INK, lw=1.2, label="exact posterior")
for qv, tau in zip(qs, [0.1, 0.25, 0.5, 0.75, 0.9]):
    ax.axvline(qv, color=C[0], lw=1); ax.text(qv, 0.02, f"{tau}", rotation=90, fontsize=7, color=C[0])
ax.legend(); ax.set_xlabel(r"$\theta$"); ax.set_title("GBC quantiles (vertical lines) for a Poisson rate")
save(f, "ch13_gbc_poisson")

# ================ Chapter 14 GBC for MEU
f, ax = fig()
d = np.linspace(0, 1.5, 200); mu_r = RNG.normal(0.06, 0.03, 5000)
R = mu_r + 0.18 * RNG.standard_t(4, 5000)
for k, g in enumerate([1, 2, 4, 8]):
    U = np.array([np.mean(-np.exp(-g * dd * R)) for dd in d]) if g > 0 else None
    U = (U - U.min()) / (U.max() - U.min()); ax.plot(d, U, color=C[k], label=f"risk aversion {g}"); ax.plot(d[np.argmax(U)], 1, "o", color=C[k])
ax.set_xlabel("allocation to risky asset"); ax.set_ylabel("expected utility (scaled)"); ax.legend(); ax.set_title("Expected utility curves from generative draws")
save(f, "ch14_eu_curves")

f, ax = fig()
ybar = np.linspace(-0.05, 0.15, 60); dstar = []; dmc = []
for yb in ybar:
    pm = (yb * 20 / 0.18 ** 2) / (20 / 0.18 ** 2 + 1 / 0.05 ** 2); pv = 1 / (20 / 0.18 ** 2 + 1 / 0.05 ** 2)
    dstar.append(pm / (3 * (pv + 0.18 ** 2)))
    Rs = RNG.normal(pm, np.sqrt(pv), 4000) + 0.18 * RNG.normal(size=4000)
    dmc.append(d[np.argmax([np.mean(-np.exp(-3 * dd * Rs)) for dd in d])])
ax.plot(ybar, np.clip(dstar, 0, 1.5), color=INK, lw=1.2, label="closed form Bayes rule")
ax.plot(ybar, dmc, "o", color=C[0], ms=4, label="predictive draws plus Monte Carlo argmax")
ax.set_xlabel("observed mean return"); ax.set_ylabel("optimal allocation"); ax.legend(); ax.set_title("Learning the Bayes decision rule")
save(f, "ch14_rule")

f, ax = fig()
alphas = np.linspace(0.01, 0.5, 100)
for k, lam in enumerate([0.5, 1, 2]):
    th = RNG.gamma(3, 1 / lam, 20000)
    for kk in range(1):
        cost = [np.mean(np.maximum(th - q, 0) * 4 + np.maximum(q - th, 0)) for q in np.linspace(0, 15, 200)]
    qq = np.linspace(0, 15, 200); ax.plot(qq, cost, color=C[k], label=f"demand scale {1/lam:.1f}")
    ax.plot(qq[np.argmin(cost)], min(cost), "o", color=C[k])
ax.set_xlabel("order quantity"); ax.set_ylabel("expected cost"); ax.legend(); ax.set_title("A newsvendor solved from posterior predictive draws")
save(f, "ch14_newsvendor")

# ================ Chapter 15 weighted bootstrap
n = 50; xb = RNG.normal(size=n); yb = (RNG.random(n) < 1 / (1 + np.exp(-(0.3 + 1.2 * xb)))).astype(float)
Xb = np.c_[np.ones(n), xb]
def wlogit(w, X, y, lam=0.01):
    b = np.zeros(2)
    for _ in range(25):
        p = 1 / (1 + np.exp(-X @ b)); g = X.T @ (w * (y - p)) - lam * b
        H = X.T @ (X * (w * p * (1 - p))[:, None]) + lam * np.eye(2); b += np.linalg.solve(H, g)
    return b
wbb = np.array([wlogit(RNG.exponential(size=n), Xb, yb) for _ in range(3000)])
beta = np.zeros(2); mh = []
lp = lambda b: np.sum(yb * (Xb @ b) - np.logaddexp(0, Xb @ b)) - 0.005 * b @ b
for t in range(30000):
    pr = beta + 0.35 * RNG.normal(size=2)
    if np.log(RNG.random()) < lp(pr) - lp(beta): beta = pr
    if t > 3000 and t % 8 == 0: mh.append(beta.copy())
mh = np.array(mh)
f, axs = fig(5.6, 2.7, 1, 2)
for j in range(2):
    axs[j].hist(mh[:, j], bins=50, density=True, color=C[1], alpha=0.35, label="MCMC posterior")
    axs[j].hist(wbb[:, j], bins=50, density=True, histtype="step", color=C[0], lw=1.4, label="weighted bootstrap")
    axs[j].set_title(["intercept", "slope"][j])
axs[0].legend(fontsize=7)
save(f, "ch15_wbb")

f, ax = fig()
for k, a in enumerate([0.2, 1, 5]):
    Wd = RNG.dirichlet(np.ones(20) * a, 1)[0]; ax.bar(np.arange(20) + 0.27 * k, Wd, width=0.27, color=C[k], label=fr"Dirichlet($\alpha$ = {a})")
ax.set_xlabel("observation"); ax.set_ylabel("weight"); ax.legend(); ax.set_title("Random weights behind the Bayesian bootstrap")
save(f, "ch15_dirichlet")

n, p = 80, 15; X = RNG.normal(size=(n, p)); bt = np.r_[2, -1.5, 1, np.zeros(p - 3)]; y = X @ bt + RNG.normal(size=n)
lams = np.logspace(1.5, -1, 30)
def wlasso(w, lam):
    b = np.zeros(p)
    for _ in range(60):
        for j in range(p):
            r = y - X @ b + X[:, j] * b[j]; rho = np.sum(w * X[:, j] * r); nr = np.sum(w * X[:, j] ** 2)
            b[j] = np.sign(rho) * max(abs(rho) - lam, 0) / nr
    return b
f, ax = fig()
for rep in range(25):
    w = RNG.exponential(size=n); P = np.array([wlasso(w, l) for l in lams])
    for j in range(4): ax.plot(np.log10(lams), P[:, j], color=C[j], lw=0.6, alpha=0.5)
ax.invert_xaxis(); ax.set_xlabel(r"$\log_{10}\lambda$"); ax.set_ylabel("coefficient"); ax.set_title("Weighted bootstrap lasso paths (first four coefficients)")
save(f, "ch15_wb_lasso")

# ================ Chapter 16 double descent
n = 100; d = 20; Xtr = RNG.normal(size=(n, d)); bt = RNG.normal(size=d) / np.sqrt(d)
f_true = lambda X: np.tanh(X @ bt * 2)
ytr = f_true(Xtr) + 0.2 * RNG.normal(size=n); Xte = RNG.normal(size=(2000, d)); yte = f_true(Xte)
Wf = RNG.normal(size=(d, 1000)) / np.sqrt(d)
P = np.unique(np.r_[np.arange(5, 200, 5), np.arange(90, 111, 2), [250, 300, 400, 600, 800, 1000]])
te_min = []; te_r = []; tr_min = []
for pp in P:
    Ftr = np.maximum(Xtr @ Wf[:, :pp], 0); Fte = np.maximum(Xte @ Wf[:, :pp], 0)
    w = np.linalg.pinv(Ftr) @ ytr; te_min.append(np.mean((Fte @ w - yte) ** 2)); tr_min.append(np.mean((Ftr @ w - ytr) ** 2))
    best = min(np.mean((Fte @ np.linalg.solve(Ftr.T @ Ftr + l * np.eye(pp), Ftr.T @ ytr) - yte) ** 2) for l in [1e-2, 1e-1, 1, 10])
    te_r.append(best)
f, ax = fig()
ax.semilogy(P, te_min, "o-", ms=3, label="minimum norm least squares (test)")
ax.semilogy(P, te_r, "s-", ms=3, label="tuned ridge, Bayes posterior mean (test)")
ax.semilogy(P, np.maximum(tr_min, 1e-6), ":", color=INK2, label="training error")
ax.axvline(n, color=INK2, lw=0.8); ax.text(n * 1.03, 0.003, "p = n", color=INK2)
ax.set_xscale("log"); ax.set_xlabel("number of random ReLU features p"); ax.set_ylabel("mean squared error"); ax.legend()
ax.set_title("Double descent and its Bayesian cure")
save(f, "ch16_double_descent")

f, ax = fig()
gam = np.linspace(0.05, 4, 400)
for k, snr in enumerate([1, 4, 16]):
    r = np.where(gam < 1, 1 + gam / (1 - gam + 1e-9), 1 + 1 / (gam - 1 + 1e-9)) * 1
    risk = np.where(gam < 1, 0.25 * gam / (1 - gam + 1e-9), snr * (1 - 1 / gam) + 0.25 / (gam - 1 + 1e-9))
    ax.plot(gam, np.clip(risk, 0, 20), color=C[k], label=f"signal strength {snr}")
ax.axvline(1, color=INK2, lw=0.8); ax.set_ylim(0, 20); ax.set_xlabel(r"aspect ratio $\gamma=p/n$"); ax.set_ylabel("asymptotic risk")
ax.legend(); ax.set_title("Asymptotic risk of ridgeless regression")
save(f, "ch16_asymptotic")
