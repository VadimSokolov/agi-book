from common import *
from scipy import stats
import time

# ================ Chapter 6 proximal
f, ax = fig()
x = np.linspace(-3, 3, 600)
ax.plot(x, x, color=GRID, lw=1)
ax.plot(x, np.sign(x) * np.maximum(np.abs(x) - 1, 0), label="soft threshold (lasso prox)")
ax.plot(x, np.where(np.abs(x) > np.sqrt(2), x, 0), label="hard threshold ($L_0$ prox)")
ax.plot(x, x / 2, label="ridge prox")
ax.plot(x, np.where(np.abs(x) <= 2, np.sign(x) * np.maximum(np.abs(x) - 1, 0),
                    np.where(np.abs(x) <= 3.7 * 1, ((3.7 - 1) * x - np.sign(x) * 3.7) / (3.7 - 2), x)), label="SCAD prox")
ax.legend(); ax.set_xlabel("v"); ax.set_ylabel(r"prox$_{\lambda g}(v)$"); ax.set_title("Proximal operators")
save(f, "ch06_prox_ops")

n, p = 200, 400
A = RNG.normal(size=(n, p)) / np.sqrt(n); xt = np.zeros(p); xt[RNG.choice(p, 20, replace=False)] = RNG.normal(0, 3, 20)
b = A @ xt + 0.05 * RNG.normal(size=n); lam = 0.05
L = np.linalg.norm(A, 2) ** 2
F = lambda z: 0.5 * np.sum((A @ z - b) ** 2) + lam * np.abs(z).sum()
soft = lambda v, t: np.sign(v) * np.maximum(np.abs(v) - t, 0)
def ista(K, fast):
    z = np.zeros(p); y = z.copy(); t = 1; h = []
    for _ in range(K):
        zn = soft(y - A.T @ (A @ y - b) / L, lam / L)
        if fast:
            tn = (1 + np.sqrt(1 + 4 * t * t)) / 2; y = zn + (t - 1) / tn * (zn - z); t = tn
        else:
            y = zn
        z = zn; h.append(F(z))
    return np.array(h)
hi, hf = ista(3000, False), ista(3000, True); Fs = min(hi.min(), hf.min()) - 1e-9
f, ax = fig()
ax.loglog(np.arange(1, 3001), hi - Fs, label="ISTA, $O(1/k)$")
ax.loglog(np.arange(1, 3001), hf - Fs, label="FISTA (Nesterov), $O(1/k^2)$")
ax.set_xlabel("iteration k"); ax.set_ylabel(r"$F(x_k)-F^\star$"); ax.legend(); ax.set_title("Acceleration of proximal gradient")
save(f, "ch06_fista")

m = 300; tt = np.linspace(0, 1, m)
sig = np.piecewise(tt, [tt < 0.25, (tt >= 0.25) & (tt < 0.5), (tt >= 0.5) & (tt < 0.8), tt >= 0.8], [0, 2, -1, 1])
yn = sig + 0.4 * RNG.normal(size=m)
D = np.diff(np.eye(m), axis=0); rho = 1.0; lamt = 1.2
xx = yn.copy(); zz = D @ xx; uu = np.zeros(m - 1); Minv = np.linalg.inv(np.eye(m) + rho * D.T @ D); res = []
for k in range(300):
    xx = Minv @ (yn + rho * D.T @ (zz - uu)); zz = soft(D @ xx + uu, lamt / rho); uu += D @ xx - zz
    res.append(np.linalg.norm(D @ xx - zz))
f, ax = fig()
ax.plot(tt, yn, ".", color=GRID, ms=3, label="noisy data"); ax.plot(tt, sig, color=INK, lw=1, label="truth")
ax.plot(tt, xx, color=C[0], label="ADMM total variation fit"); ax.legend(); ax.set_title("Total variation denoising by ADMM")
save(f, "ch06_tv_admm")
f, ax = fig(5.4, 2.8)
ax.semilogy(res, color=C[1]); ax.set_xlabel("iteration"); ax.set_ylabel("primal residual"); ax.set_title("ADMM convergence")
save(f, "ch06_admm_conv")

f, ax = fig()
for k, l in enumerate([0.25, 0.5, 1, 2]):
    ax.plot(x, np.where(np.abs(x) <= l, x ** 2 / (2 * l), np.abs(x) - l / 2), color=C[k], label=f"Moreau envelope, $\\lambda$ = {l}")
ax.plot(x, np.abs(x), color=INK, lw=1, label="|x|"); ax.legend(); ax.set_title("Moreau envelopes of the absolute value are Huber losses")
save(f, "ch06_moreau")

# ================ Chapter 7 Polya Gamma
def pg_density(xv, K=200):
    n = np.arange(K); s = ((-1) ** n) * (2 * n + 1) / np.sqrt(2 * np.pi * xv[:, None] ** 3) * np.exp(-(2 * n + 1) ** 2 / (8 * xv[:, None]))
    return s.sum(1)
def pg_sample(b, c, size, K=200):
    k = np.arange(1, K + 1)
    g = RNG.gamma(b, 1, size=(size, K))
    c = np.broadcast_to(np.atleast_1d(c), (size,))[:, None]
    return (g / ((k - 0.5) ** 2 + (c / (2 * np.pi)) ** 2)).sum(1) / (2 * np.pi ** 2)
xv = np.linspace(0.005, 1.2, 500)
f, ax = fig()
smp = pg_sample(1, 0, 20000)
ax.hist(smp, bins=120, density=True, color=C[0], alpha=0.35, range=(0, 1.2), label="truncated sum of gammas")
ax.plot(xv, pg_density(xv), color=INK, lw=1.4, label="alternating series density")
for k, c in enumerate([2, 5]):
    ax.hist(pg_sample(1, c, 20000), bins=120, density=True, histtype="step", color=C[k + 1], range=(0, 1.2), label=f"PG(1, {c})")
ax.legend(); ax.set_xlabel(r"$\omega$"); ax.set_title("Pólya Gamma densities")
save(f, "ch07_pg_density")

n, p = 300, 3
X = np.c_[np.ones(n), RNG.normal(size=(n, 2))]; bt = np.array([-0.5, 1.5, -1.0])
yb = (RNG.random(n) < 1 / (1 + np.exp(-X @ bt))).astype(float)
kap = yb - 0.5; B0inv = np.eye(p) / 100; beta = np.zeros(p); draws = []
for it in range(3000):
    om = pg_sample(1, X @ beta, n, K=60)
    V = np.linalg.inv(X.T @ (X * om[:, None]) + B0inv); m = V @ (X.T @ kap)
    beta = RNG.multivariate_normal(m, V); draws.append(beta)
draws = np.array(draws)
f, ax = fig()
for j in range(p):
    ax.plot(draws[:, j], color=C[j], lw=0.6, label=fr"$\beta_{j}$"); ax.axhline(bt[j], color=C[j], ls=":", lw=1)
ax.set_xlabel("Gibbs iteration"); ax.legend(ncol=3); ax.set_title("Pólya Gamma Gibbs sampler for logistic regression")
save(f, "ch07_pg_trace")
f, axs = fig(5.6, 2.4, 1, 3)
for j in range(p):
    axs[j].hist(draws[500:, j], bins=40, color=C[j], alpha=0.6, density=True); axs[j].axvline(bt[j], color=INK, lw=1)
    axs[j].set_title(fr"$\beta_{j}$")
save(f, "ch07_pg_hist")

f, ax = fig()
lag = np.arange(0, 40)
for j in range(p):
    d = draws[500:, j] - draws[500:, j].mean(); ac = [np.sum(d[:len(d) - l] * d[l:]) / np.sum(d * d) for l in lag]
    ax.plot(lag, ac, "o-", ms=3, color=C[j], label=fr"$\beta_{j}$")
ax.set_xlabel("lag"); ax.set_ylabel("autocorrelation"); ax.legend(); ax.set_title("Fast mixing of the augmented chain")
save(f, "ch07_pg_acf")

f, ax = fig()
z = np.linspace(-4, 4, 400)
ax.plot(z, np.log1p(np.exp(-z)), label="logistic loss")
ax.plot(z, np.maximum(1 - z, 0), label="hinge loss (SVM)")
ax.plot(z, np.exp(-z), label="exponential loss (boosting)")
ax.plot(z, (1 - z) ** 2 / 2, label="squared loss")
ax.set_ylim(0, 5); ax.set_xlabel("margin $y f(x)$"); ax.legend(); ax.set_title("Margin based losses")
save(f, "ch07_losses")

# ================ Chapter 8 SM EM
def make_logit(n, p, cond, seed):
    r = np.random.default_rng(seed)
    U, _ = np.linalg.qr(r.normal(size=(p, p))); s = np.logspace(0, np.log10(cond), p) ** 0.5
    X = r.normal(size=(n, p)) @ np.diag(s) @ U.T / np.sqrt(p) * 2
    bt = r.normal(size=p) / np.sqrt(p) * 3
    y = (r.random(n) < 1 / (1 + np.exp(-X @ bt))).astype(float)
    return X, y
def nll(X, y, b, tau2):
    z = X @ b
    return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * b @ b / tau2 / len(y)
def smem(X, y, tau2, K, nest=False):
    n, p = X.shape; b = np.zeros(p); bp = b.copy(); h = []; kap = y - 0.5
    for k in range(K):
        v = b + (k / (k + 3) * (b - bp) if nest else 0)
        z = X @ v; om = np.where(np.abs(z) < 1e-6, 0.25, np.tanh(z / 2) / (2 * np.where(np.abs(z) < 1e-6, 1, z)))
        bn = np.linalg.solve(X.T @ (X * om[:, None]) + np.eye(p) / tau2, X.T @ kap)
        if nest and nll(X, y, bn, tau2) > nll(X, y, b, tau2):
            bn = np.linalg.solve(X.T @ (X * np.tanh(X @ b / 2)[:, None] / (2 * (X @ b + 1e-12))) + np.eye(p) / tau2, X.T @ kap) if False else bn
        bp, b = b, bn; h.append(nll(X, y, b, tau2))
    return np.array(h)
def gd(X, y, tau2, K, lr, adam=False):
    n, p = X.shape; b = np.zeros(p); m = np.zeros(p); v = np.zeros(p); h = []
    for k in range(1, K + 1):
        g = X.T @ (1 / (1 + np.exp(-X @ b)) - y) / n + b / tau2 / n
        if adam:
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            b -= lr * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
        else:
            b -= lr * g
        h.append(nll(X, y, b, tau2))
    return np.array(h)
X, y = make_logit(3000, 100, 300, 3); tau2 = 100.0
K = 60
h_sm = smem(X, y, tau2, K); h_nest = smem(X, y, tau2, K, True)
best_adam = min((gd(X, y, tau2, 2000, lr, True) for lr in [0.003, 0.01, 0.03, 0.1]), key=lambda h: h[-1])
h_gd = gd(X, y, tau2, 2000, 0.5)
fstar = min(h_sm.min(), h_nest.min(), best_adam.min(), h_gd.min()) - 1e-10
f, ax = fig()
ax.semilogy(np.arange(1, K + 1), h_sm - fstar, "o-", ms=3, label="SM EM (no learning rate)")
ax.semilogy(np.arange(1, K + 1), h_nest - fstar, "s-", ms=3, label="SM EM with Nesterov")
ax.semilogy(np.arange(1, 2001), best_adam - fstar, label="Adam, best of grid")
ax.semilogy(np.arange(1, 2001), h_gd - fstar, label="gradient descent")
ax.set_xscale("log"); ax.set_xlabel("iteration"); ax.set_ylabel("excess loss"); ax.legend()
ax.set_title("Scale mixture EM on ill conditioned logistic regression")
save(f, "ch08_smem_conv")

f, ax = fig()
zz = np.linspace(-10, 10, 500); w = np.tanh(zz / 2) / (2 * np.where(zz == 0, 1e-9, zz))
ax.plot(zz, w, color=C[0], label=r"logistic weight $\tanh(z/2)/(2z)$")
ax.plot(zz, 2 / (1 + zz ** 2), color=C[1], label=r"Student t weight $2/(1+z^2)$, $\nu=1$")
ax.plot(zz, np.minimum(1, 1.345 / np.abs(zz + 1e-9)), color=C[2], label="Huber weight")
ax.set_xlabel("linear predictor or residual z"); ax.set_ylabel("latent weight"); ax.legend()
ax.set_title("E step weights replace learning rates")
save(f, "ch08_weights")

ps = [20, 50, 100, 200, 400]; t_sm = []; t_ad = []; r_sm = []; r_ad = []
for pp in ps:
    X2, y2 = make_logit(3000, pp, pp, pp)
    t0 = time.time(); h1 = smem(X2, y2, tau2, 40, True); t_sm.append(time.time() - t0)
    t0 = time.time(); hs = [gd(X2, y2, tau2, 1000, lr, True) for lr in [0.003, 0.01, 0.03, 0.1]]; t_ad.append(time.time() - t0)
    r_sm.append(h1[-1]); r_ad.append(min(h[-1] for h in hs))
f, axs = fig(5.6, 2.7, 1, 2)
axs[0].plot(ps, r_ad, "o-", label="Adam grid"); axs[0].plot(ps, r_sm, "s-", label="SM EM Nesterov")
axs[0].set_xlabel("p"); axs[0].set_ylabel("final loss"); axs[0].legend(); axs[0].set_yscale("log")
axs[1].plot(ps, t_ad, "o-", label="Adam grid"); axs[1].plot(ps, t_sm, "s-", label="SM EM Nesterov")
axs[1].set_xlabel("p"); axs[1].set_ylabel("seconds"); axs[1].legend()
save(f, "ch08_scaling")
np.savetxt(os.path.join(OUT, "ch08_table.txt"), np.c_[ps, r_ad, r_sm, t_ad, t_sm], fmt="%.5g")

# ================ Chapter 9 optimization by simulation
f, ax = fig()
xg = np.linspace(-3, 3, 800); H = np.sin(3 * xg) + 0.3 * np.cos(9 * xg) - 0.1 * xg ** 2
for k, lam in enumerate([1, 4, 16, 64]):
    d = np.exp(lam * (H - H.max())); d /= np.trapezoid(d, xg); ax.plot(xg, d / d.max(), color=C[k], label=fr"$\pi_\lambda$, $\lambda$ = {lam}")
ax.plot(xg, (H - H.min()) / (H.max() - H.min()), color=INK, lw=1, ls=":", label="objective (scaled)")
ax.legend(); ax.set_xlabel("x"); ax.set_title(r"Boltzmann distributions $\pi_\lambda\propto e^{\lambda H}$ collapse to the argmax")
save(f, "ch09_boltzmann")

def rastrigin(x, y): return 20 + x ** 2 + y ** 2 - 10 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y))
g = np.linspace(-5, 5, 300); GX, GY = np.meshgrid(g, g)
f, ax = fig(4.6, 4.2)
ax.contourf(GX, GY, rastrigin(GX, GY), 30, cmap="viridis"); ax.grid(False)
cur = np.array([4.3, 4.1]); path = [cur.copy()]; T = 10.0
for k in range(6000):
    prop = cur + RNG.normal(0, 0.3, 2)
    d = rastrigin(*prop) - rastrigin(*cur)
    if d < 0 or RNG.random() < np.exp(-d / T): cur = prop
    T = max(0.01, T * 0.999); path.append(cur.copy())
path = np.array(path)
ax.plot(path[:, 0], path[:, 1], color="white", lw=0.5, alpha=0.7); ax.plot(*path[-1], "*", color=C[1], ms=14)
ax.set_title("Simulated annealing on the Rastrigin function"); ax.set_aspect("equal"); ax.set_xlim(-5, 5); ax.set_ylim(-5, 5)
save(f, "ch09_annealing")

f, ax = fig()
dens = lambda x: 0.6 * stats.norm(-1, 0.5).pdf(x) + 0.4 * stats.norm(1.5, 0.7).pdf(x)
xs = []; x0 = 0.0
for _ in range(20000):
    u = RNG.uniform(0, dens(x0)); lo = x0 - RNG.uniform(); hi = lo + 1
    while dens(lo) > u: lo -= 1
    while dens(hi) > u: hi += 1
    while True:
        x1 = RNG.uniform(lo, hi)
        if dens(x1) > u: break
        if x1 < x0: lo = x1
        else: hi = x1
    x0 = x1; xs.append(x0)
xg = np.linspace(-3, 4, 400)
ax.hist(xs, bins=100, density=True, color=C[0], alpha=0.35, label="slice sampler draws")
ax.plot(xg, dens(xg), color=INK, lw=1.3, label="target density"); ax.legend(); ax.set_title("Slice sampling with stepping out and shrinkage")
save(f, "ch09_slice")

f, ax = fig()
d = np.linspace(0, 1, 300); th = RNG.normal(0.07, 0.2, 4000)
EU = np.array([np.mean(-np.exp(-3 * dd * th)) for dd in d])
for k, J in enumerate([1, 4, 16]):
    pi = np.exp(J * np.log(-1 / EU)) if False else (-EU) ** (-J); pi = pi / np.trapezoid(pi, d) if False else None
for k, J in enumerate([1, 8, 64]):
    w = np.exp(J * (EU - EU.max())); w /= np.trapezoid(w, d); ax.plot(d, w / w.max(), color=C[k], label=f"augmented marginal, J = {J}")
ax.plot(d, (EU - EU.min()) / (EU.max() - EU.min()), color=INK, ls=":", lw=1, label="expected utility (scaled)")
ax.axvline(d[np.argmax(EU)], color=INK2, lw=0.8)
ax.legend(); ax.set_xlabel("portfolio weight d"); ax.set_title("Maximum expected utility by simulation")
save(f, "ch09_meu")

# ================ Chapter 10 SGD / Langevin
Q = np.array([[3.0, 1.2], [1.2, 1.0]])
g = np.linspace(-3, 3, 200); GX, GY = np.meshgrid(g, g)
Fq = 0.5 * (Q[0, 0] * GX ** 2 + 2 * Q[0, 1] * GX * GY + Q[1, 1] * GY ** 2)
f, ax = fig(4.8, 4.2)
ax.contour(GX, GY, Fq, 15, colors=GRID, linewidths=0.8)
for k, (lr, noise, lab) in enumerate([(0.05, 0, "GD, small step"), (0.25, 0, "GD, large step"), (0.05, 1.0, "SGD, noisy gradients"), (0.05, 0, "heavy ball")]):
    x = np.array([-2.5, 2.5]); v = np.zeros(2); P = [x.copy()]
    for t in range(60):
        gg = Q @ x + noise * RNG.normal(size=2)
        if k == 3: v = 0.8 * v - lr * gg; x = x + v
        else: x = x - lr * gg
        P.append(x.copy())
    P = np.array(P); ax.plot(P[:, 0], P[:, 1], ".-", ms=3, lw=1, color=C[k], label=lab)
ax.set_aspect("equal"); ax.legend(loc="lower right"); ax.set_title("Optimization paths on a quadratic")
save(f, "ch10_paths")

n = 200; xd = RNG.normal(size=n); yd = 1.0 + 2.0 * xd + RNG.normal(size=n)
Xd = np.c_[np.ones(n), xd]
V = np.linalg.inv(Xd.T @ Xd + np.eye(2) / 100); mu = V @ Xd.T @ yd
th = np.zeros(2); S = []; eps = 2e-4
for t in range(30000):
    idx = RNG.integers(0, n, 20)
    gr = (n / 20) * Xd[idx].T @ (yd[idx] - Xd[idx] @ th) - th / 100
    th = th + eps / 2 * gr + np.sqrt(eps) * RNG.normal(size=2)
    if t > 2000 and t % 5 == 0: S.append(th.copy())
S = np.array(S)
f, ax = fig(4.8, 4.0)
ax.plot(S[:, 0], S[:, 1], ".", ms=1.5, color=C[0], alpha=0.4, label="SGLD draws")
ev, evec = np.linalg.eigh(V); tt = np.linspace(0, 2 * np.pi, 200)
for r in [1, 2]:
    el = mu[:, None] + evec @ (r * np.sqrt(ev)[:, None] * np.vstack([np.cos(tt), np.sin(tt)]))
    ax.plot(el[0], el[1], color=C[1], lw=1.4, label="exact posterior 1 and 2 sd" if r == 1 else None)
ax.set_xlabel("intercept"); ax.set_ylabel("slope"); ax.legend(); ax.set_title("Stochastic gradient Langevin dynamics")
save(f, "ch10_sgld")

f, ax = fig()
T = 1000; t = np.arange(T)
ax.plot(t, 0.5 * (1 + np.cos(np.pi * t / T)), label="cosine decay")
ax.plot(t, 0.5 ** (t // 250), label="step decay")
wu = np.minimum(t / 100, 1) * 0.5 * (1 + np.cos(np.pi * np.clip(t - 100, 0, None) / (T - 100)))
ax.plot(t, wu, label="linear warmup then cosine")
ax.plot(t, 1 / np.sqrt(1 + t / 20), label=r"$1/\sqrt{t}$")
ax.set_xlabel("step"); ax.set_ylabel("relative learning rate"); ax.legend(); ax.set_title("Learning rate schedules")
save(f, "ch10_schedules")

# ================ Chapter 11 vertical likelihood and N queens
def nqueens_count(N):
    full = (1 << N) - 1; cnt = 0
    def rec(cols, d1, d2):
        nonlocal cnt
        if cols == full: cnt += 1; return
        avail = full & ~(cols | d1 | d2)
        while avail:
            b = avail & -avail; avail -= b
            rec(cols | b, ((d1 | b) << 1) & full, (d2 | b) >> 1)
    rec(0, 0, 0); return cnt
Ns = list(range(4, 12)); Qs = [nqueens_count(N) for N in Ns]
np.savetxt(os.path.join(OUT, "ch11_counts.txt"), np.c_[Ns, Qs], fmt="%d")
f, ax = fig()
ax.semilogy(Ns, Qs, "o", color=C[0], ms=7, label="exact counts (bitmask backtracking)")
NN = np.arange(4, 30); ax.semilogy(NN, (0.143 * NN) ** NN, color=C[1], label=r"$(0.143\,N)^N$ asymptotic")
ax.set_xlabel("N"); ax.set_ylabel("number of solutions Q(N)"); ax.legend(); ax.set_title("Counting N queens")
save(f, "ch11_counts")

def one_solution(N, seed):
    r = np.random.default_rng(seed); q = r.permutation(N)
    def conf(q, i, c):
        return sum(1 for j in range(N) if j != i and abs(q[j] - c) == abs(j - i))
    energy = []
    for it in range(20000):
        bad = [i for i in range(N) if conf(q, i, q[i]) > 0]
        E = sum(conf(q, i, q[i]) for i in range(N)) // 2; energy.append(E)
        if not bad: break
        i = r.choice(bad); j = r.integers(N)
        q2 = q.copy(); q2[i], q2[j] = q2[j], q2[i]
        E2 = sum(conf(q2, a, q2[a]) for a in range(N)) // 2
        if E2 <= E or r.random() < np.exp(-(E2 - E) / 0.3): q = q2
    return q, energy
f, axs = fig(5.6, 2.9, 1, 2)
for a, N, s in zip(axs, [8, 16], [1, 2]):
    q, _ = one_solution(N, s)
    board = (np.add.outer(np.arange(N), np.arange(N)) % 2)
    a.imshow(board, cmap="Greys", alpha=0.25, origin="lower"); a.plot(q, np.arange(N), "o", color=C[1], ms=60 / N * 1.6)
    a.set_xticks([]); a.set_yticks([]); a.grid(False); a.set_title(f"N = {N}")
save(f, "ch11_boards")
f, ax = fig()
for k, (N, s) in enumerate([(30, 3), (50, 4), (80, 5)]):
    _, E = one_solution(N, s); ax.plot(E, color=C[k], label=f"N = {N}")
ax.set_xlabel("Metropolis iteration"); ax.set_ylabel("attacking pairs (energy)"); ax.legend(); ax.set_yscale("symlog")
ax.set_title("Energy descent for permutation Metropolis")
save(f, "ch11_energy")

f, ax = fig()
lam = np.linspace(0, 1, 400)
for k, (a_, lab) in enumerate([(1, "flat"), (3, "concentrated"), (8, "spiky likelihood")]):
    ax.plot(lam, (1 - lam) ** a_, color=C[k], label=f"{lab}, $X(\\lambda)$")
ax.set_xlabel(r"likelihood level $\lambda$"); ax.set_ylabel(r"prior mass $X(\lambda)=P(L>\lambda)$")
ax.legend(); ax.set_title(r"Vertical likelihood: $Z=\int_0^\infty X(\lambda)\,d\lambda$")
save(f, "ch11_vertical")

# ================ Chapter 12 particle learning
T = 150; sw, sv = 0.3, 1.0; xs = np.cumsum(RNG.normal(0, sw, T)); ys = xs + RNG.normal(0, sv, T)
Np = 2000; part = RNG.normal(0, 2, Np); m = []; lo = []; hi = []; ess = []
sw2 = 1 / RNG.gamma(3, 1 / (2 * 0.09), Np)
for t in range(T):
    part = part + np.sqrt(sw2) * RNG.normal(size=Np)
    w = stats.norm.pdf(ys[t], part, sv); w /= w.sum(); ess.append(1 / np.sum(w ** 2))
    idx = RNG.choice(Np, Np, p=w); part = part[idx]; sw2 = sw2[idx]
    m.append(part.mean()); lo.append(np.percentile(part, 5)); hi.append(np.percentile(part, 95))
f, ax = fig()
ax.plot(ys, ".", color=GRID, ms=4, label="observations"); ax.plot(xs, color=INK, lw=1, label="latent state")
ax.plot(m, color=C[0], label="filtered mean"); ax.fill_between(range(T), lo, hi, color=C[0], alpha=0.2, label="90% band")
ax.legend(ncol=2); ax.set_xlabel("time"); ax.set_title("Particle filter for a local level model")
save(f, "ch12_pf")
f, ax = fig(5.4, 2.6)
ax.plot(ess, color=C[1]); ax.set_xlabel("time"); ax.set_ylabel("effective sample size"); ax.set_title("Effective sample size before resampling")
save(f, "ch12_ess")

Tn = 400; x = 0.0; y = []
for t in range(Tn): x = 0.9 * x + RNG.normal(0, 0.5); y.append(x + RNG.normal(0, 0.5))
y = np.array(y); Np = 3000
phi = RNG.normal(0, 0.5, Np); st = RNG.normal(0, 1, Np)
a0 = np.ones(Np); b0 = np.ones(Np) * 0.0; S1 = np.ones(Np) * 1.0; S2 = np.zeros(Np)
q = []
for t in range(Tn):
    w = stats.norm.pdf(y[t], phi * st, np.sqrt(0.25 + 0.25)); w /= w.sum()
    idx = RNG.choice(Np, Np, p=w); st, S1, S2 = st[idx], S1[idx], S2[idx]
    v = 1 / (1 / 0.25 + 1 / 0.25); mstate = v * (phi[idx] * st / 0.25 + y[t] / 0.25)
    new = mstate + np.sqrt(v) * RNG.normal(size=Np)
    S1 = S1 + st ** 2; S2 = S2 + st * new
    phi = S2 / S1 + np.sqrt(0.25 / S1) * RNG.normal(size=Np); st = new
    q.append(np.percentile(phi, [5, 50, 95]))
q = np.array(q)
f, ax = fig()
ax.plot(q[:, 1], color=C[0], label="posterior median of $\\phi$"); ax.fill_between(range(len(q)), q[:, 0], q[:, 2], color=C[0], alpha=0.2, label="90% interval")
ax.axhline(0.9, color=INK2, ls=":"); ax.set_ylim(0, 1.2); ax.legend(); ax.set_xlabel("time"); ax.set_title("Particle learning of an autoregressive parameter")
save(f, "ch12_pl")
